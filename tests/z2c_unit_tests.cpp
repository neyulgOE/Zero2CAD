#include "z2c/cad/CADHierarchyBuilder.h"
#include "z2c/engine/ModelFreeTracker.h"
#include "z2c/hal/CanonicalMesh.h"
#include "z2c/primitives/KissCompatibilityGraph.h"
#include "z2c/primitives/ObjectTsdfVolume.h"
#include "z2c/primitives/Schur6D.h"

#include <cmath>
#include <iostream>
#include <random>

using namespace z2c;

static CanonicalMesh makeBoxMesh(double lx, double ly, double lz) {
    CanonicalMesh m;
    const double hx = 0.5 * lx, hy = 0.5 * ly, hz = 0.5 * lz;
    m.vertices = {
        {-hx,-hy,-hz}, { hx,-hy,-hz}, { hx, hy,-hz}, {-hx, hy,-hz},
        {-hx,-hy, hz}, { hx,-hy, hz}, { hx, hy, hz}, {-hx, hy, hz}
    };
    m.triangles = {
        {0,2,1}, {0,3,2}, {4,5,6}, {4,6,7},
        {0,1,5}, {0,5,4}, {2,3,7}, {2,7,6},
        {0,4,7}, {0,7,3}, {1,2,6}, {1,6,5}
    };
    m.updateBounds();
    m.computeNormals();
    return m;
}

int main() {
    std::cout << "=== Zero2CAD Unified Architecture Unit Tests ===\n";

    // 1. CanonicalMesh Area-Weighted Centroid & PLY Roundtrip
    {
        CanonicalMesh box = makeBoxMesh(80.0, 60.0, 100.0); // in mm (diag > 10)
        // Subdivide one face to create asymmetric vertex density
        const int v_mid = static_cast<int>(box.vertices.size());
        box.vertices.emplace_back(40.0, 0.0, 0.0);
        box.triangles.pop_back();
        box.triangles.emplace_back(1, 6, v_mid);
        box.triangles.emplace_back(1, v_mid, 5);

        box.normalizeToCanonicalMetric(true, -1.0);
        const cv::Vec3d c = box.computeAreaWeightedCentroid();
        if (cv::norm(c) > 1e-6 || std::abs(box.bounding_diag_m - std::sqrt(0.08*0.08 + 0.06*0.06 + 0.10*0.10)) > 1e-3) {
            std::cerr << "[FAIL] CanonicalMesh metric & area-weighted centroid normalization\n";
            return 1;
        }
        auto hier = CADHierarchyBuilder::build(box);
        if (!hier.valid || hier.summary.num_regions < 5) {
            std::cerr << "[FAIL] CADHierarchyBuilder 4-tier extraction\n";
            return 1;
        }
        std::cout << "[PASS] Layer 0 & 3: CanonicalMesh + CADHierarchyBuilder (regions="
                  << hier.summary.num_regions << ", sym=" << hier.summary.symmetry_type << ")\n";
    }

    // 2. KISS Compatibility Graph under 85% Extreme Outliers
    {
        std::mt19937 rng(42);
        std::uniform_real_distribution<float> uni(-0.08f, 0.08f);
        std::uniform_real_distribution<float> out_dist(-0.6f, 0.6f);

        const cv::Matx33d R_gt = so3Exp(cv::Vec3d(0.35, -0.52, 0.81));
        const cv::Vec3d t_gt(0.12, -0.07, 0.68);

        std::vector<Correspondence3D> corrs;
        // 30 true inliers + 170 random outliers (85% outlier ratio!)
        for (int i = 0; i < 30; ++i) {
            Correspondence3D c;
            c.q_cad = cv::Vec3f(uni(rng), uni(rng), uni(rng));
            const cv::Vec3d p = R_gt * cv::Vec3d(c.q_cad[0], c.q_cad[1], c.q_cad[2]) + t_gt;
            c.p_obs = cv::Vec3f(static_cast<float>(p[0]), static_cast<float>(p[1]), static_cast<float>(p[2]));
            c.weight = 0.9f;
            corrs.push_back(c);
        }
        for (int i = 0; i < 170; ++i) {
            Correspondence3D c;
            c.q_cad = cv::Vec3f(uni(rng), uni(rng), uni(rng));
            c.p_obs = cv::Vec3f(out_dist(rng), out_dist(rng), 0.7f + out_dist(rng));
            c.weight = 0.8f;
            corrs.push_back(c);
        }

        KissCompatibilityGraph::Config cfg;
        cfg.distance_tol_m = 0.005;
        cfg.inlier_gate_m = 0.008;
        auto hyp = KissCompatibilityGraph::solveSingleBest(corrs, cfg);
        const double t_err_mm = cv::norm(hyp.t - t_gt) * 1000.0;
        const double r_err_deg = cv::norm(so3Log(hyp.R * R_gt.t())) * 180.0 / 3.14159265358979323846;
        if (!hyp.valid || t_err_mm > 1.0 || r_err_deg > 0.5) {
            std::cerr << "[FAIL] KissCompatibilityGraph failed under 85% outliers (t_err=" << t_err_mm << "mm)\n";
            return 2;
        }
        std::cout << "[PASS] Layer 1: KissCompatibilityGraph (85% outliers -> t_err="
                  << t_err_mm << " mm, r_err=" << r_err_deg << " deg, inliers=" << hyp.inlier_indices.size() << ")\n";
    }

    // 3. ObjectTsdfVolume + ModelFreeTracker Synthetic Sphere Tracking & Reconstruction
    {
        CameraIntrinsics intr(320, 240, 310.0, 310.0, 160.0, 120.0, 0.001);
        auto renderSphereFrame = [&](const cv::Vec3d& center_cam, double radius_m) -> RgbdFrame {
            RgbdFrame f;
            f.width = 320; f.height = 240; f.intrinsics = intr; f.depth_scale = 0.001;
            f.rgb = cv::Mat(240, 320, CV_8UC3, cv::Scalar(35, 40, 45));
            f.depth_z16 = cv::Mat::zeros(240, 320, CV_16UC1);
            for (int y = 0; y < 240; ++y) {
                for (int x = 0; x < 320; ++x) {
                    const cv::Vec3d ray((x - intr.cx) / intr.fx, (y - intr.cy) / intr.fy, 1.0);
                    const cv::Vec3d dir = ray * (1.0 / cv::norm(ray));
                    const cv::Vec3d oc = -center_cam;
                    const double b = oc.dot(dir);
                    const double c = oc.dot(oc) - radius_m * radius_m;
                    const double disc = b * b - c;
                    if (disc > 0.0) {
                        const double t_hit = -b - std::sqrt(disc);
                        if (t_hit > 0.15) {
                            const double z = t_hit * dir[2];
                            f.depth_z16.at<uint16_t>(y, x) = static_cast<uint16_t>(std::round(z * 1000.0));
                            f.rgb.at<cv::Vec3b>(y, x) = cv::Vec3b(60, 180 + (x % 40), 220 - (y % 40));
                        }
                    }
                }
            }
            return f;
        };

        ModelFreeTracker tracker(1);
        RgbdFrame f0 = renderSphereFrame(cv::Vec3d(0.0, 0.0, 0.50), 0.055);
        if (!tracker.initFromClick(f0, cv::Point(160, 120), "test_sphere")) {
            std::cerr << "[FAIL] ModelFreeTracker click initialization\n";
            return 3;
        }

        ObjectPose p_last;
        for (int k = 1; k <= 6; ++k) {
            RgbdFrame fk = renderSphereFrame(cv::Vec3d(0.005 * k, -0.003 * k, 0.50), 0.055);
            p_last = tracker.processFrame(fk);
        }
        CanonicalMesh mesh = tracker.extractLiveMesh(false);
        if (!p_last.valid || mesh.empty()) {
            std::cerr << "[FAIL] ModelFreeTracker tracking or live TSDF mesh extraction\n";
            return 4;
        }
        std::cout << "[PASS] Layer 2: ModelFreeTracker Point2Pose + Live TSDF (mesh_tris="
                  << mesh.triangleCount() << ", latency=" << tracker.lastLatencyMs() << " ms)\n";
    }

    std::cout << "=== ALL ZERO2CAD TESTS PASSED ===\n";
    return 0;
}
