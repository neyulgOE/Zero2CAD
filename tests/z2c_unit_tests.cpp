#include "CADMaskMatcher.h"
#include "TemporalPoseTracker.h"
#include "UniversalPoseEstimator.h"
#include "z2c/cad/CADHierarchyBuilder.h"
#include "z2c/engine/ModelFreeTracker.h"
#include "z2c/engine/SceneGraphManager.h"
#include "z2c/engine/SmartKeyframeCollector.h"
#include "z2c/hal/CanonicalMesh.h"
#include "z2c/hal/ISensorSource.h"
#include "z2c/hal/MuJoCoSimSource.h"
#include "z2c/primitives/KissCompatibilityGraph.h"
#include "z2c/primitives/ObjectTsdfVolume.h"
#include "z2c/primitives/Schur6D.h"

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <string>
#include <thread>
#ifdef _WIN32
#include <process.h>
#else
#include <unistd.h>
#endif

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

static RgbdFrame renderSyntheticTabletopCube(const CameraIntrinsics& intr,
                                             const cv::Matx33d& R_cube,
                                             const cv::Vec3d& t_cube) {
    RgbdFrame f;
    f.width = static_cast<uint32_t>(intr.width);
    f.height = static_cast<uint32_t>(intr.height);
    f.intrinsics = intr;
    f.depth_scale = 0.001;
    f.rgb = cv::Mat(intr.height, intr.width, CV_8UC3, cv::Scalar(20, 22, 26));
    f.depth_z16 = cv::Mat::zeros(intr.height, intr.width, CV_16UC1);
    cv::Mat zbuf(intr.height, intr.width, CV_64F, cv::Scalar(10.0));

    // Dense stationary colorful tabletop plane at y_cam = +0.045m
    for (int v = intr.height * 135 / 240; v < intr.height; ++v) {
        const double dir_y = (v - intr.cy) / intr.fy;
        if (dir_y <= 1e-4) continue;
        const double z = 0.045 / dir_y;
        if (z < 0.14 || z > 0.60) continue;
        for (int u = 0; u < intr.width; ++u) {
            const double x = (u - intr.cx) * z / intr.fx;
            if (std::abs(x) > 0.28) continue;
            zbuf.at<double>(v, u) = z;
            f.depth_z16.at<uint16_t>(v, u) = static_cast<uint16_t>(std::round(z * 1000.0));
            const uint8_t tx = static_cast<uint8_t>((int((x + 0.3) * 180) ^ int(z * 210)) & 0x5F);
            f.rgb.at<cv::Vec3b>(v, u) = cv::Vec3b(45 + tx, 95 + (tx / 2), 65 + (tx % 40));
        }
    }

    // Dense textured 6cm cube faces (half = 0.030m, centered at t_cube)
    auto splatFace = [&](int fixed_axis, double sign) {
        const double half = 0.030;
        for (double a = -half; a <= half; a += 0.0006) {
            for (double b = -half; b <= half; b += 0.0006) {
                cv::Vec3d po;
                if (fixed_axis == 2)      po = cv::Vec3d(a, b, sign * half);
                else if (fixed_axis == 0) po = cv::Vec3d(sign * half, a, b);
                else                      po = cv::Vec3d(a, sign * half, b);
                const cv::Vec3d pc = R_cube * po + t_cube;
                if (pc[2] <= 0.12) continue;
                const int u = static_cast<int>(std::round(pc[0] * intr.fx / pc[2] + intr.cx));
                const int v = static_cast<int>(std::round(pc[1] * intr.fy / pc[2] + intr.cy));
                if (u >= 0 && u < intr.width && v >= 0 && v < intr.height && pc[2] < zbuf.at<double>(v, u)) {
                    zbuf.at<double>(v, u) = pc[2];
                    f.depth_z16.at<uint16_t>(v, u) = static_cast<uint16_t>(std::round(pc[2] * 1000.0));
                    const int cx_i = static_cast<int>(std::floor((a + half) / 0.020));
                    const int cy_i = static_cast<int>(std::floor((b + half) / 0.020));
                    const uint8_t pat = static_cast<uint8_t>((std::abs(int(a * 900)) ^ std::abs(int(b * 700))) & 0x1F);
                    const uint8_t cr = ((cx_i + cy_i) % 2 == 0) ? 235 : 55;
                    const uint8_t cg = (cx_i == 1) ? 225 : 95;
                    const uint8_t cb = (cy_i == 1) ? 220 : 60;
                    f.rgb.at<cv::Vec3b>(v, u) = cv::Vec3b(
                        static_cast<uint8_t>(std::min(255, cb + pat)),
                        static_cast<uint8_t>(std::min(255, cg + pat)),
                        static_cast<uint8_t>(std::min(255, cr - pat)));
                }
            }
        }
    };
    for (int ax = 0; ax < 3; ++ax) { splatFace(ax, -1.0); splatFace(ax, 1.0); }
    return f;
}

static cv::Matx33d rotY(double deg) {
    const double rad = deg * 3.14159265358979323846 / 180.0;
    const double c = std::cos(rad), s = std::sin(rad);
    return cv::Matx33d(c, 0, s, 0, 1, 0, -s, 0, c);
}

static std::filesystem::path resolveLiveScansDir(const std::string& explicit_dir) {
    namespace fs = std::filesystem;
    std::error_code ec;
    if (!explicit_dir.empty()) {
        return fs::path(explicit_dir);
    }
    if (const char* env_dir = std::getenv("Z2C_TEST_DATA_DIR")) {
        if (*env_dir != '\0') {
            return fs::path(env_dir);
        }
    }
    for (const char* rel : {"output/3d_reconstruction/live_scans", "../output/3d_reconstruction/live_scans"}) {
        fs::path p(rel);
        if (fs::exists(p, ec) && fs::is_directory(p, ec)) {
            return p;
        }
    }
    return {};
}

static RgbdFrame loadSessionRgbdFrame(const std::filesystem::path& session_dir,
                                      const std::string& filename,
                                      const CameraIntrinsics& intr) {
    namespace fs = std::filesystem;
    RgbdFrame f;
    f.rgb = cv::imread((session_dir / "rgb" / filename).string(), cv::IMREAD_COLOR);
    f.depth_z16 = cv::imread((session_dir / "depth_raw" / filename).string(), cv::IMREAD_UNCHANGED);
    f.width = static_cast<uint32_t>(f.rgb.cols);
    f.height = static_cast<uint32_t>(f.rgb.rows);
    f.intrinsics = intr;
    f.depth_scale = intr.depth_scale;
    return f;
}

int main(int argc, char** argv) {
    bool run_unit = true;
    bool run_integration = false;
    std::string data_dir_arg;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--unit-only") {
            run_unit = true;
            run_integration = false;
        } else if (arg == "--integration-only") {
            run_unit = false;
            run_integration = true;
        } else if (arg == "--all" || arg == "--integration") {
            run_unit = true;
            run_integration = true;
        } else if (arg == "--data-dir" && i + 1 < argc) {
            data_dir_arg = argv[++i];
        } else if (arg == "--help" || arg == "-h") {
            std::cout << "Usage: " << argv[0]
                      << " [--unit-only (default) | --integration-only | --all] [--data-dir <live_scans_dir>]\n";
            return 0;
        }
    }

    const std::filesystem::path live_scans_root = resolveLiveScansDir(data_dir_arg);
    std::cout << "=== Zero2CAD Unified Architecture Tests (unit=" << run_unit
              << ", integration=" << run_integration << ") ===\n";

    if (run_unit) {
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

    // 4. In-Hand Skin Rejection + SceneGraphManager Thread-Safe Snapshot + CAD Tracker Occlusion Re-ID
    {
        CameraIntrinsics intr(320, 240, 310.0, 310.0, 160.0, 120.0, 0.001);
        RgbdFrame f;
        f.width = 320; f.height = 240; f.intrinsics = intr; f.depth_scale = 0.001;
        f.rgb = cv::Mat(240, 320, CV_8UC3, cv::Scalar(30, 35, 40));
        f.depth_z16 = cv::Mat::zeros(240, 320, CV_16UC1);

        // Blue-textured object at x=[110..180], y=[80..160] + adjacent human skin hand at x=[181..225] same Z=500mm!
        for (int y = 80; y <= 160; ++y) {
            for (int x = 110; x <= 225; ++x) {
                f.depth_z16.at<uint16_t>(y, x) = 500;
                if (x <= 180) {
                    const uint8_t pat = static_cast<uint8_t>(((x * 37) ^ (y * 53)) & 0x7F);
                    f.rgb.at<cv::Vec3b>(y, x) = cv::Vec3b(180 + (pat % 60), 90 + (pat % 50), 25 + (pat % 30));
                } else {
                    // Typical YCrCb skin tone BGR=(115, 148, 205)
                    f.rgb.at<cv::Vec3b>(y, x) = cv::Vec3b(115, 148, 205);
                }
            }
        }

        SceneGraphManager mgr;
        const int id = mgr.spawnModelFreeFromClick(f, cv::Point(145, 120), "cup_in_hand");
        if (id <= 0) {
            std::cerr << "[FAIL] SceneGraphManager spawnModelFreeFromClick\n";
            return 5;
        }
        uint64_t rev = 0;
        bool cov_mode = true;
        SceneRenderSnapshot snap = mgr.captureRenderSnapshot(true, true, true, rev, cov_mode);
        if (!snap.has_new_live_mesh || snap.combined_fg_mask.empty()) {
            std::cerr << "[FAIL] SceneGraphManager thread-safe snapshot\n";
            return 6;
        }
        // Verify skin region at (205, 120) was cleanly rejected despite 0mm depth jump!
        if (snap.combined_fg_mask.at<uint8_t>(120, 205) != 0) {
            std::cerr << "[FAIL] In-hand skin pixel leaked into foreground mask\n";
            return 7;
        }

        // Verify CAD TemporalPoseTracker f2m Landmark Harvesting & Long-Range Occlusion Re-ID
        tmcad::TemporalPoseTracker cad_trk;
        cad_trk.configure(0.14, cv::Vec3d(-0.04, -0.04, -0.04), cv::Vec3d(0.04, 0.04, 0.04), false, {});
        cad_trk.setEnabled(true);

        tmcad::PoseRefinerCallbacks cb;
        cb.getVisibleCadPoints = [](const ObjectPose&, const CameraIntrinsics&, int, int, std::vector<cv::Vec3d>& out) {
            out.clear();
            for (double y = -0.035; y <= 0.035; y += 0.007) {
                for (double x = -0.035; x <= 0.035; x += 0.007) {
                    out.emplace_back(x, y, 0.0);
                }
            }
        };
        cb.evaluatePose = [](const std::vector<cv::Vec3f>& fg, const cv::Mat&, double, ObjectPose& p, const CameraIntrinsics&) {
            p.inliers_count = static_cast<int>(fg.size());
            p.rmse_m = 0.002;
            p.confidence = 0.88f;
            return fg.size() >= 20;
        };
        cb.finalizeGeometry = [](ObjectPose& p, const CameraIntrinsics&, int, int) {
            p.bbox_2d = cv::Rect2f(110, 80, 70, 80);
        };

        ObjectPose init_p;
        init_p.valid = true;
        init_p.R = cv::Matx33d::eye();
        init_p.t = cv::Vec3d(-0.024, 0.0, 0.50);
        init_p.confidence = 0.90f;
        init_p.rmse_m = 0.002;
        init_p.inliers_count = 120;
        init_p.bbox_2d = cv::Rect2f(110, 80, 70, 80);

        cad_trk.updateFromGlobal(init_p, f.rgb, cv::Vec4d(0, -1, 0, 0), false, intr, cb, snap.combined_fg_mask, f.depth_z16);
        if (!cad_trk.isTrackingActive() || cad_trk.landmarkCount() < 8) {
            std::cerr << "[FAIL] CAD TemporalPoseTracker failed to harvest f2m landmarks (cnt=" << cad_trk.landmarkCount() << ")\n";
            return 8;
        }

        // Simulate 6 frames of 100% occlusion -> tracker enters LOST with frozen Occlusion Re-ID bank
        ObjectPose empty_p;
        for (int m = 0; m < 6; ++m) {
            ObjectPose tmp = empty_p;
            cad_trk.updateFromGlobal(tmp, cv::Mat(), cv::Vec4d(0, -1, 0, 0), false, intr, cb);
        }
        if (!cad_trk.hasOccludedMemory()) {
            std::cerr << "[FAIL] CAD TemporalPoseTracker did not preserve Occluded Re-ID memory\n";
            return 9;
        }

        // Object reappears -> instant < 2.5 ms Re-ID recovery without global search!
        ObjectPose rec_p;
        std::vector<cv::Vec3f> rec_fg;
        if (!cad_trk.tryRelocalizeFromMemory(f.rgb, f.depth_z16, intr, cb, rec_p, rec_fg) ||
            !rec_p.valid || cv::norm(rec_p.t - init_p.t) > 0.015) {
            std::cerr << "[FAIL] CAD TemporalPoseTracker tryRelocalizeFromMemory failed\n";
            return 10;
        }
        std::cout << "[PASS] Layer 2 & 4: In-Hand Skin Guard + Thread-Safe Snapshot + CAD Occlusion Re-ID (landmarks="
                  << cad_trk.landmarkCount() << ")\n";
    }

    // 5. Tabletop 6cm Textured Cube: Support-Plane Exclusion + Volumetric Centroid + Shift/Rotate Stability
    {
        CameraIntrinsics intr(320, 240, 310.0, 310.0, 160.0, 120.0, 0.001);
        auto renderTabletopCube = [&](const cv::Matx33d& R_cube, const cv::Vec3d& t_cube) -> RgbdFrame {
            return renderSyntheticTabletopCube(intr, R_cube, t_cube);
        };

        const cv::Vec3d t0(0.0, 0.015, 0.30); // bottom y=0.045m rests cleanly on tabletop y=0.045m
        const cv::Matx33d R0 = rotY(0.0);
        RgbdFrame f0 = renderTabletopCube(R0, t0);

        ModelFreeTracker cube_trk(7);
        // Intentionally drag a loose box overlapping the tabletop below!
        if (!cube_trk.initFromBox(f0, cv::Rect(118, 96, 86, 86), "rubix")) {
            std::cerr << "[FAIL] Tabletop cube initFromBox failed\n";
            return 11;
        }
        const ObjectPose p0 = cube_trk.processFrame(f0);
        if (!p0.valid || p0.t[2] < 0.278) {
            std::cerr << "[FAIL] Volumetric center Z not pushed into cube interior: z=" << p0.t[2] << "\n";
            return 12;
        }

        cv::Vec3d t_curr = t0;
        cv::Matx33d R_curr = R0;
        ObjectPose p_last = p0;
        for (int k = 1; k <= 6; ++k) {
            t_curr = t0 + cv::Vec3d(0.006 * k, 0.0, -0.004 * k);
            R_curr = rotY(3.5 * k);
            RgbdFrame fk = renderTabletopCube(R_curr, t_curr);
            p_last = cube_trk.processFrame(fk);
        }
        const double trans_disp_err_mm = cv::norm((p_last.t - p0.t) - (t_curr - t0)) * 1000.0;
        const cv::Matx33d R_delta_est = p_last.R * p0.R.t();
        const cv::Matx33d R_delta_gt = R_curr * R0.t();
        const cv::Matx33d R_err_m = R_delta_est * R_delta_gt.t();
        const double tr = std::clamp((R_err_m(0,0) + R_err_m(1,1) + R_err_m(2,2) - 1.0) * 0.5, -1.0, 1.0);
        const double rot_err_deg = std::acos(tr) * 180.0 / 3.14159265358979323846;

        CanonicalMesh cube_mesh = cube_trk.extractLiveMesh(false);
        cv::Vec3d m_mn(1e9,1e9,1e9), m_mx(-1e9,-1e9,-1e9);
        for (const auto& v : cube_mesh.vertices) {
            for (int a = 0; a < 3; ++a) { m_mn[a] = std::min(m_mn[a], v[a]); m_mx[a] = std::max(m_mx[a], v[a]); }
        }
        const double mesh_span = cube_mesh.vertices.empty() ? 0.0 : cv::norm(m_mx - m_mn);
        if (!p_last.valid || trans_disp_err_mm > 6.5 || rot_err_deg > 6.5 || mesh_span > 0.13) {
            std::cerr << "[FAIL] Tabletop cube tracking/isolation failed: valid=" << p_last.valid
                      << " t_err_mm=" << trans_disp_err_mm << " r_err_deg=" << rot_err_deg
                      << " mesh_span=" << mesh_span << "\n";
            return 13;
        }
        std::cout << "[PASS] Layer 2 Tabletop Cube: center_z=" << p0.t[2]
                  << "m | t_err=" << trans_disp_err_mm << "mm | r_err=" << rot_err_deg
                  << "deg | span=" << mesh_span * 1000.0 << "mm\n";
    }

    // 6. Zero-Click SmartKeyframeCollector: Auto Tabletop/Object Segmentation + Sharpness Gate + 2-Pass Auto-Snap
    {
        namespace fs = std::filesystem;
        const std::string tmp_dir = "/tmp/z2c_smart_collector_test";
        std::error_code ec;
        fs::remove_all(tmp_dir, ec);

        CameraIntrinsics intr(320, 240, 310.0, 310.0, 160.0, 120.0, 0.001);
        SmartKeyframeCollector collector;
        collector.startCapture(1, tmp_dir, intr);

        auto feedSteadyView = [&](double yaw_deg, bool blur) -> SmartFrameStatus {
            RgbdFrame f = renderSyntheticTabletopCube(intr, rotY(yaw_deg), cv::Vec3d(0.0, 0.015, 0.30));
            if (blur) {
                cv::GaussianBlur(f.rgb, f.rgb, cv::Size(21, 21), 8.0);
            }
            SmartFrameStatus last_st;
            for (int k = 0; k < 12; ++k) {
                last_st = collector.processFrame(f);
            }
            return last_st;
        };

        // Pass 1 view 1 (sharp -> auto-snaps #0, sets rolling sharpness baseline)
        SmartFrameStatus st1 = feedSteadyView(0.0, false);
        if (!st1.object_detected || !st1.has_table_plane ||
            st1.obb_half_extents[0] < 0.022 || st1.obb_half_extents[1] < 0.022 || st1.obb_half_extents[2] < 0.022) {
            std::cerr << "[FAIL] SmartCollector zero-click detection/OBB invalid: det=" << st1.object_detected
                      << " table=" << st1.has_table_plane << " ext=" << st1.obb_half_extents << "\n";
            return 14;
        }
        const int after_v1 = collector.passCount(1);
        // Feeding identical stationary view must NOT snap a duplicate!
        feedSteadyView(0.0, false);
        feedSteadyView(0.0, false);
        if (collector.passCount(1) != after_v1 || after_v1 != 1) {
            std::cerr << "[FAIL] SmartCollector snapped duplicate on unchanged view: after_v1=" << after_v1
                      << " now=" << collector.passCount(1) << "\n";
            return 14;
        }

        // Feed heavily blurred novel angle -> sharpness gate must reject it
        feedSteadyView(28.0, true);
        if (collector.passCount(1) != after_v1) {
            std::cerr << "[FAIL] SmartCollector accepted a heavily blurred frame!\n";
            return 15;
        }

        // Feed sharp rotated Pass 1 views (+25 deg, +55 deg)
        feedSteadyView(25.0, false);
        feedSteadyView(55.0, false);
        if (collector.passCount(1) < 2) {
            std::cerr << "[FAIL] SmartCollector Pass 1 expected >= 2 snaps, got " << collector.passCount(1) << "\n";
            return 16;
        }

        // Switch to Pass 2 (flipped bottom) and feed sharp novel views
        collector.switchPass(2);
        feedSteadyView(180.0, false);
        feedSteadyView(210.0, false);
        if (collector.passCount(2) < 2 || collector.totalSnapped() < 4) {
            std::cerr << "[FAIL] SmartCollector Pass 2 snaps failed: p1=" << collector.passCount(1)
                      << " p2=" << collector.passCount(2) << "\n";
            return 17;
        }

        const bool files_ok =
            fs::exists(fs::path(tmp_dir) / "intrinsics.json") &&
            fs::exists(fs::path(tmp_dir) / "smart_manifest.json") &&
            fs::exists(fs::path(tmp_dir) / "rgb" / "000000.png") &&
            fs::exists(fs::path(tmp_dir) / "depth_raw" / "000000.png") &&
            fs::exists(fs::path(tmp_dir) / "init_masks" / "000000.png");
        fs::remove_all(tmp_dir, ec);
        if (!files_ok) {
            std::cerr << "[FAIL] SmartCollector manifest or keyframe image files missing on disk!\n";
            return 18;
        }
        std::cout << "[PASS] SmartKeyframeCollector: Zero-Click Table+Cube, Blur & Duplicate Gate PASS | L1="
                  << collector.passCount(1) << " L2=" << collector.passCount(2) << "\n";
    }
    }  // end if (run_unit) for Suites 1..6

    // 7. SmartKeyframeCollector Fixed-Camera Rotation (Solid Faces, Monochrome 3D Shape, Forearm Guard & Real Scans)
    {
        namespace fs = std::filesystem;
        std::error_code ec;
        CameraIntrinsics intr(320, 240, 310.0, 310.0, 160.0, 120.0, 0.001);

        if (run_unit) {

        auto renderBoxWithOptionals = [&](const cv::Matx33d& R_box,
                                          const cv::Vec3d& extents,
                                          const cv::Vec3b& solid_bgr,
                                          bool with_arm) -> RgbdFrame {
            RgbdFrame f;
            f.width = 320; f.height = 240; f.intrinsics = intr; f.depth_scale = 0.001;
            f.rgb = cv::Mat(240, 320, CV_8UC3, cv::Scalar(22, 24, 28));
            f.depth_z16 = cv::Mat::zeros(240, 320, CV_16UC1);
            cv::Mat zbuf(240, 320, CV_64F, cv::Scalar(10.0));

            // Stationary textured desk at y_cam = +0.045m
            for (int v = 135; v < 240; ++v) {
                const double dir_y = (v - intr.cy) / intr.fy;
                if (dir_y <= 1e-4) continue;
                const double z = 0.045 / dir_y;
                if (z < 0.14 || z > 0.65) continue;
                for (int u = 0; u < 320; ++u) {
                    const double x = (u - intr.cx) * z / intr.fx;
                    if (std::abs(x) > 0.28) continue;
                    zbuf.at<double>(v, u) = z;
                    f.depth_z16.at<uint16_t>(v, u) = static_cast<uint16_t>(std::round(z * 1000.0));
                    const uint8_t tx = static_cast<uint8_t>((int((x + 0.3) * 180) ^ int(z * 210)) & 0x5F);
                    f.rgb.at<cv::Vec3b>(v, u) = cv::Vec3b(45 + tx, 95 + (tx / 2), 65 + (tx % 40));
                }
            }

            const cv::Vec3d t_box(0.0, 0.045 - extents[1], 0.28);
            auto splat = [&](int fixed_axis, double sign) {
                for (double a = -1.0; a <= 1.0; a += 0.025) {
                    for (double b = -1.0; b <= 1.0; b += 0.025) {
                        cv::Vec3d po(a * extents[0], b * extents[1], sign * extents[2]);
                        if (fixed_axis == 0) po = cv::Vec3d(sign * extents[0], a * extents[1], b * extents[2]);
                        else if (fixed_axis == 1) po = cv::Vec3d(a * extents[0], sign * extents[1], b * extents[2]);
                        const cv::Vec3d pc = R_box * po + t_box;
                        if (pc[2] <= 0.12) continue;
                        const int u = static_cast<int>(std::round(pc[0] * intr.fx / pc[2] + intr.cx));
                        const int v = static_cast<int>(std::round(pc[1] * intr.fy / pc[2] + intr.cy));
                        if (u >= 0 && u < 320 && v >= 0 && v < 240 && pc[2] < zbuf.at<double>(v, u)) {
                            zbuf.at<double>(v, u) = pc[2];
                            f.depth_z16.at<uint16_t>(v, u) = static_cast<uint16_t>(std::round(pc[2] * 1000.0));
                            f.rgb.at<cv::Vec3b>(v, u) = solid_bgr;
                        }
                    }
                }
            };
            for (int ax = 0; ax < 3; ++ax) { splat(ax, -1.0); splat(ax, 1.0); }

            if (with_arm) {
                // Foreground forearm reaching from top-left border down to touch top of object at Z=0.25m
                for (int y = 0; y <= 135; ++y) {
                    const int x_max = std::min(210, 80 + y);
                    for (int x = 0; x <= x_max; ++x) {
                        const double z = 0.250;
                        if (z < zbuf.at<double>(y, x)) {
                            zbuf.at<double>(y, x) = z;
                            f.depth_z16.at<uint16_t>(y, x) = static_cast<uint16_t>(std::round(z * 1000.0));
                            f.rgb.at<cv::Vec3b>(y, x) = cv::Vec3b(120, 150, 195);
                        }
                    }
                }
            }
            return f;
        };

        // 7a. Fixed-camera solid-color face turns (White -> Green -> Red -> Orange, stationary desk, zero corners)
        {
            const std::string d7a = "/tmp/z2c_test_solid";
            fs::remove_all(d7a, ec);
            SmartKeyframeCollector col;
            col.startCapture(1, d7a, intr);
            const std::vector<cv::Vec3b> cols = {
                {232, 232, 232}, {45, 200, 75}, {35, 45, 220}, {35, 130, 235}
            };
            for (const auto& bgr : cols) {
                RgbdFrame f = renderBoxWithOptionals(rotY(0.0), cv::Vec3d(0.028, 0.028, 0.028), bgr, false);
                for (int k = 0; k < 8; ++k) col.processFrame(f);
            }
            const int got = col.passCount(1);
            fs::remove_all(d7a, ec);
            if (got != 4) {
                std::cerr << "[FAIL] Solid-color fixed-camera rotation expected 4 snaps, got " << got << "\n";
                return 19;
            }
        }

        // 7b. Monochrome matte-gray asymmetric box rotated 0 -> 38 -> 78 deg (stationary desk, 0 texture!)
        //     + 7c. Forearm occlusion touching top of cube must NOT hijack table & must block snap until hand leaves
        {
            const std::string d7b = "/tmp/z2c_test_mono";
            fs::remove_all(d7b, ec);
            SmartKeyframeCollector col;
            col.startCapture(1, d7b, intr);
            const cv::Vec3d asym_ext(0.017, 0.028, 0.036);
            const cv::Vec3b matte_gray(150, 150, 150);

            for (double yaw : {0.0, 38.0, 78.0}) {
                RgbdFrame f = renderBoxWithOptionals(rotY(yaw), asym_ext, matte_gray, false);
                for (int k = 0; k < 8; ++k) col.processFrame(f);
            }
            const int mono_snaps = col.passCount(1);
            if (mono_snaps < 3) {
                fs::remove_all(d7b, ec);
                std::cerr << "[FAIL] Monochrome 3D rotation expected >=3 snaps, got " << mono_snaps << "\n";
                return 20;
            }

            // Forearm reaches in to grab/flip the cube at a new angle (RGB changed to orange too!)
            SmartFrameStatus arm_st;
            RgbdFrame f_arm = renderBoxWithOptionals(rotY(115.0), asym_ext, cv::Vec3b(35, 130, 235), true);
            for (int k = 0; k < 8; ++k) arm_st = col.processFrame(f_arm);
            if (!arm_st.has_table_plane || arm_st.plane_abcd[1] > -0.5 || !arm_st.hand_detected ||
                col.passCount(1) != mono_snaps) {
                fs::remove_all(d7b, ec);
                std::cerr << "[FAIL] Forearm guard failed: table=" << arm_st.has_table_plane
                          << " ny=" << arm_st.plane_abcd[1] << " hand=" << arm_st.hand_detected
                          << " snaps=" << col.passCount(1) << " vs " << mono_snaps << "\n";
                return 21;
            }

            // Hand withdraws after flipping -> snaps immediately!
            RgbdFrame f_clean = renderBoxWithOptionals(rotY(115.0), asym_ext, cv::Vec3b(35, 130, 235), false);
            for (int k = 0; k < 8; ++k) col.processFrame(f_clean);
            const int after_release = col.passCount(1);
            fs::remove_all(d7b, ec);
            if (after_release <= mono_snaps) {
                std::cerr << "[FAIL] Failed to snap after forearm withdrawal (" << after_release << ")\n";
                return 22;
            }
        }
        }  // end if (run_unit) for 7a..7c

        // 7d. Replay real recorded RealSense keyframes (opt-in integration suite)
        if (run_integration) {
            const fs::path real_s1 = live_scans_root / "vat_quet_moi/session_20261206_170404";
            const fs::path real_s2 = live_scans_root / "vat_quet_moi/session_20261206_170418";
            if (!live_scans_root.empty() &&
                fs::exists(real_s1 / "rgb/000001.png") &&
                fs::exists(real_s2 / "rgb/000008.png")) {
                CameraIntrinsics rs_intr(640, 480, 608.632629, 608.561523, 314.511902, 251.522690, 0.001);
                const std::string d7r = "/tmp/z2c_test_real";
                fs::remove_all(d7r, ec);
                SmartKeyframeCollector col1;
                col1.startCapture(1, d7r, rs_intr);
                SmartFrameStatus r1_st;
                for (const char* fn : {"000000.png", "000001.png"}) {
                    RgbdFrame rf = loadSessionRgbdFrame(real_s1, fn, rs_intr);
                    for (int k = 0; k < 8; ++k) r1_st = col1.processFrame(rf);
                    std::cout << "  [real_s1 " << fn << "] det=" << r1_st.object_detected
                              << " tbl=" << r1_st.has_table_plane << " ny=" << r1_st.plane_abcd[1]
                              << " hand=" << r1_st.hand_detected << " lift=" << r1_st.lifted_in_hand
                              << " nov=" << r1_st.novelty_score << " reason=" << r1_st.gate_reason << "\n";
                }
                const int s1_got = col1.passCount(1);
                fs::remove_all(d7r, ec);
                if (s1_got != 2) {
                    std::cerr << "[FAIL] Real session_20261206_170404 (White->Green) expected 2 snaps, got " << s1_got << "\n";
                    return 23;
                }

                SmartKeyframeCollector col2;
                col2.startCapture(1, d7r, rs_intr);
                for (const char* fn : {"000000.png", "000001.png", "000002.png", "000005.png", "000008.png"}) {
                    RgbdFrame rf = loadSessionRgbdFrame(real_s2, fn, rs_intr);
                    for (int k = 0; k < 8; ++k) col2.processFrame(rf);
                }
                const int s2_clean_got = col2.passCount(1);
                SmartFrameStatus hand_f3 = col2.processFrame(loadSessionRgbdFrame(real_s2, "000003.png", rs_intr));
                for (int k = 0; k < 7; ++k) hand_f3 = col2.processFrame(loadSessionRgbdFrame(real_s2, "000003.png", rs_intr));
                const int s2_after_hand = col2.passCount(1);
                fs::remove_all(d7r, ec);
                if (s2_clean_got < 4 || !hand_f3.has_table_plane || hand_f3.plane_abcd[1] > -0.5 ||
                    !hand_f3.hand_detected || s2_after_hand != s2_clean_got) {
                    std::cerr << "[FAIL] Real session_20261206_170418 replay check: clean=" << s2_clean_got
                              << " f3_table=" << hand_f3.has_table_plane << " f3_ny=" << hand_f3.plane_abcd[1]
                              << " f3_hand=" << hand_f3.hand_detected << " after_hand=" << s2_after_hand << "\n";
                    return 24;
                }
                std::cout << "[PASS] Suite 7d Real Session Replay (170404 & 170418)\n";
            } else {
                std::cout << "[SKIP] Suite 7d Real Session Replay (sessions not found under live_scans_root)\n";
                if (!run_unit) {
                    return 77;
                }
            }
        }
        if (run_unit) {
            std::cout << "[PASS] SmartKeyframeCollector Rotation & Occlusion Guards (Solid/Mono/Arm)\n";
        }
    }

    // 8. Axisymmetric Low-Texture Hollow Paper Cup: axisymmetric detection + co-rotating coaster auto-snap
    if (run_unit) {
        namespace fs = std::filesystem;
        std::error_code ec;
        const std::string d8 = "/tmp/z2c_test_cup_coaster";
        fs::remove_all(d8, ec);

        CameraIntrinsics intr(320, 240, 310.0, 310.0, 160.0, 120.0, 0.001);
        SmartKeyframeCollector col;
        col.startCapture(1, d8, intr);

        // Build tilted tabletop with a rotating textured coaster disk under a plain white tapered hollow cup
        const cv::Vec3d t_cup(0.0, 0.020, 0.34);
        const cv::Vec3d n_tbl(0.0, -0.78, -0.625);
        const cv::Vec3d u_tbl(1.0, 0.0, 0.0);
        const cv::Vec3d v_tbl = n_tbl.cross(u_tbl) / cv::norm(n_tbl.cross(u_tbl));
        const cv::Vec3d n_unit = n_tbl / cv::norm(n_tbl);

        auto renderTableCupWithCoaster = [&](double coaster_deg) -> RgbdFrame {
            RgbdFrame f;
            f.width = 320; f.height = 240; f.intrinsics = intr; f.depth_scale = 0.001;
            f.rgb = cv::Mat(240, 320, CV_8UC3, cv::Scalar(24, 26, 30));
            f.depth_z16 = cv::Mat::zeros(240, 320, CV_16UC1);
            cv::Mat zbuf(240, 320, CV_64F, cv::Scalar(10.0));

            const double d_plane = -n_unit.dot(t_cup);
            const double ca = std::cos(coaster_deg * 3.14159265358979323846 / 180.0);
            const double sa = std::sin(coaster_deg * 3.14159265358979323846 / 180.0);
            for (int v = 0; v < 240; ++v) {
                for (int u = 0; u < 320; ++u) {
                    const cv::Vec3d ray((u - intr.cx) / intr.fx, (v - intr.cy) / intr.fy, 1.0);
                    const double denom = n_unit.dot(ray);
                    if (denom >= -0.05) continue;
                    const double t = -d_plane / denom;
                    if (t < 0.14 || t > 0.72) continue;
                    const cv::Vec3d p = ray * t;
                    const cv::Vec3d rel = p - t_cup;
                    const double lx = rel.dot(u_tbl);
                    const double ly = rel.dot(v_tbl);
                    const double r = std::hypot(lx, ly);
                    zbuf.at<double>(v, u) = t;
                    f.depth_z16.at<uint16_t>(v, u) = static_cast<uint16_t>(std::round(t * 1000.0));
                    if (r <= 0.088) {
                        // Co-rotating anti-aliased printed-cardboard coaster texture
                        const double rx = ca * lx - sa * ly;
                        const double ry = sa * lx + ca * ly;
                        const double ang = std::atan2(ry, rx);
                        const double val1 = std::sin(rx * 170.0) * std::cos(ry * 150.0) +
                                            0.6 * std::sin((rx + 0.5 * ry) * 290.0);
                        const bool wedge = (ang > -0.4 && ang < 0.9) || (ang > 1.7 && ang < 2.5);
                        const uint8_t cr = static_cast<uint8_t>(std::clamp(130.0 + 95.0 * val1 + (wedge ? 35.0 : -35.0), 20.0, 245.0));
                        const uint8_t cg = static_cast<uint8_t>(std::clamp(120.0 + 90.0 * std::sin(rx * 210.0 - ry * 190.0), 20.0, 245.0));
                        const uint8_t cb = static_cast<uint8_t>(std::clamp(115.0 + 85.0 * std::cos(rx * 130.0 + ry * 240.0), 20.0, 245.0));
                        f.rgb.at<cv::Vec3b>(v, u) = cv::Vec3b(cb, cg, cr);
                    } else {
                        // Stationary outer desk with subtle wood pattern
                        const uint8_t wd = static_cast<uint8_t>(65 + ((int(std::floor((lx + 0.4) * 50)) ^ int(std::floor((ly + 0.4) * 50))) & 1) * 45);
                        f.rgb.at<cv::Vec3b>(v, u) = cv::Vec3b(wd - 15, wd, wd + 10);
                    }
                }
            }

            // Plain white tapered paper cup sitting on t_cup (R=27.5mm..39mm, H=91mm)
            auto splatCupPoint = [&](double rad, double ang, double h, const cv::Vec3b& col) {
                const cv::Vec3d p = t_cup + u_tbl * (rad * std::cos(ang)) + v_tbl * (rad * std::sin(ang)) + n_unit * h;
                if (p[2] <= 0.12) return;
                const int u = static_cast<int>(std::round(p[0] * intr.fx / p[2] + intr.cx));
                const int v = static_cast<int>(std::round(p[1] * intr.fy / p[2] + intr.cy));
                if (u >= 0 && u < 320 && v >= 0 && v < 240 && p[2] < zbuf.at<double>(v, u)) {
                    zbuf.at<double>(v, u) = p[2];
                    f.depth_z16.at<uint16_t>(v, u) = static_cast<uint16_t>(std::round(p[2] * 1000.0));
                    f.rgb.at<cv::Vec3b>(v, u) = col;
                }
            };
            for (int ih = 0; ih <= 160; ++ih) {
                const double h = 0.091 * (ih / 160.0);
                const double r_out = 0.0275 + (0.0390 - 0.0275) * (h / 0.091);
                const double shade = 225.0 - 10.0 * (ih / 160.0);
                for (int ia = 0; ia < 480; ++ia) {
                    const double ang = 2.0 * 3.14159265358979323846 * ia / 480.0;
                    const double lam = std::max(0.55, 0.85 - 0.30 * std::sin(ang));
                    const uint8_t g = static_cast<uint8_t>(std::clamp(shade * lam, 120.0, 245.0));
                    splatCupPoint(r_out, ang, h, cv::Vec3b(g - 8, g - 2, g));
                    if (h >= 0.008) {
                        splatCupPoint(r_out - 0.0012, ang, h, cv::Vec3b(g - 28, g - 22, g - 20));
                    }
                }
            }
            for (int ir = 0; ir <= 24; ++ir) {
                const double rr = 0.0265 * (ir / 24.0);
                for (int ia = 0; ia < 120; ++ia) {
                    const double ang = 2.0 * 3.14159265358979323846 * ia / 120.0;
                    splatCupPoint(rr, ang, 0.0065, cv::Vec3b(190, 196, 200));
                }
            }
            return f;
        };

        SmartFrameStatus st_cup0;
        RgbdFrame f0 = renderTableCupWithCoaster(0.0);
        for (int k = 0; k < 8; ++k) st_cup0 = col.processFrame(f0);
        // Repeat exact same 0-deg view -> should NOT duplicate snap and MUST report axisymmetric_low_texture
        SmartFrameStatus st_cup_rep;
        for (int k = 0; k < 8; ++k) st_cup_rep = col.processFrame(f0);
        if (!st_cup_rep.axisymmetric_low_texture || col.passCount(1) != 1) {
            fs::remove_all(d8, ec);
            std::cerr << "[FAIL] Axisymmetric cup test failed: axisym=" << st_cup_rep.axisymmetric_low_texture
                      << " snaps=" << col.passCount(1)
                      << " det=" << st_cup_rep.object_detected << " tbl=" << st_cup_rep.has_table_plane
                      << " lift=" << st_cup_rep.lifted_in_hand << " ext=" << st_cup_rep.obb_half_extents
                      << " reason=" << st_cup_rep.gate_reason << "\n";
            return 25;
        }

        // Rotate textured coaster 25 deg and 55 deg under stationary cup & outer desk -> MUST auto-snap!
        for (double cdeg : {25.0, 55.0}) {
            RgbdFrame fc = renderTableCupWithCoaster(cdeg);
            for (int k = 0; k < 8; ++k) col.processFrame(fc);
        }
        const int cup_snaps = col.passCount(1);
        fs::remove_all(d8, ec);
        if (cup_snaps < 3) {
            std::cerr << "[FAIL] Co-rotating coaster ring failed to trigger auto-snap: expected >=3, got " << cup_snaps << "\n";
            return 26;
        }
        std::cout << "[PASS] Axisymmetric Low-Texture Cup & Coaster Ring Auto-Snap | axisym=1 snaps=" << cup_snaps << "\n";
    }

    // 9. Strict Auto-Snap Stability, Static ORB Veto, Top Hand-Swelling Veto, Manual Mode Readiness & Undo
    {
        namespace fs = std::filesystem;
        std::error_code ec;
        if (run_unit) {
        const std::string d9 = "/tmp/z2c_test_strict_readiness";
        fs::remove_all(d9, ec);

        CameraIntrinsics intr(320, 240, 310.0, 310.0, 160.0, 120.0, 0.001);
        SmartKeyframeCollector col;
        col.startCapture(1, d9, intr);

        auto renderTexturedTableCube = [&](double yaw_deg, double extra_top_m, uint8_t tint_shift) -> RgbdFrame {
            RgbdFrame f;
            f.width = 320; f.height = 240; f.intrinsics = intr; f.depth_scale = 0.001;
            f.rgb = cv::Mat(240, 320, CV_8UC3, cv::Scalar(24, 26, 30));
            f.depth_z16 = cv::Mat::zeros(240, 320, CV_16UC1);
            cv::Mat zbuf(240, 320, CV_64F, cv::Scalar(10.0));

            for (int v = 130; v < 240; ++v) {
                const double dir_y = (v - intr.cy) / intr.fy;
                if (dir_y <= 1e-4) continue;
                const double z = 0.048 / dir_y;
                if (z < 0.14 || z > 0.65) continue;
                for (int u = 0; u < 320; ++u) {
                    const double x = (u - intr.cx) * z / intr.fx;
                    if (std::abs(x) > 0.28) continue;
                    zbuf.at<double>(v, u) = z;
                    f.depth_z16.at<uint16_t>(v, u) = static_cast<uint16_t>(std::round(z * 1000.0));
                    const uint8_t tx = static_cast<uint8_t>((int((x + 0.4) * 160) ^ int(z * 190)) & 0x3F);
                    f.rgb.at<cv::Vec3b>(v, u) = cv::Vec3b(45 + tx, 85 + (tx / 2), 65 + (tx % 32));
                }
            }

            const cv::Matx33d Rb = rotY(yaw_deg);
            const cv::Vec3d t_b(0.0, 0.048 - 0.032, 0.28);
            const cv::Vec3d ext(0.032, 0.032, 0.032);
            static constexpr int kFaceBase[6][3] = {
                {195, 70, 55},   // -X: blue
                {55, 195, 70},   // +X: green
                {70, 185, 195},  // -Y: yellow-cyan
                {195, 195, 195}, // +Y: light gray
                {45, 75, 205},   // -Z: red
                {40, 145, 210},  // +Z: orange
            };
            for (int ax = 0; ax < 3; ++ax) {
                for (double sgn : {-1.0, 1.0}) {
                    const int fid = ax * 2 + (sgn > 0.0 ? 1 : 0);
                    for (double a = -1.0; a <= 1.0; a += 0.013) {
                        for (double b = -1.0; b <= 1.0; b += 0.013) {
                            cv::Vec3d po(a * ext[0], b * ext[1], sgn * ext[2]);
                            if (ax == 0) po = cv::Vec3d(sgn * ext[0], a * ext[1], b * ext[2]);
                            else if (ax == 1) po = cv::Vec3d(a * ext[0], sgn * ext[1], b * ext[2]);
                            const cv::Vec3d pc = Rb * po + t_b;
                            if (pc[2] <= 0.12) continue;
                            const int u = static_cast<int>(std::round(pc[0] * intr.fx / pc[2] + intr.cx));
                            const int v = static_cast<int>(std::round(pc[1] * intr.fy / pc[2] + intr.cy));
                            if (u >= 0 && u < 320 && v >= 0 && v < 240 && pc[2] < zbuf.at<double>(v, u)) {
                                zbuf.at<double>(v, u) = pc[2];
                                f.depth_z16.at<uint16_t>(v, u) = static_cast<uint16_t>(std::round(pc[2] * 1000.0));
                                const double fmod = 0.5 + 0.25 * (fid & 1);
                                const int pat = (((int(std::floor((a + 1.0) * 4.5)) + fid) ^ int(std::floor((b + 1.0) * 4.5))) & 1) ? 24 : -24;
                                const int cb = std::clamp(int(kFaceBase[fid][0] + 40 * std::sin(a * 7.0 * fmod) * std::cos(b * 8.0)) + pat + tint_shift, 20, 245);
                                const int cg = std::clamp(int(kFaceBase[fid][1] + 40 * std::cos(a * 9.0 + fid)) + pat + tint_shift, 20, 245);
                                const int cr = std::clamp(int(kFaceBase[fid][2] + 40 * std::sin(b * 8.0 + 2 * fid)) + pat + tint_shift, 20, 245);
                                f.rgb.at<cv::Vec3b>(v, u) = cv::Vec3b(static_cast<uint8_t>(cb), static_cast<uint8_t>(cg), static_cast<uint8_t>(cr));
                            }
                        }
                    }
                }
            }
            if (extra_top_m > 0.005) {
                // Detached hand palm hovering directly onto the top of the cube without touching image border
                const double y_top = 0.048 - 2.0 * ext[1] - extra_top_m;
                for (double xw = -0.025; xw <= 0.025; xw += 0.00045) {
                    for (double yh = y_top; yh <= 0.048 - 2.0 * ext[1] + 0.004; yh += 0.00045) {
                        const double z = 0.265;
                        const int u = static_cast<int>(std::round(xw * intr.fx / z + intr.cx));
                        const int v = static_cast<int>(std::round(yh * intr.fy / z + intr.cy));
                        if (u >= 0 && u < 320 && v >= 0 && v < 240 && z < zbuf.at<double>(v, u)) {
                            zbuf.at<double>(v, u) = z;
                            f.depth_z16.at<uint16_t>(v, u) = static_cast<uint16_t>(std::round(z * 1000.0));
                            f.rgb.at<cv::Vec3b>(v, u) = cv::Vec3b(135, 165, 210);
                        }
                    }
                }
            }
            return f;
        };

        auto feedN = [&](const RgbdFrame& f, int n) {
            SmartFrameStatus s;
            for (int k = 0; k < n; ++k) s = col.processFrame(f);
            return s;
        };

        // 9a. Initial snap + micro-jitter (< 6 deg rotation + brightness shift) must NOT snap duplicate!
        SmartFrameStatus st0 = feedN(renderTexturedTableCube(0.0, 0.0, 0), 10);
        SmartFrameStatus st_jit;
        std::string jit_log;
        RgbdFrame f_jit = renderTexturedTableCube(5.0, 0.0, 18);
        for (int k = 0; k < 10; ++k) {
            st_jit = col.processFrame(f_jit);
            if (st_jit.just_snapped) {
                jit_log = "k=" + std::to_string(k) + " nov=" + std::to_string(st_jit.novelty_score)
                        + " reason=" + st_jit.gate_reason + " sharp=" + std::to_string(st_jit.sharpness);
            }
        }
        if (col.passCount(1) != 1 || st_jit.distinct_views_p1 != 1) {
            fs::remove_all(d9, ec);
            std::cerr << "[FAIL] Suite 9a micro-jitter leaked duplicate snap: p1=" << col.passCount(1)
                      << " distinct=" << st_jit.distinct_views_p1 << " " << jit_log << "\n";
            return 27;
        }

        // 9b. Detached top hand-swelling (>28% taller than ref) must block auto-snap!
        SmartFrameStatus st_palm = feedN(renderTexturedTableCube(35.0, 0.042, 0), 10);
        if (col.passCount(1) != 1 || !st_palm.hand_detected) {
            fs::remove_all(d9, ec);
            std::cerr << "[FAIL] Suite 9b hand-swelling guard failed: p1=" << col.passCount(1)
                      << " hand=" << st_palm.hand_detected << " reason=" << st_palm.gate_reason << "\n";
            return 28;
        }

        // 9c. Manual spam on identical 0-deg angle must save files when user asks, yet NOT inflate readiness!
        col.pauseCapture();
        for (int s = 0; s < 4; ++s) {
            col.requestManualSnap();
            st_jit = col.processFrame(renderTexturedTableCube(0.0, 0.0, 0));
        }
        if (col.totalSnapped() != 5 || st_jit.distinct_views_p1 != 1 || st_jit.ready_to_build) {
            fs::remove_all(d9, ec);
            std::cerr << "[FAIL] Suite 9c manual duplicate spam spoofed readiness: total=" << col.totalSnapped()
                      << " distinct=" << st_jit.distinct_views_p1 << " ready=" << st_jit.ready_to_build << "\n";
            return 29;
        }

        // 9d. Undo removes last 4 manual duplicates cleanly back down to 1 snap!
        for (int u = 0; u < 4; ++u) {
            if (!col.undoLastSnap()) {
                fs::remove_all(d9, ec);
                std::cerr << "[FAIL] Suite 9d undoLastSnap returned false\n";
                return 30;
            }
        }
        if (col.totalSnapped() != 1 || fs::exists(fs::path(d9) / "rgb" / "000004.png")) {
            fs::remove_all(d9, ec);
            std::cerr << "[FAIL] Suite 9d undo did not clean files/counts: total=" << col.totalSnapped() << "\n";
            return 31;
        }

        // 9e. Full multi-angle rotation reaches ready_to_build == true
        col.startCapture(1, d9, intr);
        for (double a : {45.0, 95.0, 145.0, 200.0, 260.0}) {
            feedN(renderTexturedTableCube(a, 0.0, 0), 10);
        }
        col.switchPass(2);
        col.startCapture(2, d9, intr);
        SmartFrameStatus st_done;
        for (double a : {180.0, 235.0}) {
            st_done = feedN(renderTexturedTableCube(a, 0.0, 0), 10);
        }
        fs::remove_all(d9, ec);
        if (!st_done.ready_to_build || st_done.readiness_pct < 75 || st_done.distinct_views_p1 < 5 || st_done.distinct_views_p2 < 2) {
            std::cerr << "[FAIL] Suite 9e multi-angle readiness failed: ready=" << st_done.ready_to_build
                      << " pct=" << st_done.readiness_pct << " d1=" << st_done.distinct_views_p1
                      << " d2=" << st_done.distinct_views_p2 << "\n";
            return 32;
        }
        std::cout << "[PASS] Strict Auto-Snap Stability, Static ORB Veto, Readiness & Undo Suite\n";
        }  // end if (run_unit) for 9a..9e

        // 9f & 9g: Real recorded session replay tests (opt-in integration suite)
        if (run_integration) {
            const fs::path mug_dir = live_scans_root / "vat_quet_moi/session_20261207_140612";
            if (!live_scans_root.empty() &&
                fs::exists(mug_dir / "rgb/000000.png") &&
                fs::exists(mug_dir / "rgb/000015.png")) {
                const std::string d9m = "/tmp/z2c_test_mug_replay";
                fs::remove_all(d9m, ec);
                CameraIntrinsics rs_intr(640, 480, 608.632629, 608.561523, 314.511902, 251.522690, 0.001);
                SmartKeyframeCollector col_m;
                col_m.startCapture(1, d9m, rs_intr);
                int accepted_ids[28] = {0};
                for (int idx = 0; idx < 18; ++idx) {
                    char fn[32];
                    std::snprintf(fn, sizeof(fn), "%06d.png", idx);
                    RgbdFrame rf = loadSessionRgbdFrame(mug_dir, fn, rs_intr);
                    for (int k = 0; k < 10; ++k) {
                        const SmartFrameStatus s_m = col_m.processFrame(rf);
                        if (s_m.just_snapped) accepted_ids[idx] = 1;
                    }
                }
                const int mug_p1 = col_m.passCount(1);
                fs::remove_all(d9m, ec);
                if (mug_p1 >= 10 || accepted_ids[1] || accepted_ids[2] || accepted_ids[3] ||
                    accepted_ids[4] || accepted_ids[5] || accepted_ids[8] || accepted_ids[13]) {
                    std::cerr << "[FAIL] Suite 9f 140612 mug replay let duplicate/hand frames through: p1=" << mug_p1
                              << " a1=" << accepted_ids[1] << " a5=" << accepted_ids[5]
                              << " a8=" << accepted_ids[8] << " a13=" << accepted_ids[13] << "\n";
                    return 33;
                }
                std::cout << "[PASS] Suite 9f Real 140612 Mug Replay: rejected 01..05 duplicates & 08/13 arm grabs (kept "
                          << mug_p1 << " clean L1 views)\n";
            } else {
                std::cout << "[SKIP] Suite 9f Real 140612 Mug Replay (session not found)\n";
            }

            const fs::path cup_dir = live_scans_root / "paper_cup/session_20261207_160504";
            const fs::path cup_hand_sess = live_scans_root / "paper_cup/session_20261207_160236";
            if (!live_scans_root.empty() &&
                fs::exists(cup_dir / "rgb/000000.png") &&
                fs::exists(cup_dir / "rgb/000015.png")) {
                const std::string d9c = "/tmp/z2c_test_papercup_replay";
                fs::remove_all(d9c, ec);
                CameraIntrinsics rs_intr(640, 480, 608.632629, 608.561523, 314.511902, 251.522690, 0.001);
                SmartKeyframeCollector col_pc;
                col_pc.startCapture(1, d9c, rs_intr);
                SmartFrameStatus s_pc;
                for (int idx = 0; idx < 16; ++idx) {
                    char fn[32];
                    std::snprintf(fn, sizeof(fn), "%06d.png", idx);
                    RgbdFrame rf = loadSessionRgbdFrame(cup_dir, fn, rs_intr);
                    for (int k = 0; k < 10; ++k) {
                        s_pc = col_pc.processFrame(rf);
                    }
                }
                const int cup_p1 = col_pc.passCount(1);
                if (!s_pc.axisymmetric_low_texture || cup_p1 != 1) {
                    fs::remove_all(d9c, ec);
                    std::cerr << "[FAIL] Suite 9g real paper_cup 160504 replay: axisym=" << s_pc.axisymmetric_low_texture
                              << " p1=" << cup_p1 << " (expected axisym=1, p1=1)\n";
                    return 34;
                }
                if (fs::exists(cup_hand_sess / "rgb/000001.png") &&
                    fs::exists(cup_hand_sess / "depth_raw/000001.png")) {
                    RgbdFrame rf_h = loadSessionRgbdFrame(cup_hand_sess, "000001.png", rs_intr);
                    col_pc.pauseCapture();
                    col_pc.requestManualSnap();
                    const SmartFrameStatus st_hand = col_pc.processFrame(rf_h);
                    if (!st_hand.manual_rejected || col_pc.passCount(1) != 1) {
                        fs::remove_all(d9c, ec);
                        std::cerr << "[FAIL] Suite 9g manual hand-blocking check failed: rejected="
                                  << st_hand.manual_rejected << " p1=" << col_pc.passCount(1) << "\n";
                        return 35;
                    }
                }
                fs::remove_all(d9c, ec);
                std::cout << "[PASS] Suite 9g Real Paper Cup 160504 Replay: axisym=1, stopped background duplicate burst (p1=1) & blocked manual hand snap\n";
            } else {
                std::cout << "[SKIP] Suite 9g Real Paper Cup 160504 Replay (session not found)\n";
            }
        }
    }

    // 10. Surface-Voxel Coverage, Session A -> Session B Intrinsics Reset, & Transactional Keyframe I/O
    if (run_unit) {
        namespace fs = std::filesystem;
        std::error_code ec;

        // 10a. Empty frames across all 8 octants must yield 0 coverage; single view < 0.5; 8-octant sphere >= 0.75
        {
            ObjectTsdfVolume tsdf(64, 0.004);  // 256mm volume
            CameraIntrinsics intr(160, 120, 160.0, 160.0, 80.0, 60.0, 0.001);
            cv::Mat empty_bgr(120, 160, CV_8UC3, cv::Scalar(0, 0, 0));
            cv::Mat empty_dep = cv::Mat::zeros(120, 160, CV_16UC1);
            cv::Mat full_mask(120, 160, CV_8UC1, cv::Scalar(255));

            auto lookAtCamFromObj = [](const cv::Vec3d& cam_pos_obj) -> std::pair<cv::Matx33d, cv::Vec3d> {
                cv::Vec3d fwd = -cam_pos_obj / cv::norm(cam_pos_obj);  // +Z_cam toward origin
                cv::Vec3d up_hint = (std::abs(fwd[1]) < 0.8) ? cv::Vec3d(0.0, 1.0, 0.0) : cv::Vec3d(1.0, 0.0, 0.0);
                cv::Vec3d right = up_hint.cross(fwd);
                right /= cv::norm(right);
                cv::Vec3d down = fwd.cross(right);
                cv::Matx33d R(
                    right[0], right[1], right[2],
                    down[0],  down[1],  down[2],
                    fwd[0],   fwd[1],   fwd[2]);
                cv::Vec3d t = -(R * cam_pos_obj);
                return {R, t};
            };

            const std::vector<cv::Vec3d> oct_dirs = {
                {-1, -1, -1}, {1, -1, -1}, {-1, 1, -1}, {1, 1, -1},
                {-1, -1,  1}, {1, -1,  1}, {-1, 1,  1}, {1, 1,  1}
            };
            for (const auto& d : oct_dirs) {
                auto [R, t] = lookAtCamFromObj(d * 0.25);
                tsdf.integrateFrame(empty_bgr, empty_dep, full_mask, intr, R, t);
            }
            if (tsdf.observedOctantMask() != 0 || tsdf.computeAngularCoverageRatio() != 0.0f) {
                std::cerr << "[FAIL] Suite 10a empty-frame integration marked coverage: oct="
                          << int(tsdf.observedOctantMask()) << " cov=" << tsdf.computeAngularCoverageRatio() << "\n";
                return 36;
            }

            auto renderSphereObjPose = [&](const cv::Matx33d& R_co, const cv::Vec3d& t_co, double rad_m) -> RgbdFrame {
                RgbdFrame rf;
                rf.width = 160; rf.height = 120; rf.intrinsics = intr; rf.depth_scale = 0.001;
                rf.rgb = cv::Mat(120, 160, CV_8UC3, cv::Scalar(50, 160, 210));
                rf.depth_z16 = cv::Mat::zeros(120, 160, CV_16UC1);
                for (int y = 0; y < 120; ++y) {
                    for (int x = 0; x < 160; ++x) {
                        cv::Vec3d ray((x - intr.cx) / intr.fx, (y - intr.cy) / intr.fy, 1.0);
                        cv::Vec3d dir = ray / cv::norm(ray);
                        cv::Vec3d oc = -t_co;
                        double b = oc.dot(dir);
                        double c = oc.dot(oc) - rad_m * rad_m;
                        double disc = b * b - c;
                        if (disc > 0.0) {
                            double th = -b - std::sqrt(disc);
                            if (th > 0.10) {
                                rf.depth_z16.at<uint16_t>(y, x) = static_cast<uint16_t>(std::round(th * dir[2] * 1000.0));
                            }
                        }
                    }
                }
                return rf;
            };

            auto [R0, t0] = lookAtCamFromObj(oct_dirs[0] * 0.24);
            RgbdFrame sp0 = renderSphereObjPose(R0, t0, 0.055);
            tsdf.integrateFrame(sp0.rgb, sp0.depth_z16, full_mask, intr, R0, t0);
            tsdf.integrateFrame(sp0.rgb, sp0.depth_z16, full_mask, intr, R0, t0);
            const float single_cov = tsdf.computeAngularCoverageRatio();
            if (single_cov <= 0.0f || single_cov >= 0.45f) {
                std::cerr << "[FAIL] Suite 10a single-view sphere coverage out of range: " << single_cov << "\n";
                return 37;
            }

            for (const auto& d : oct_dirs) {
                auto [Rk, tk] = lookAtCamFromObj(d * 0.24);
                RgbdFrame spk = renderSphereObjPose(Rk, tk, 0.055);
                tsdf.integrateFrame(spk.rgb, spk.depth_z16, full_mask, intr, Rk, tk);
                tsdf.integrateFrame(spk.rgb, spk.depth_z16, full_mask, intr, Rk, tk);
            }
            const float full_cov = tsdf.computeAngularCoverageRatio();
            if (full_cov < 0.75f) {
                std::cerr << "[FAIL] Suite 10a 8-octant sphere coverage too low: " << full_cov << "\n";
                return 38;
            }
            std::cout << "[PASS] Suite 10a TSDF Surface-Voxel Coverage: empty=0, single=" << single_cov
                      << ", 8-octant=" << full_cov << "\n";
        }

        // 10b & 10c. Session A -> Session B intrinsics.json rewrite & Transactional Keyframe I/O Rollback
        {
            auto makeSteadyBox = [&](const CameraIntrinsics& intr) -> RgbdFrame {
                RgbdFrame f;
                f.width = static_cast<uint32_t>(intr.width);
                f.height = static_cast<uint32_t>(intr.height);
                f.intrinsics = intr;
                f.depth_scale = 0.001;
                f.rgb = cv::Mat(intr.height, intr.width, CV_8UC3, cv::Scalar(22, 24, 28));
                f.depth_z16 = cv::Mat::zeros(intr.height, intr.width, CV_16UC1);
                cv::Mat zbuf(intr.height, intr.width, CV_64F, cv::Scalar(10.0));
                for (int v = 135; v < intr.height; ++v) {
                    const double dy = (v - intr.cy) / intr.fy;
                    if (dy <= 1e-4) continue;
                    const double z = 0.045 / dy;
                    if (z < 0.14 || z > 0.65) continue;
                    for (int u = 0; u < intr.width; ++u) {
                        const double x = (u - intr.cx) * z / intr.fx;
                        if (std::abs(x) > 0.25) continue;
                        zbuf.at<double>(v, u) = z;
                        f.depth_z16.at<uint16_t>(v, u) = static_cast<uint16_t>(std::round(z * 1000.0));
                        const uint8_t tx = static_cast<uint8_t>((int((x + 0.3) * 180) ^ int(z * 210)) & 0x5F);
                        f.rgb.at<cv::Vec3b>(v, u) = cv::Vec3b(45 + tx, 95 + (tx / 2), 65 + (tx % 40));
                    }
                }
                const cv::Matx33d R = rotY(35.0);
                const cv::Vec3d t(0.0, 0.015, 0.28);
                for (int ax = 0; ax < 3; ++ax) {
                    for (double sgn : {-1.0, 1.0}) {
                        for (double a = -0.03; a <= 0.03; a += 0.0008) {
                            for (double b = -0.03; b <= 0.03; b += 0.0008) {
                                cv::Vec3d po(a, b, sgn * 0.03);
                                if (ax == 0) po = cv::Vec3d(sgn * 0.03, a, b);
                                else if (ax == 1) po = cv::Vec3d(a, sgn * 0.03, b);
                                cv::Vec3d pc = R * po + t;
                                int u = static_cast<int>(std::round(pc[0] * intr.fx / pc[2] + intr.cx));
                                int v = static_cast<int>(std::round(pc[1] * intr.fy / pc[2] + intr.cy));
                                if (u >= 0 && u < intr.width && v >= 0 && v < intr.height && pc[2] < zbuf.at<double>(v, u)) {
                                    zbuf.at<double>(v, u) = pc[2];
                                    f.depth_z16.at<uint16_t>(v, u) = static_cast<uint16_t>(std::round(pc[2] * 1000.0));
                                    f.rgb.at<cv::Vec3b>(v, u) = cv::Vec3b(60, 180, 220);
                                }
                            }
                        }
                    }
                }
                return f;
            };

            const std::string dir_a = "/tmp/z2c_test_sess_a";
            const std::string dir_b = "/tmp/z2c_test_sess_b";
            const std::string dir_io = "/tmp/z2c_test_io_fail";
            fs::remove_all(dir_a, ec);
            fs::remove_all(dir_b, ec);
            fs::remove_all(dir_io, ec);

            const CameraIntrinsics intr_a(320, 240, 310.0, 310.0, 160.0, 120.0, 0.001);
            const CameraIntrinsics intr_b(320, 240, 525.0, 525.0, 160.0, 120.0, 0.001);

            SmartKeyframeCollector col;
            col.startCapture(1, dir_a, intr_a);
            RgbdFrame fa = makeSteadyBox(intr_a);
            for (int k = 0; k < 8; ++k) col.processFrame(fa);

            // Switch to new session B WITHOUT calling reset(): intrinsics.json MUST still be written with intr_b!
            col.startCapture(1, dir_b, intr_b);
            RgbdFrame fb = makeSteadyBox(intr_b);
            for (int k = 0; k < 8; ++k) col.processFrame(fb);

            std::string intr_b_text;
            {
                std::ifstream ifs(fs::path(dir_b) / "intrinsics.json");
                intr_b_text.assign(std::istreambuf_iterator<char>(ifs), std::istreambuf_iterator<char>());
            }
            const bool sess_b_ok =
                fs::exists(fs::path(dir_a) / "intrinsics.json") &&
                fs::exists(fs::path(dir_b) / "intrinsics.json") &&
                intr_b_text.find("525.000000") != std::string::npos &&
                col.totalSnapped() >= 1;
            fs::remove_all(dir_a, ec);
            fs::remove_all(dir_b, ec);
            if (!sess_b_ok) {
                std::cerr << "[FAIL] Suite 10b Session A->B intrinsics.json missing or stale\n";
                return 39;
            }

            // 10c. Block depth_raw/000000.png with a directory so commit fails -> RGB & manifest MUST roll back!
            SmartKeyframeCollector col_io;
            col_io.startCapture(1, dir_io, intr_a);
            fs::create_directories(fs::path(dir_io) / "depth_raw" / "000000.png", ec);
            SmartFrameStatus st_io;
            for (int k = 0; k < 8; ++k) st_io = col_io.processFrame(fa);
            const bool rollback_ok =
                (col_io.totalSnapped() == 0) &&
                !st_io.just_snapped &&
                !fs::exists(fs::path(dir_io) / "rgb" / "000000.png") &&
                !fs::exists(fs::path(dir_io) / "init_masks" / "000000.png") &&
                !fs::exists(fs::path(dir_io) / "smart_manifest.json");
            fs::remove_all(dir_io, ec);
            if (!rollback_ok) {
                std::cerr << "[FAIL] Suite 10c atomic keyframe rollback failed: snapped=" << col_io.totalSnapped() << "\n";
                return 40;
            }
            std::cout << "[PASS] Suite 10b & 10c Session A->B Intrinsics + Transactional Keyframe Rollback\n";
        }

        // 11. Audit Reliability & Safety Guarantees: HOLD freshness, AsyncRingRecorder calibration,
        //     CADMaskMatcher bounded allocation, & TSDF observed-neighbor surface normals
        {
            // 11a. ModelFreeTracker HOLD honesty & SceneGraphManager include_hold_poses gate
            CameraIntrinsics intr_h(320, 240, 310.0, 310.0, 160.0, 120.0, 0.001);
            auto renderSphere = [&](const cv::Vec3d& center_cam, double radius_m) -> RgbdFrame {
                RgbdFrame f;
                f.width = 320; f.height = 240; f.intrinsics = intr_h; f.depth_scale = 0.001;
                f.rgb = cv::Mat(240, 320, CV_8UC3, cv::Scalar(35, 40, 45));
                f.depth_z16 = cv::Mat::zeros(240, 320, CV_16UC1);
                for (int y = 0; y < 240; ++y) {
                    for (int x = 0; x < 320; ++x) {
                        const cv::Vec3d ray((x - intr_h.cx) / intr_h.fx, (y - intr_h.cy) / intr_h.fy, 1.0);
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

            SceneGraphManager mgr_h;
            RgbdFrame sp0 = renderSphere(cv::Vec3d(0.0, 0.0, 0.45), 0.055);
            if (mgr_h.spawnModelFreeFromClick(sp0, cv::Point(160, 120), "hold_sphere") <= 0) {
                std::cerr << "[FAIL] Suite 11a spawnModelFreeFromClick failed\n";
                return 41;
            }
            RgbdFrame sp1 = renderSphere(cv::Vec3d(0.004, -0.002, 0.45), 0.055);
            auto tracked_poses = mgr_h.processFrame(sp1, false, cv::Rect(), false, false);
            if (tracked_poses.empty() || tracked_poses.front().is_hold) {
                std::cerr << "[FAIL] Suite 11a failed to acquire fresh non-HOLD pose\n";
                return 42;
            }

            RgbdFrame blank;
            blank.width = 320; blank.height = 240; blank.intrinsics = intr_h; blank.depth_scale = 0.001;
            blank.rgb = cv::Mat(240, 320, CV_8UC3, cv::Scalar(10, 10, 10));
            blank.depth_z16 = cv::Mat::zeros(240, 320, CV_16UC1);

            auto strict_hold = mgr_h.processFrame(blank, false, cv::Rect(), false, /*include_hold_poses=*/false);
            if (!strict_hold.empty()) {
                std::cerr << "[FAIL] Suite 11a strict processFrame leaked a coasted HOLD pose\n";
                return 43;
            }
            auto ui_hold = mgr_h.processFrame(blank, false, cv::Rect(), false, /*include_hold_poses=*/true);
            if (ui_hold.size() != 1 || !ui_hold.front().is_hold || ui_hold.front().hold_age_frames != 2 ||
                ui_hold.front().inliers_count != 0 || ui_hold.front().rmse_m != 0.0 ||
                ui_hold.front().confidence != 0.0f ||
                DetectionAcceptancePolicy::isAccepted(ui_hold.front(), 0.12, false, false)) {
                std::cerr << "[FAIL] Suite 11a HOLD telemetry or acceptance gate check failed\n";
                return 44;
            }

            // 11b. AsyncRingRecorder invalid intrinsics rejection & CADMaskMatcher malformed template header guard
            std::error_code ec11;
            const std::string bad_rec_dir = "/tmp/z2c_test_bad_rec";
            fs::remove_all(bad_rec_dir, ec11);
            AsyncRingRecorder rec;
            if (rec.start(bad_rec_dir, CameraIntrinsics{}) || rec.isRecording()) {
                fs::remove_all(bad_rec_dir, ec11);
                std::cerr << "[FAIL] Suite 11b AsyncRingRecorder accepted invalid intrinsics\n";
                return 45;
            }
            fs::remove_all(bad_rec_dir, ec11);

            const std::string bogus_ovr = "/tmp/z2c_test_bogus_ovr.bin";
            const std::string bogus_trunc = "/tmp/z2c_test_bogus_trunc.bin";
            auto writeBogusHeader = [](const std::string& p, uint32_t nv, uint32_t fd, uint32_t ms) {
                std::ofstream ofs(p, std::ios::binary);
                ofs.write("CADMV01\0", 8);
                ofs.write(reinterpret_cast<const char*>(&nv), 4);
                ofs.write(reinterpret_cast<const char*>(&fd), 4);
                ofs.write(reinterpret_cast<const char*>(&ms), 4);
                uint32_t pad[3] = {0, 0, 0};
                ofs.write(reinterpret_cast<const char*>(pad), sizeof(pad));
            };
            writeBogusHeader(bogus_ovr, 64, 999999, 65535);
            writeBogusHeader(bogus_trunc, 10, 384, 64);

            tmcad::CADMaskMatcher matcher;
            const bool loaded_ovr = matcher.loadTemplates(bogus_ovr);
            const bool loaded_trunc = matcher.loadTemplates(bogus_trunc);
            fs::remove(bogus_ovr, ec11);
            fs::remove(bogus_trunc, ec11);
            if (loaded_ovr || loaded_trunc) {
                std::cerr << "[FAIL] Suite 11b CADMaskMatcher accepted bogus/truncated template binary\n";
                return 46;
            }

            // 11c. ObjectTsdfVolume::extractSurfaceCloud normal stability next to unobserved tsdf=32767 borders
            ObjectTsdfVolume tsdf_n(64, 0.004);
            cv::Mat p_rgb(240, 320, CV_8UC3, cv::Scalar(180, 180, 180));
            cv::Mat p_dep = cv::Mat::zeros(240, 320, CV_16UC1);
            cv::Mat p_msk = cv::Mat::zeros(240, 320, CV_8UC1);
            for (int y = 100; y <= 140; ++y) {
                for (int x = 140; x <= 180; ++x) {
                    p_dep.at<uint16_t>(y, x) = 300; // front-parallel z = 0.30 m
                    p_msk.at<uint8_t>(y, x) = 255;
                }
            }
            const cv::Matx33d R_id = cv::Matx33d::eye();
            const cv::Vec3d t_pl(0.0, 0.0, 0.30);
            tsdf_n.integrateFrame(p_rgb, p_dep, p_msk, intr_h, R_id, t_pl);
            tsdf_n.integrateFrame(p_rgb, p_dep, p_msk, intr_h, R_id, t_pl);

            std::vector<cv::Vec3f> pl_pts, pl_nrms;
            if (!tsdf_n.extractSurfaceCloud(pl_pts, pl_nrms, nullptr, nullptr, 2) || pl_nrms.empty()) {
                std::cerr << "[FAIL] Suite 11c TSDF planar patch extraction returned empty\n";
                return 47;
            }
            for (const auto& n : pl_nrms) {
                const float nlen = cv::norm(n);
                if (!std::isfinite(nlen) || std::abs(nlen - 1.0f) > 1e-3f || n[2] > -0.92f) {
                    std::cerr << "[FAIL] Suite 11c TSDF boundary normal tilted/corrupted: ("
                              << n[0] << "," << n[1] << "," << n[2] << ")\n";
                    return 48;
                }
            }
            std::cout << "[PASS] Suite 11: HOLD Freshness, Recorder Intrinsics, Matcher Bounds & TSDF Normals (pts="
                      << pl_nrms.size() << ")\n";
        }

        // =========================================================================
        // 12. TemporalPoseTracker Post-Filter Re-Evaluation & Verified Fallback
        // =========================================================================
        {
            CameraIntrinsics intr_t;
            intr_t.width = 320; intr_t.height = 240;
            intr_t.fx = 320.0; intr_t.fy = 320.0;
            intr_t.cx = 160.0; intr_t.cy = 120.0;
            intr_t.ppx = 160.0; intr_t.ppy = 120.0;
            intr_t.depth_scale = 0.001;

            cv::Mat dep_t = cv::Mat::zeros(240, 320, CV_16UC1);
            for (int y = 95; y <= 145; ++y) {
                for (int x = 135; x <= 185; ++x) {
                    dep_t.at<uint16_t>(y, x) = 400;
                }
            }

            tmcad::ObjectPose init_p;
            init_p.valid = true;
            init_p.R = cv::Matx33d::eye();
            init_p.t = cv::Vec3d(0.0, 0.0, 0.40);
            init_p.bbox_2d = cv::Rect2f(125.0f, 85.0f, 70.0f, 70.0f);
            init_p.confidence = 0.85f;
            init_p.rmse_m = 0.004;
            init_p.inliers_count = 60;

            tmcad::TemporalPoseTracker tracker;
            tracker.configure(0.14, cv::Vec3d(-0.04, -0.04, -0.04), cv::Vec3d(0.04, 0.04, 0.04), false, {});
            tracker.setEnabled(true);

            tmcad::PoseRefinerCallbacks cb_pass;
            cb_pass.runLocalIcp = [](const cv::Mat&, const cv::Mat&, const std::vector<cv::Vec3f>&,
                                     tmcad::ObjectPose& cand, const CameraIntrinsics&, IcpObservability6DoF*) {
                cand.t = cv::Vec3d(0.0, 0.0, 0.415);
            };
            cb_pass.evaluatePose = [](const std::vector<cv::Vec3f>&, const cv::Mat&, double,
                                      tmcad::ObjectPose& p, const CameraIntrinsics&) -> bool {
                const double dz = std::abs(p.t[2] - 0.40);
                p.rmse_m = 0.002 + dz;
                p.confidence = static_cast<float>(0.90 - 5.0 * dz);
                p.inliers_count = 80;
                return true;
            };
            cb_pass.finalizeGeometry = [](tmcad::ObjectPose& p, const CameraIntrinsics&, int, int) {
                p.valid = true;
            };

            tracker.updateFromGlobal(init_p, cv::Mat(), cv::Vec4d(), false, intr_t, cb_pass);
            tmcad::ObjectPose out_filt;
            std::vector<cv::Vec3f> fg_pts;
            if (!tracker.trackFrame(cv::Mat(), dep_t, intr_t, cb_pass, out_filt, fg_pts) ||
                std::abs(out_filt.t[2] - 0.4138) > 1e-4) {
                std::cerr << "[FAIL] Suite 12a expected EMA-filtered pose z~0.4138, got z=" << out_filt.t[2] << "\n";
                return 49;
            }
            const double expected_rmse = 0.002 + std::abs(out_filt.t[2] - 0.40);
            const float expected_conf = static_cast<float>(0.90 - 5.0 * std::abs(out_filt.t[2] - 0.40));
            if (std::abs(out_filt.rmse_m - expected_rmse) > 1e-6 ||
                std::abs(out_filt.confidence - expected_conf) > 1e-4f) {
                std::cerr << "[FAIL] Suite 12a metrics stale after EMA filter: rmse=" << out_filt.rmse_m
                          << " expected=" << expected_rmse << "\n";
                return 50;
            }

            // Case 2: filtered pose fails re-evaluation -> must fall back to verified raw pose
            tracker.reset();
            tracker.configure(0.14, cv::Vec3d(-0.04, -0.04, -0.04), cv::Vec3d(0.04, 0.04, 0.04), false, {});
            tracker.setEnabled(true);

            tmcad::PoseRefinerCallbacks cb_reject = cb_pass;
            cb_reject.runLocalIcp = [](const cv::Mat&, const cv::Mat&, const std::vector<cv::Vec3f>&,
                                       tmcad::ObjectPose& cand, const CameraIntrinsics&, IcpObservability6DoF*) {
                cand.t = cv::Vec3d(0.0, 0.0, 0.420);
            };
            cb_reject.evaluatePose = [](const std::vector<cv::Vec3f>&, const cv::Mat&, double,
                                        tmcad::ObjectPose& p, const CameraIntrinsics&) -> bool {
                if (p.t[2] < 0.4195) {
                    return false;
                }
                p.rmse_m = 0.0035;
                p.confidence = 0.88f;
                p.inliers_count = 75;
                return true;
            };

            tracker.updateFromGlobal(init_p, cv::Mat(), cv::Vec4d(), false, intr_t, cb_reject);
            tmcad::ObjectPose out_fb;
            if (!tracker.trackFrame(cv::Mat(), dep_t, intr_t, cb_reject, out_fb, fg_pts) ||
                std::abs(out_fb.t[2] - 0.420) > 1e-6 ||
                std::abs(out_fb.rmse_m - 0.0035) > 1e-6 ||
                std::abs(out_fb.confidence - 0.88f) > 1e-4f) {
                std::cerr << "[FAIL] Suite 12b fallback to verified raw pose failed: z=" << out_fb.t[2]
                          << " rmse=" << out_fb.rmse_m << "\n";
                return 51;
            }
            std::cout << "[PASS] Suite 12: TemporalPoseTracker Post-Filter Re-Evaluation & Verified Fallback\n";
        }

        // =========================================================================
        // 13. CAD2Pose RANSAC Refit Stats, Correspondence Quality & Per-Axis Observability
        // =========================================================================
        {
            constexpr size_t kD = 16;
            auto makeDesc16 = [&](const cv::Vec3f& p, const cv::Vec3f& n, std::vector<float>& dst) {
                const float x = p[0] * 18.0f, y = p[1] * 18.0f, z = p[2] * 18.0f;
                const float raw[kD] = {
                    std::sin(x + 0.3f), std::cos(y - 0.5f), std::sin(z + 0.7f),
                    std::sin(1.7f * x - 1.1f * y), std::cos(1.3f * y + 1.5f * z), std::sin(1.9f * z - 0.9f * x),
                    std::cos(2.3f * x + 0.4f), std::sin(2.1f * y + 0.8f), std::cos(2.5f * z - 0.2f),
                    n[0], n[1], n[2], std::sin(x + y + z), std::cos(x - y + 1.4f * z),
                    10.0f * (p[0] * n[1] - p[1] * n[0]), std::cos(1.5f * (0.5f * x + 0.8f * y - z))
                };
                float nrm = 0.0f;
                for (float v : raw) nrm += v * v;
                nrm = std::max(1e-6f, std::sqrt(nrm));
                for (float v : raw) dst.push_back(v / nrm);
            };
            auto appendBox = [](std::vector<cv::Vec3f>& pts, std::vector<cv::Vec3f>& nrms,
                                const cv::Vec3f& c, const cv::Vec3f& h, int n) {
                for (int a = 0; a < n; ++a) {
                    for (int b = 0; b < n; ++b) {
                        const float u = -h[0] + 2.0f * h[0] * a / std::max(1, n - 1);
                        const float v = -h[1] + 2.0f * h[1] * b / std::max(1, n - 1);
                        pts.push_back(c + cv::Vec3f(u, v,  h[2])); nrms.emplace_back(0, 0,  1);
                        pts.push_back(c + cv::Vec3f(u, v, -h[2])); nrms.emplace_back(0, 0, -1);
                        const float uy = -h[1] + 2.0f * h[1] * a / std::max(1, n - 1);
                        const float vz = -h[2] + 2.0f * h[2] * b / std::max(1, n - 1);
                        pts.push_back(c + cv::Vec3f( h[0], uy, vz)); nrms.emplace_back( 1, 0, 0);
                        pts.push_back(c + cv::Vec3f(-h[0], uy, vz)); nrms.emplace_back(-1, 0, 0);
                        pts.push_back(c + cv::Vec3f(u,  h[1], vz)); nrms.emplace_back(0,  1, 0);
                        pts.push_back(c + cv::Vec3f(u, -h[1], vz)); nrms.emplace_back(0, -1, 0);
                    }
                }
            };

            std::vector<cv::Vec3f> br_pts, br_nrms, br_cent;
            std::vector<float> br_desc;
            appendBox(br_pts, br_nrms, cv::Vec3f(0.0f, 0.0f, -0.028f), cv::Vec3f(0.048f, 0.032f, 0.012f), 11);
            appendBox(br_pts, br_nrms, cv::Vec3f(-0.034f, 0.010f, 0.018f), cv::Vec3f(0.014f, 0.022f, 0.036f), 9);
            const size_t cstep = std::max<size_t>(1, br_pts.size() / 110);
            for (size_t i = 0; i < br_pts.size(); i += cstep) {
                br_cent.push_back(br_pts[i]);
                makeDesc16(br_pts[i], br_nrms[i], br_desc);
            }

            tmcad::UniversalPoseEstimator est_br;
            if (!est_br.configureSyntheticCad("asym_lbracket", br_pts, br_nrms, br_cent, br_desc, kD, 0, false)) {
                std::cerr << "[FAIL] Suite 13 configureSyntheticCad(asym_lbracket) failed\n";
                return 52;
            }

            CameraIntrinsics intr13;
            intr13.width = 320; intr13.height = 240;
            intr13.fx = 320.0; intr13.fy = 320.0;
            intr13.cx = 160.0; intr13.cy = 120.0;
            intr13.ppx = 160.0; intr13.ppy = 120.0;
            intr13.depth_scale = 0.001;

            const cv::Matx33d R_gt(0.8660254, -0.3535534,  0.3535534,
                                   0.4330127,  0.8838835, -0.1767767,
                                  -0.2500000,  0.3061862,  0.9185587);
            const cv::Vec3d t_gt(0.02, -0.01, 0.44);

            auto renderObs = [&](const std::vector<cv::Vec3f>& pts,
                                 const std::vector<cv::Vec3f>& nrms,
                                 const cv::Matx33d& R_g, const cv::Vec3d& t_g,
                                 std::vector<cv::Vec3f>& obs_p,
                                 std::vector<float>& obs_d,
                                 cv::Mat& dep) {
                obs_p.clear(); obs_d.clear();
                dep = cv::Mat::zeros(240, 320, CV_16UC1);
                for (size_t i = 0; i < pts.size(); ++i) {
                    const cv::Vec3d pc = R_g * cv::Vec3d(pts[i]) + t_g;
                    const cv::Vec3d nc = R_g * cv::Vec3d(nrms[i]);
                    if (pc[2] < 0.12 || nc.dot(pc) >= -0.05 * cv::norm(pc)) continue;
                    const int u = static_cast<int>(std::round(intr13.fx * pc[0] / pc[2] + intr13.cx));
                    const int v = static_cast<int>(std::round(intr13.fy * pc[1] / pc[2] + intr13.cy));
                    if (u < 1 || u >= 319 || v < 1 || v >= 239) continue;
                    const uint16_t dm = static_cast<uint16_t>(std::lround(pc[2] * 1000.0));
                    uint16_t& pix = dep.at<uint16_t>(v, u);
                    if (pix == 0 || dm < pix) pix = dm;
                    obs_p.emplace_back(static_cast<float>(pc[0]), static_cast<float>(pc[1]), static_cast<float>(pc[2]));
                    makeDesc16(pts[i], nrms[i], obs_d);
                }
            };

            std::vector<cv::Vec3f> obs_br;
            std::vector<float> desc_br;
            cv::Mat dep_br;
            renderObs(br_pts, br_nrms, R_gt, t_gt, obs_br, desc_br, dep_br);

            // 13a. RANSAC + Kabsch refit stats & accuracy (run_icp=false)
            tmcad::ObjectPose p_ransac = est_br.estimateFromDescriptors(obs_br, desc_br, dep_br, intr13, false);
            const double dR_tr = (R_gt.t() * p_ransac.R)(0, 0) + (R_gt.t() * p_ransac.R)(1, 1) + (R_gt.t() * p_ransac.R)(2, 2);
            const double rot_err_13a = std::acos(std::clamp(0.5 * (dR_tr - 1.0), -1.0, 1.0)) * 180.0 / 3.14159265358979323846;
            const double trans_err_13a = cv::norm(p_ransac.t - t_gt) * 1000.0;
            if (!p_ransac.valid || trans_err_13a > 3.0 || rot_err_13a > 3.0 || p_ransac.rmse_m <= 0.0) {
                std::cerr << "[FAIL] Suite 13a RANSAC refit failed: valid=" << p_ransac.valid
                          << " trans_mm=" << trans_err_13a << " rot_deg=" << rot_err_13a << "\n";
                return 53;
            }

            // 13b. Structured collapse lowers corr_uniqueness_ratio & corr_mean_margin
            std::vector<float> desc_col = desc_br;
            for (size_t i = 0; i < obs_br.size(); ++i) {
                if ((i % 10) < 7) std::copy_n(br_desc.data(), kD, &desc_col[i * kD]);
            }
            tmcad::ObjectPose p_col = est_br.estimateFromDescriptors(obs_br, desc_col, dep_br, intr13, false);
            if (p_col.corr_uniqueness_ratio >= 0.55f * p_ransac.corr_uniqueness_ratio ||
                p_col.corr_mean_margin >= p_ransac.corr_mean_margin) {
                std::cerr << "[FAIL] Suite 13b correspondence collapse telemetry failed: clean_u="
                          << p_ransac.corr_uniqueness_ratio << " col_u=" << p_col.corr_uniqueness_ratio << "\n";
                return 54;
            }

            // 13c. Observability telemetry contrasts well-conditioned bracket vs SO(2) cylinder
            tmcad::ObjectPose p_br_icp = est_br.estimateFromDescriptors(obs_br, desc_br, dep_br, intr13, true);
            if (!p_br_icp.valid || !p_br_icp.observability_valid || p_br_icp.rot_cond_ratio >= 8.0) {
                std::cerr << "[FAIL] Suite 13c bracket observability unexpected: obs_valid=" << p_br_icp.observability_valid
                          << " cond_rot=" << p_br_icp.rot_cond_ratio << "\n";
                return 55;
            }

            std::vector<cv::Vec3f> cyl_pts, cyl_nrms, cyl_cent;
            std::vector<float> cyl_desc;
            for (int iz = 0; iz < 18; ++iz) {
                const float z = -0.0475f + 0.095f * iz / 17.0f;
                for (int ia = 0; ia < 36; ++ia) {
                    const float th = static_cast<float>(2.0 * 3.14159265358979323846 * ia / 36.0);
                    cyl_pts.emplace_back(0.035f * std::cos(th), 0.035f * std::sin(th), z);
                    cyl_nrms.emplace_back(std::cos(th), std::sin(th), 0.0f);
                }
            }
            for (int ir = 1; ir <= 6; ++ir) {
                const float r = 0.035f * ir / 6.0f;
                for (int ia = 0; ia < ir * 6; ++ia) {
                    const float th = static_cast<float>(2.0 * 3.14159265358979323846 * ia / (ir * 6));
                    cyl_pts.emplace_back(r * std::cos(th), r * std::sin(th),  0.0475f); cyl_nrms.emplace_back(0, 0,  1);
                    cyl_pts.emplace_back(r * std::cos(th), r * std::sin(th), -0.0475f); cyl_nrms.emplace_back(0, 0, -1);
                }
            }
            const size_t cyl_step = std::max<size_t>(1, cyl_pts.size() / 110);
            for (size_t i = 0; i < cyl_pts.size(); i += cyl_step) {
                cyl_cent.push_back(cyl_pts[i]);
                makeDesc16(cyl_pts[i], cyl_nrms[i], cyl_desc);
            }
            tmcad::UniversalPoseEstimator est_cyl;
            est_cyl.configureSyntheticCad("so2_cylinder", cyl_pts, cyl_nrms, cyl_cent, cyl_desc, kD, 2, false);
            std::vector<cv::Vec3f> obs_cyl;
            std::vector<float> desc_cyl;
            cv::Mat dep_cyl;
            renderObs(cyl_pts, cyl_nrms, R_gt, cv::Vec3d(0.0, 0.0, 0.45), obs_cyl, desc_cyl, dep_cyl);
            tmcad::ObjectPose p_cyl_icp = est_cyl.estimateFromDescriptors(obs_cyl, desc_cyl, dep_cyl, intr13, true);
            if (!p_cyl_icp.valid || !p_cyl_icp.observability_valid ||
                (p_cyl_icp.weak_rot_axis_count < 1 && p_cyl_icp.rot_cond_ratio <= 8.0)) {
                std::cerr << "[FAIL] Suite 13c cylinder weak rotational observability missed: weak_r="
                          << p_cyl_icp.weak_rot_axis_count << " cond_rot=" << p_cyl_icp.rot_cond_ratio << "\n";
                return 56;
            }
            std::cout << "[PASS] Suite 13: CAD2Pose RANSAC Refit, Correspondence Quality & Per-Axis Observability\n";
        }

        // =========================================================================
        // 14. SceneGraphManager Non-Blocking UI Queries & Generation-Guarded Reset
        // =========================================================================
        {
            CameraIntrinsics intr14(320, 240, 310.0, 310.0, 160.0, 120.0, 0.001);
            RgbdFrame f14 = renderSyntheticTabletopCube(intr14, cv::Matx33d::eye(), cv::Vec3d(0.0, 0.02, 0.35));
            SceneGraphManager mgr14;
            const int fid = mgr14.spawnModelFreeFromClick(f14, cv::Point(160, 120), "cube_conc");
            if (fid < 0 || !mgr14.hasActiveModelFreeObject()) {
                std::cerr << "[FAIL] Suite 14 failed to spawn ModelFreeTracker for concurrency test\n";
                return 57;
            }

            std::atomic<bool> stop_worker{false};
            std::atomic<int> worker_iters{0};
            std::thread worker([&]() {
                while (!stop_worker.load(std::memory_order_relaxed)) {
                    (void)mgr14.processFrame(f14, false, cv::Rect(), false, true);
                    worker_iters.fetch_add(1, std::memory_order_relaxed);
                }
            });

            // Wait until worker starts processing frames
            while (worker_iters.load(std::memory_order_relaxed) < 2) {
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }

            uint64_t rev = 0;
            bool cov = false;
            double max_ui_ms = 0.0;
            for (int k = 0; k < 25; ++k) {
                const auto t0 = std::chrono::steady_clock::now();
                (void)mgr14.hasCadModel();
                (void)mgr14.hasActiveModelFreeObject();
                mgr14.resetTrackingState();
                (void)mgr14.captureRenderSnapshot(true, false, false, rev, cov);
                const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                if (ms > max_ui_ms) max_ui_ms = ms;
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }

            const auto tc0 = std::chrono::steady_clock::now();
            mgr14.clearModelFreeObjects();
            const double clear_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tc0).count();
            const bool active_immediately_after_clear = mgr14.hasActiveModelFreeObject();

            stop_worker.store(true, std::memory_order_relaxed);
            worker.join();

            if (active_immediately_after_clear || mgr14.hasActiveModelFreeObject() || max_ui_ms > 15.0 || clear_ms > 15.0) {
                std::cerr << "[FAIL] Suite 14 concurrency/non-blocking check failed: active_after="
                          << active_immediately_after_clear << " max_ui_ms=" << max_ui_ms
                          << " clear_ms=" << clear_ms << "\n";
                return 58;
            }
            std::cout << "[PASS] Suite 14: SceneGraphManager Non-Blocking UI Queries & Reset (max_ui="
                      << max_ui_ms << " ms, iters=" << worker_iters.load() << ")\n";
        }

        // =========================================================================
        // 15. Input Validation, Exact TSDF RAM Accounting, and ModelFreeTracker
        //     100% Occlusion Relocalization + Latency Gate
        // =========================================================================
        {
            const CameraIntrinsics intr15(320, 240, 310.0, 310.0, 160.0, 120.0, 0.001);

            // 15a. RgbdFrame::valid(), ModelFreeTracker::initFromMask, ObjectTsdfVolume input guards
            {
                RgbdFrame good = renderSyntheticTabletopCube(intr15, cv::Matx33d::eye(), cv::Vec3d(0.0, 0.015, 0.30));
                if (!good.valid()) {
                    std::cerr << "[FAIL] Suite 15a valid RgbdFrame rejected\n";
                    return 59;
                }

                RgbdFrame bad_dim = good;
                bad_dim.width = 640; // mismatches depth_z16.cols (320)
                if (bad_dim.valid()) {
                    std::cerr << "[FAIL] Suite 15a mismatched width accepted by RgbdFrame::valid()\n";
                    return 60;
                }

                RgbdFrame bad_rgb_sz = good;
                bad_rgb_sz.rgb = cv::Mat(120, 160, CV_8UC3, cv::Scalar(0, 0, 0));
                if (bad_rgb_sz.valid()) {
                    std::cerr << "[FAIL] Suite 15a mismatched rgb size accepted by RgbdFrame::valid()\n";
                    return 61;
                }

                RgbdFrame bad_rgb_type = good;
                bad_rgb_type.rgb = cv::Mat(240, 320, CV_8UC1, cv::Scalar(128));
                if (bad_rgb_type.valid()) {
                    std::cerr << "[FAIL] Suite 15a non-BGR8 rgb accepted by RgbdFrame::valid()\n";
                    return 62;
                }

                RgbdFrame bad_intr = good;
                bad_intr.intrinsics.width = 640;
                if (bad_intr.valid()) {
                    std::cerr << "[FAIL] Suite 15a mismatched intrinsics width accepted by RgbdFrame::valid()\n";
                    return 63;
                }

                RgbdFrame default_intr = good;
                default_intr.intrinsics = CameraIntrinsics();
                RgbdFrame nan_intr = good;
                nan_intr.intrinsics.fx = std::numeric_limits<double>::quiet_NaN();
                RgbdFrame neg_intr = good;
                neg_intr.intrinsics.fx = -100.0;
                if (default_intr.valid() || nan_intr.valid() || neg_intr.valid()) {
                    std::cerr << "[FAIL] Suite 15a invalid/default/NaN intrinsics accepted by RgbdFrame::valid()\n";
                    return 63;
                }

                ModelFreeTracker trk_intr(98);
                if (trk_intr.initFromClick(default_intr, cv::Point(160, 120), "bad_intr") ||
                    trk_intr.processFrame(default_intr).valid) {
                    std::cerr << "[FAIL] Suite 15a ModelFreeTracker accepted frame with invalid intrinsics\n";
                    return 63;
                }

                ModelFreeTracker trk_bad(99);
                cv::Mat mask_oversized(300, 400, CV_8UC1, cv::Scalar(255));
                cv::Mat mask_undersized(120, 160, CV_8UC1, cv::Scalar(255));
                cv::Mat mask_rgb_type(240, 320, CV_8UC3, cv::Scalar(255, 255, 255));
                cv::Mat mask_f32_type(240, 320, CV_32FC1, cv::Scalar(1.0f));
                if (trk_bad.initFromMask(good, mask_oversized, "bad_ovr") ||
                    trk_bad.initFromMask(good, mask_undersized, "bad_und") ||
                    trk_bad.initFromMask(good, mask_rgb_type, "bad_c3") ||
                    trk_bad.initFromMask(good, mask_f32_type, "bad_f32")) {
                    std::cerr << "[FAIL] Suite 15a ModelFreeTracker::initFromMask accepted invalid mask\n";
                    return 64;
                }

                ObjectTsdfVolume tsdf_guard(64, 0.004);
                if (tsdf_guard.integrateFrame(good.rgb, good.depth_z16, mask_oversized, intr15, cv::Matx33d::eye(), cv::Vec3d(0, 0, 0.30)) != 0 ||
                    tsdf_guard.integrateFrame(good.rgb, good.depth_z16, mask_f32_type, intr15, cv::Matx33d::eye(), cv::Vec3d(0, 0, 0.30)) != 0 ||
                    tsdf_guard.carveVisualHull(mask_oversized, intr15, cv::Matx33d::eye(), cv::Vec3d(0, 0, 0.30)) != 0 ||
                    tsdf_guard.carveVisualHull(mask_rgb_type, intr15, cv::Matx33d::eye(), cv::Vec3d(0, 0, 0.30)) != 0) {
                    std::cerr << "[FAIL] Suite 15a ObjectTsdfVolume accepted invalid mask size/dtype\n";
                    return 65;
                }
            }

            // 15b. ObjectTsdfVolume::memoryBytes() includes both _voxels (8B) and _carve_counts (1B)
            {
                ObjectTsdfVolume tsdf_mem(128, 0.002);
                const size_t expected_bytes = 128ULL * 128ULL * 128ULL * (sizeof(ObjectTsdfVolume::Voxel) + sizeof(uint8_t));
                if (tsdf_mem.memoryBytes() != expected_bytes) {
                    std::cerr << "[FAIL] Suite 15b ObjectTsdfVolume::memoryBytes()=" << tsdf_mem.memoryBytes()
                              << " expected=" << expected_bytes << "\n";
                    return 66;
                }
            }

            // 15b2. Concurrent MuJoCoSimSource temp-file isolation & destructor cleanup
            {
                namespace fs = std::filesystem;
                std::error_code ec;
                const fs::path tmp_dir = fs::temp_directory_path();
#ifdef _WIN32
                const std::string pid_prefix = "z2c_mujoco_" + std::to_string(static_cast<long long>(_getpid())) + "_";
#else
                const std::string pid_prefix = "z2c_mujoco_" + std::to_string(static_cast<long long>(getpid())) + "_";
#endif
                auto countTempFiles = [&]() -> int {
                    int n = 0;
                    for (const auto& entry : fs::directory_iterator(tmp_dir, ec)) {
                        const std::string fn = entry.path().filename().string();
                        if (fn.rfind(pid_prefix, 0) == 0) ++n;
                    }
                    return n;
                };
                const int before_cnt = countTempFiles();
                const fs::path mesh_a = tmp_dir / (pid_prefix + "ut_a.ply");
                const fs::path mesh_b = tmp_dir / (pid_prefix + "ut_b.ply");
                makeBoxMesh(0.06, 0.06, 0.06).saveBinaryPly(mesh_a.string());
                makeBoxMesh(0.08, 0.05, 0.04).saveBinaryPly(mesh_b.string());
                {
                    MuJoCoSimSource sim_a(320, 240);
                    MuJoCoSimSource sim_b(320, 240);
                    if (!sim_a.loadTargetMesh(mesh_a.string()) || !sim_b.loadTargetMesh(mesh_b.string())) {
                        std::cerr << "[FAIL] Suite 15b2 MuJoCoSimSource::loadTargetMesh failed\n";
                        fs::remove(mesh_a, ec);
                        fs::remove(mesh_b, ec);
                        return 66;
                    }
                    const int during_cnt = countTempFiles();
                    if (during_cnt < before_cnt + 4) { // 2 input PLYs + 2 distinct temp STLs
                        std::cerr << "[FAIL] Suite 15b2 concurrent MuJoCoSimSource temp STLs collided (cnt="
                                  << during_cnt << " vs before=" << before_cnt << ")\n";
                        fs::remove(mesh_a, ec);
                        fs::remove(mesh_b, ec);
                        return 66;
                    }
                }
                fs::remove(mesh_a, ec);
                fs::remove(mesh_b, ec);
                const int after_cnt = countTempFiles();
                if (after_cnt != before_cnt) {
                    std::cerr << "[FAIL] Suite 15b2 MuJoCoSimSource leaked temp files after destruction (before="
                              << before_cnt << ", after=" << after_cnt << ")\n";
                    return 66;
                }
            }

            // 15c. Direct ModelFreeTracker 100% Occlusion -> Displaced Re-Appearance Relocalization + Latency Gate
            {
                auto renderRichBlock = [&](const cv::Matx33d& R_obj, const cv::Vec3d& t_obj, cv::Mat* out_mask = nullptr) -> RgbdFrame {
                    RgbdFrame f;
                    f.width = 320; f.height = 240; f.intrinsics = intr15; f.depth_scale = 0.001;
                    f.rgb = cv::Mat(240, 320, CV_8UC3, cv::Scalar(18, 22, 26));
                    f.depth_z16 = cv::Mat::zeros(240, 320, CV_16UC1);
                    if (out_mask) *out_mask = cv::Mat::zeros(240, 320, CV_8UC1);
                    cv::Mat zbuf(240, 320, CV_64F, cv::Scalar(10.0));

                    const cv::Vec3d half(0.044, 0.036, 0.030);
                    auto splatFace = [&](int fixed_axis, double sign) {
                        const int fid = fixed_axis * 2 + (sign > 0.0 ? 1 : 0);
                        for (double a = -1.0; a <= 1.0; a += 0.009) {
                            for (double b = -1.0; b <= 1.0; b += 0.009) {
                                cv::Vec3d po(a * half[0], b * half[1], sign * half[2]);
                                if (fixed_axis == 0) po = cv::Vec3d(sign * half[0], a * half[1], b * half[2]);
                                else if (fixed_axis == 1) po = cv::Vec3d(a * half[0], sign * half[1], b * half[2]);
                                const cv::Vec3d pc = R_obj * po + t_obj;
                                if (pc[2] <= 0.12) continue;
                                const int u = static_cast<int>(std::round(pc[0] * intr15.fx / pc[2] + intr15.cx));
                                const int v = static_cast<int>(std::round(pc[1] * intr15.fy / pc[2] + intr15.cy));
                                if (u >= 0 && u < 320 && v >= 0 && v < 240 && pc[2] < zbuf.at<double>(v, u)) {
                                    zbuf.at<double>(v, u) = pc[2];
                                    f.depth_z16.at<uint16_t>(v, u) = static_cast<uint16_t>(std::round(pc[2] * 1000.0));
                                    if (out_mask) out_mask->at<uint8_t>(v, u) = 255;
                                    // Crisp non-repeating multi-scale corner tiles for strong ORB 256-bit landmarks
                                    const int gx = static_cast<int>(std::floor((a + 1.0) * 6.0));
                                    const int gy = static_cast<int>(std::floor((b + 1.0) * 6.0));
                                    const int hash = ((gx * 73 + gy * 151 + fid * 29) ^ (gx * gy * 17)) & 255;
                                    const bool bright = ((gx + gy + (hash & 1)) & 1) == 0;
                                    const uint8_t r_c = bright ? static_cast<uint8_t>(185 + (hash % 65)) : static_cast<uint8_t>(25 + (hash % 45));
                                    const uint8_t g_c = bright ? static_cast<uint8_t>(160 + ((hash * 3) % 85)) : static_cast<uint8_t>(30 + ((hash * 5) % 50));
                                    const uint8_t b_c = bright ? static_cast<uint8_t>(175 + ((hash * 7) % 75)) : static_cast<uint8_t>(35 + ((hash * 11) % 55));
                                    f.rgb.at<cv::Vec3b>(v, u) = cv::Vec3b(b_c, g_c, r_c);
                                }
                            }
                        }
                    };
                    for (int ax = 0; ax < 3; ++ax) { splatFace(ax, -1.0); splatFace(ax, 1.0); }
                    return f;
                };

                auto rotX = [](double deg) -> cv::Matx33d {
                    const double rad = deg * 3.14159265358979323846 / 180.0;
                    const double c = std::cos(rad), s = std::sin(rad);
                    return cv::Matx33d(1, 0, 0, 0, c, -s, 0, s, c);
                };
                const cv::Matx33d R_tilt = rotX(22.0);
                const cv::Matx33d R_gt0 = R_tilt * rotY(28.0);
                const cv::Vec3d t_gt0(0.0, 0.0, 0.28);
                cv::Mat init_mask;
                RgbdFrame f0 = renderRichBlock(R_gt0, t_gt0, &init_mask);

                ModelFreeTracker trk(15);
                if (!trk.initFromMask(f0, init_mask, "occ_block") || trk.landmarkCount() < 12) {
                    std::cerr << "[FAIL] Suite 15c initFromMask failed or too few landmarks: lm="
                              << trk.landmarkCount() << "\n";
                    return 67;
                }

                std::vector<double> latencies_ms;
                ObjectPose p0 = trk.processFrame(f0);
                latencies_ms.push_back(trk.lastLatencyMs());
                if (!p0.valid || p0.is_hold) {
                    std::cerr << "[FAIL] Suite 15c initial frame tracking failed\n";
                    return 68;
                }
                const cv::Matx33d R_mft_from_gt = p0.R.t() * R_gt0;
                const cv::Vec3d t_mft_from_gt = p0.R.t() * (t_gt0 - p0.t);

                // Track 8 active frames with smooth 6DoF motion
                for (int k = 1; k <= 8; ++k) {
                    const cv::Matx33d Rk = R_tilt * rotY(28.0 + 1.8 * k);
                    const cv::Vec3d tk(0.002 * k, -0.001 * k, 0.28 - 0.001 * k);
                    ObjectPose pk = trk.processFrame(renderRichBlock(Rk, tk));
                    latencies_ms.push_back(trk.lastLatencyMs());
                    if (!pk.valid || pk.is_hold) {
                        std::cerr << "[FAIL] Suite 15c active tracking dropped at frame " << k << "\n";
                        return 69;
                    }
                }
                const size_t tris_before_occ = trk.extractLiveMesh(false).triangleCount();

                // Inject 5 consecutive frames of 100% foreground slab occlusion (z = 0.16m blocking full image)
                RgbdFrame f_occ;
                f_occ.width = 320; f_occ.height = 240; f_occ.intrinsics = intr15; f_occ.depth_scale = 0.001;
                f_occ.rgb = cv::Mat(240, 320, CV_8UC3, cv::Scalar(55, 115, 165));
                f_occ.depth_z16 = cv::Mat(240, 320, CV_16UC1, cv::Scalar(160));
                for (int k = 1; k <= 5; ++k) {
                    ObjectPose po = trk.processFrame(f_occ);
                    latencies_ms.push_back(trk.lastLatencyMs());
                    if (k <= 3) {
                        if (!po.valid || !po.is_hold || po.method != "P2P_HOLD") {
                            std::cerr << "[FAIL] Suite 15c expected P2P_HOLD on occluded frame " << k
                                      << " got valid=" << po.valid << " hold=" << po.is_hold
                                      << " method=" << po.method << "\n";
                            return 70;
                        }
                    } else {
                        if (po.valid || trk.state() != ModelFreeState::OCCLUDED_MEMORY) {
                            std::cerr << "[FAIL] Suite 15c expected OCCLUDED_MEMORY on occluded frame " << k << "\n";
                            return 71;
                        }
                    }
                }
                const size_t tris_after_occ = trk.extractLiveMesh(false).triangleCount();
                if (tris_before_occ == 0 || tris_after_occ != tris_before_occ) {
                    std::cerr << "[FAIL] Suite 15c TSDF mesh corrupted during 100% occlusion: before="
                              << tris_before_occ << " after=" << tris_after_occ << "\n";
                    return 72;
                }

                // Re-appear with a 6DoF jump (+24mm X, -14mm Y, +10 deg yaw vs init) -> must relocalize in 1 frame!
                const cv::Matx33d R_re = R_tilt * rotY(38.0);
                const cv::Vec3d t_re(0.024, -0.014, 0.29);
                ObjectPose p_reloc = trk.processFrame(renderRichBlock(R_re, t_re));
                latencies_ms.push_back(trk.lastLatencyMs());
                const cv::Matx33d R_pred = p_reloc.R * R_mft_from_gt;
                const cv::Vec3d t_pred = p_reloc.R * t_mft_from_gt + p_reloc.t;
                const double reloc_t_err_mm = cv::norm(t_pred - t_re) * 1000.0;
                const double reloc_r_err_deg = cv::norm(so3Log(R_pred * R_re.t())) * 180.0 / 3.14159265358979323846;

                if (!p_reloc.valid || p_reloc.is_hold || p_reloc.method != "P2P_RELOCALIZED" ||
                    reloc_t_err_mm > 6.0 || reloc_r_err_deg > 4.0) {
                    std::cerr << "[FAIL] Suite 15c 100%-occlusion relocalization failed: valid=" << p_reloc.valid
                              << " method=" << p_reloc.method << " t_err=" << reloc_t_err_mm
                              << "mm r_err=" << reloc_r_err_deg << "deg\n";
                    return 73;
                }

                // Verify tracking resumes smoothly after relocalization
                for (int k = 1; k <= 2; ++k) {
                    ObjectPose pf = trk.processFrame(renderRichBlock(R_tilt * rotY(38.0 + 2.0 * k), t_re + cv::Vec3d(0.002 * k, 0.0, 0.0)));
                    latencies_ms.push_back(trk.lastLatencyMs());
                    if (!pf.valid || pf.is_hold || pf.method != "P2P_TRACKING") {
                        std::cerr << "[FAIL] Suite 15c post-reloc tracking failed at step " << k << "\n";
                        return 74;
                    }
                }

                std::sort(latencies_ms.begin(), latencies_ms.end());
                const double p50_ms = latencies_ms[latencies_ms.size() / 2];
                const double p95_ms = latencies_ms[(latencies_ms.size() * 95) / 100];
                double max_p50_ms = 12.0;
                if (const char* env_lat = std::getenv("Z2C_MAX_TRACK_P50_MS")) {
                    const double v = std::atof(env_lat);
                    if (v > 0.5) max_p50_ms = v;
                }
                if (p50_ms > max_p50_ms) {
                    std::cerr << "[FAIL] Suite 15c tracking latency p50=" << p50_ms
                              << " ms exceeded gate " << max_p50_ms << " ms\n";
                    return 75;
                }
                std::cout << "[PASS] Suite 15: Input Validation, TSDF RAM (18.0 MiB), 100% Occlusion Reloc ("
                          << reloc_t_err_mm << " mm, " << reloc_r_err_deg << " deg, lm=" << trk.landmarkCount()
                          << ", p50=" << p50_ms << " ms, p95=" << p95_ms << " ms)\n";
            }

            // 16. Gói A + B regression suite: so3Log(180°), HAL intrinsics scaling + IMU replay,
            //     collinear Kabsch rejection, TSDF surface RGB preservation, SceneGraphManager cache isolation
            {
                constexpr double kPi16 = 3.14159265358979323846;

                // 16a. so3Log exact 180° and near-180° rotations
                const std::vector<cv::Vec3d> axes = {
                    cv::Vec3d(1.0, 0.0, 0.0),
                    cv::Vec3d(0.0, 1.0, 0.0),
                    cv::Vec3d(0.0, 0.0, 1.0),
                    cv::Vec3d(1.0, -2.0, 3.0) * (1.0 / std::sqrt(14.0)),
                };
                const std::vector<double> angles = {kPi16, kPi16 - 1e-4, 179.995 * kPi16 / 180.0, 1.2345};
                for (const auto& u : axes) {
                    for (double th : angles) {
                        const cv::Matx33d R_gt = so3Exp(u * th);
                        const cv::Vec3d w = so3Log(R_gt);
                        const double th_est = cv::norm(w);
                        const cv::Matx33d R_rec = so3Exp(w);
                        const double frob = cv::norm(R_rec - R_gt);
                        if (std::abs(th_est - th) > 1e-6 || frob > 1e-6) {
                            std::cerr << "[FAIL] Suite 16a so3Log failed at theta=" << th
                                      << " est=" << th_est << " frob=" << frob << "\n";
                            return 76;
                        }
                    }
                }

                // 16b. FolderDatasetSource intrinsics scaling (640x480 cal -> 320x240 images) + imu.csv replay
                {
                    namespace fs = std::filesystem;
                    std::error_code ec16;
                    const fs::path d16 = "/tmp/z2c_test_hal_replay_suite16";
                    fs::remove_all(d16, ec16);
                    fs::create_directories(d16 / "rgb", ec16);
                    fs::create_directories(d16 / "depth_raw", ec16);
                    {
                        std::ofstream jf(d16 / "intrinsics.json");
                        jf << "{\n"
                           << "  \"width\": 640,\n"
                           << "  \"height\": 480,\n"
                           << "  \"fx\": 600.0,\n"
                           << "  \"fy\": 600.0,\n"
                           << "  \"cx\": 320.0,\n"
                           << "  \"cy\": 240.0,\n"
                           << "  \"depth_scale\": 1000.0\n"
                           << "}\n";
                    }
                    {
                        std::ofstream imuf(d16 / "imu.csv");
                        imuf << "timestamp_ns,type,x,y,z\n";
                        imuf << "1000,accel,0.1,9.81,-0.2\n";
                        imuf << "1500,gyro,0.01,-0.02,0.03\n";
                        imuf << "2000,accel,0.2,9.80,-0.1\n";
                        imuf << "2500,gyro,-0.01,0.04,0.02\n";
                    }
                    cv::Mat rgb_s(240, 320, CV_8UC3, cv::Scalar(40, 80, 120));
                    cv::Mat dep_s(240, 320, CV_16UC1, cv::Scalar(350));
                    cv::imwrite((d16 / "rgb/000000.png").string(), rgb_s);
                    cv::imwrite((d16 / "depth_raw/000000.png").string(), dep_s);
                    cv::imwrite((d16 / "rgb/000001.png").string(), rgb_s);
                    cv::imwrite((d16 / "depth_raw/000001.png").string(), dep_s);

                    FolderDatasetSource src(d16.string(), false);
                    if (!src.open()) {
                        fs::remove_all(d16, ec16);
                        std::cerr << "[FAIL] Suite 16b FolderDatasetSource::open failed\n";
                        return 77;
                    }
                    RgbdFrame rf0, rf1;
                    if (!src.grabFrame(rf0) || !src.grabFrame(rf1) || !rf0.valid() || !rf1.valid()) {
                        fs::remove_all(d16, ec16);
                        std::cerr << "[FAIL] Suite 16b grabFrame failed\n";
                        return 78;
                    }
                    const bool intr_ok =
                        std::abs(rf0.intrinsics.fx - 300.0) < 1e-6 &&
                        std::abs(rf0.intrinsics.fy - 300.0) < 1e-6 &&
                        std::abs(rf0.intrinsics.cx - 160.0) < 1e-6 &&
                        std::abs(rf0.intrinsics.cy - 120.0) < 1e-6 &&
                        std::abs(src.intrinsics().fx - 300.0) < 1e-6;
                    const size_t total_imu = rf0.imu_samples.size() + rf1.imu_samples.size();
                    int n_accel = 0, n_gyro = 0;
                    for (const auto& s : rf0.imu_samples) { if (s.is_accel) ++n_accel; else ++n_gyro; }
                    for (const auto& s : rf1.imu_samples) { if (s.is_accel) ++n_accel; else ++n_gyro; }
                    fs::remove_all(d16, ec16);
                    if (!intr_ok || total_imu != 4 || n_accel != 2 || n_gyro != 2) {
                        std::cerr << "[FAIL] Suite 16b HAL replay mismatch: fx=" << rf0.intrinsics.fx
                                  << " cx=" << rf0.intrinsics.cx << " imu=" << total_imu
                                  << " accel=" << n_accel << " gyro=" << n_gyro << "\n";
                        return 79;
                    }
                }

                // 16c. KissCompatibilityGraph::solveWeightedKabsch collinear rejection
                {
                    std::vector<Correspondence3D> col_corrs;
                    std::vector<int> idxs;
                    const cv::Matx33d R_true = so3Exp(cv::Vec3d(0.3, -0.5, 0.2));
                    const cv::Vec3d t_true(0.05, -0.02, 0.35);
                    for (int i = 0; i < 4; ++i) {
                        const cv::Vec3d q(0.02 * i, 0.01 * i, -0.015 * i);
                        const cv::Vec3d p = R_true * q + t_true;
                        Correspondence3D c;
                        c.q_cad = cv::Vec3f(static_cast<float>(q[0]), static_cast<float>(q[1]), static_cast<float>(q[2]));
                        c.p_obs = cv::Vec3f(static_cast<float>(p[0]), static_cast<float>(p[1]), static_cast<float>(p[2]));
                        c.weight = 1.0f;
                        col_corrs.push_back(c);
                        idxs.push_back(i);
                    }
                    cv::Matx33d R_out;
                    cv::Vec3d t_out;
                    if (KissCompatibilityGraph::solveWeightedKabsch(col_corrs, idxs, R_out, t_out)) {
                        std::cerr << "[FAIL] Suite 16c collinear Kabsch was not rejected\n";
                        return 80;
                    }
                    // Perturb one point off the line -> must succeed and recover R_true, t_true
                    const cv::Vec3d q3(0.01, 0.04, 0.02);
                    const cv::Vec3d p3 = R_true * q3 + t_true;
                    col_corrs[3].q_cad = cv::Vec3f(static_cast<float>(q3[0]), static_cast<float>(q3[1]), static_cast<float>(q3[2]));
                    col_corrs[3].p_obs = cv::Vec3f(static_cast<float>(p3[0]), static_cast<float>(p3[1]), static_cast<float>(p3[2]));
                    if (!KissCompatibilityGraph::solveWeightedKabsch(col_corrs, idxs, R_out, t_out) ||
                        cv::norm(R_out - R_true) > 1e-4 || cv::norm(t_out - t_true) > 1e-4) {
                        std::cerr << "[FAIL] Suite 16c non-collinear Kabsch failed\n";
                        return 81;
                    }
                }

                // 16d. ObjectTsdfVolume surface RGB preservation after free-space ray integrations
                {
                    ObjectTsdfVolume tsdf;
                    tsdf.reset(64, 0.0025); // 64^3 * 2.5mm = 0.16m cube (half_extent = 0.08m, trunc = 10mm)
                    const CameraIntrinsics intr_c(160, 120, 150.0, 150.0, 80.0, 60.0, 0.001);
                    const cv::Matx33d R_id = cv::Matx33d::eye();
                    const cv::Vec3d t_obj(0.0, 0.0, 0.30);

                    cv::Mat fs_depth(120, 160, CV_16UC1, cv::Scalar(460)); // 0.46 m behind volume -> pure free space
                    cv::Mat fs_rgb(120, 160, CV_8UC3, cv::Scalar(10, 10, 10));
                    for (int k = 0; k < 6; ++k) {
                        tsdf.integrateFrame(fs_rgb, fs_depth, cv::Mat(), intr_c, R_id, t_obj);
                    }

                    // Render front disc at z_cam = 0.280m (z_obj = -0.020m) with vivid BGR (20, 40, 240) => RGB (240, 40, 20)
                    cv::Mat surf_depth = cv::Mat::zeros(120, 160, CV_16UC1);
                    cv::Mat surf_rgb(120, 160, CV_8UC3, cv::Scalar(20, 40, 240));
                    const double rad = 0.035;
                    for (int v = 0; v < 120; ++v) {
                        for (int u = 0; u < 160; ++u) {
                            const double dx = (u - intr_c.cx) * 0.28 / intr_c.fx;
                            const double dy = (v - intr_c.cy) * 0.28 / intr_c.fy;
                            if (dx * dx + dy * dy <= rad * rad) {
                                surf_depth.at<uint16_t>(v, u) = 280;
                            }
                        }
                    }
                    for (int k = 0; k < 30; ++k) {
                        tsdf.integrateFrame(surf_rgb, surf_depth, cv::Mat(), intr_c, R_id, t_obj);
                    }
                    CanonicalMesh m_col = tsdf.extractMesh(false);
                    if (m_col.empty() || m_col.vertex_colors.size() != m_col.vertices.size()) {
                        std::cerr << "[FAIL] Suite 16d TSDF mesh extraction failed\n";
                        return 82;
                    }
                    double sr = 0.0, sg = 0.0, sb = 0.0;
                    int front_cnt = 0;
                    for (size_t i = 0; i < m_col.vertices.size(); ++i) {
                        if (m_col.vertices[i][2] < -0.015) {
                            const auto& vc = m_col.vertex_colors[i];
                            sr += vc[0]; sg += vc[1]; sb += vc[2];
                            ++front_cnt;
                        }
                    }
                    if (front_cnt < 50) {
                        std::cerr << "[FAIL] Suite 16d too few front surface vertices: " << front_cnt << "\n";
                        return 82;
                    }
                    const double inv_n = 1.0 / static_cast<double>(front_cnt);
                    const double mr = sr * inv_n, mg = sg * inv_n, mb = sb * inv_n;
                    if (mr < 230.0 || mg > 48.0 || mb > 28.0) {
                        std::cerr << "[FAIL] Suite 16d TSDF color diluted by free-space weight: RGB=("
                                  << mr << "," << mg << "," << mb << ") expected ~(240,40,20)\n";
                        return 83;
                    }
                }

                // 16e. SceneGraphManager tracker-instance-aware mesh cache & removal invalidation
                {
                    const CameraIntrinsics intr_m(320, 240, 300.0, 300.0, 160.0, 120.0, 0.001);
                    auto makeSphereFrame = [&](double cx_obj, double rad_obj, const cv::Vec3b& bgr_c) -> RgbdFrame {
                        RgbdFrame f;
                        f.width = 320; f.height = 240; f.intrinsics = intr_m; f.depth_scale = 0.001;
                        f.rgb = cv::Mat(240, 320, CV_8UC3, cv::Scalar(15, 15, 15));
                        f.depth_z16 = cv::Mat::zeros(240, 320, CV_16UC1);
                        for (int v = 0; v < 240; ++v) {
                            for (int u = 0; u < 320; ++u) {
                                const double x = (u - intr_m.cx) * 0.35 / intr_m.fx - cx_obj;
                                const double y = (v - intr_m.cy) * 0.35 / intr_m.fy;
                                const double r2 = x * x + y * y;
                                if (r2 < rad_obj * rad_obj) {
                                    const double z = 0.35 - std::sqrt(rad_obj * rad_obj - r2);
                                    f.depth_z16.at<uint16_t>(v, u) = static_cast<uint16_t>(std::round(z * 1000.0));
                                    f.rgb.at<cv::Vec3b>(v, u) = bgr_c;
                                }
                            }
                        }
                        return f;
                    };

                    SceneGraphManager sgm;
                    RgbdFrame f_a = makeSphereFrame(-0.07, 0.042, cv::Vec3b(40, 180, 220));
                    RgbdFrame f_b = makeSphereFrame( 0.07, 0.032, cv::Vec3b(220, 90, 40));

                    const int id_a = sgm.spawnModelFreeFromBox(f_a, cv::Rect(50, 70, 100, 100), "obj_a");
                    if (id_a < 0) {
                        std::cerr << "[FAIL] Suite 16e spawn obj_a failed\n";
                        return 84;
                    }
                    uint64_t seen_rev = 0;
                    bool seen_cov = false;
                    SceneRenderSnapshot snap_a = sgm.captureRenderSnapshot(false, true, false, seen_rev, seen_cov);
                    if (!snap_a.has_active_free || snap_a.active_free.instance_id != id_a || !snap_a.has_new_live_mesh) {
                        std::cerr << "[FAIL] Suite 16e snapshot for obj_a failed\n";
                        return 85;
                    }

                    // Spawn second tracker with SAME initial mesh_revision == 1 -> MUST emit new live mesh!
                    const int id_b = sgm.spawnModelFreeFromBox(f_b, cv::Rect(170, 70, 100, 100), "obj_b");
                    if (id_b < 0 || id_b == id_a) {
                        std::cerr << "[FAIL] Suite 16e spawn obj_b failed\n";
                        return 86;
                    }
                    SceneRenderSnapshot snap_b = sgm.captureRenderSnapshot(false, true, false, seen_rev, seen_cov);
                    if (!snap_b.has_active_free || snap_b.active_free.instance_id != id_b || !snap_b.has_new_live_mesh) {
                        std::cerr << "[FAIL] Suite 16e cache collided across trackers with same revision\n";
                        return 87;
                    }

                    // Remove active tracker id_b -> cache must invalidate and switch back to id_a!
                    sgm.removeModelFreeObject(id_b);
                    SceneRenderSnapshot snap_back = sgm.captureRenderSnapshot(false, true, false, seen_rev, seen_cov);
                    if (!snap_back.has_active_free || snap_back.active_free.instance_id != id_a || !snap_back.has_new_live_mesh) {
                        std::cerr << "[FAIL] Suite 16e removing active tracker did not invalidate mesh cache\n";
                        return 88;
                    }
                    sgm.removeModelFreeObject(id_a);
                    SceneRenderSnapshot snap_empty = sgm.captureRenderSnapshot(false, true, false, seen_rev, seen_cov);
                    if (snap_empty.has_active_free || snap_empty.has_new_live_mesh || seen_rev != 0) {
                        std::cerr << "[FAIL] Suite 16e removing last tracker left stale cache\n";
                        return 89;
                    }
                }

                std::cout << "[PASS] Suite 16: so3Log(180°), HAL Intrinsics+IMU Replay, Collinear Kabsch, TSDF RGB, Multi-Tracker Mesh Cache\n";
            }
        }
    }

    std::cout << "=== ALL ZERO2CAD TESTS PASSED ===\n";
    return 0;
}
