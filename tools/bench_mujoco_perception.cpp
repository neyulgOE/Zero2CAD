#include "z2c/engine/ModelFreeTracker.h"
#include "z2c/engine/SmartKeyframeCollector.h"
#include "z2c/hal/CanonicalMesh.h"
#include "z2c/hal/MuJoCoSimSource.h"
#include "z2c/primitives/Schur6D.h"

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using namespace z2c;

namespace {

constexpr double kPi = 3.14159265358979323846;

// Construct a strictly watertight, 2-manifold, X/Y/Z-asymmetric stepped L-block CAD mesh.
// Default scale=1.0 -> 88 x 62 x 74 mm; scale_xy/z lets recon benchmark use 108 x 78 x 88 mm.
CanonicalMesh buildSteppedLBlockCad(double lx = 0.088, double ly = 0.062, double lz = 0.074) {
    CanonicalMesh m;
    m.name = "mujoco_stepped_lblock";

    const double sx = lx * (42.0 / 88.0);
    const double sy = ly * (30.0 / 62.0);
    const double xy[8][2] = {
        {0.0, 0.0}, // 0
        {sx,  0.0}, // 1
        {lx,  0.0}, // 2
        {lx,  sy},  // 3
        {sx,  sy},  // 4
        {sx,  ly},  // 5
        {0.0, ly},  // 6
        {0.0, sy},  // 7
    };
    const double z0 = 0.0;
    const double z1 = lz * (44.0 / 74.0);
    const double z2 = lz;

    // Vertices 0..7 at z0, 8..15 at z1
    for (int i = 0; i < 8; ++i) m.vertices.emplace_back(xy[i][0], xy[i][1], z0);
    for (int i = 0; i < 8; ++i) m.vertices.emplace_back(xy[i][0], xy[i][1], z1);
    // Vertices 16..21 at z2 for the 6-vertex tall wing {0, 1, 4, 5, 6, 7}
    const int tall_ring[6] = {0, 1, 4, 5, 6, 7};
    for (int k = 0; k < 6; ++k) {
        const int idx = tall_ring[k];
        m.vertices.emplace_back(xy[idx][0], xy[idx][1], z2);
    }

    auto addQuad = [&](int a, int b, int c, int d) {
        m.triangles.emplace_back(a, b, c);
        m.triangles.emplace_back(a, c, d);
    };

    // Bottom cap at z0 (outward normal -Z, CW from +Z)
    addQuad(0, 7, 4, 1); // Quad 1
    addQuad(1, 4, 3, 2); // Quad 2
    addQuad(7, 6, 5, 4); // Quad 3

    // Layer 0 outer vertical walls (z0 -> z1) around full 8-vertex CCW loop
    for (int i = 0; i < 8; ++i) {
        const int j = (i + 1) % 8;
        addQuad(i, j, 8 + j, 8 + i);
    }

    // Mid-step horizontal cap at z1 on Quad 2 (outward normal +Z, CCW)
    addQuad(8 + 1, 8 + 2, 8 + 3, 8 + 4);

    // Layer 1 vertical walls (z1 -> z2) around 6-vertex tall-wing CCW loop {0,1,4,5,6,7}
    for (int k = 0; k < 6; ++k) {
        const int kn = (k + 1) % 6;
        const int b0 = 8 + tall_ring[k];
        const int b1 = 8 + tall_ring[kn];
        const int t0 = 16 + k;
        const int t1 = 16 + kn;
        addQuad(b0, b1, t1, t0);
    }

    // Top cap at z2 on Quad 1 & Quad 3 (outward normal +Z, CCW):
    // tall_ring indices: 0->16, 1->17, 4->18, 5->19, 6->20, 7->21
    addQuad(16, 17, 18, 21); // Quad 1
    addQuad(21, 18, 19, 20); // Quad 3

    m.updateBounds();
    m.computeNormals();
    m.normalizeToCanonicalMetric(false, 1.0);
    return m;
}

CanonicalMesh buildColorBoxCad(double lx = 0.084, double ly = 0.066, double lz = 0.072) {
    CanonicalMesh m;
    m.name = "mujoco_color_box";
    const double hx = 0.5 * lx, hy = 0.5 * ly, hz = 0.5 * lz;
    m.vertices = {
        {-hx, -hy, -hz}, { hx, -hy, -hz}, { hx,  hy, -hz}, {-hx,  hy, -hz},
        {-hx, -hy,  hz}, { hx, -hy,  hz}, { hx,  hy,  hz}, {-hx,  hy,  hz}
    };
    m.triangles = {
        {0, 2, 1}, {0, 3, 2}, {4, 5, 6}, {4, 6, 7},
        {0, 1, 5}, {0, 5, 4}, {2, 3, 7}, {2, 7, 6},
        {0, 4, 7}, {0, 7, 3}, {1, 2, 6}, {1, 6, 5}
    };
    m.updateBounds();
    m.computeNormals();
    m.normalizeToCanonicalMetric(false, 1.0);
    return m;
}

// 6-face vivid distinct saturated solid-color cube texture (RLUDFB 768x512) for CuboidSolver multi-view verification.
bool writeSixFaceBoxTexture(const std::string& png_path) {
    constexpr int T = 256;
    cv::Mat atlas(2 * T, 3 * T, CV_8UC3, cv::Scalar(30, 30, 30));
    // 6 distinct well-separated saturated hues (BGR) — none match the neutral gray worktable
    const cv::Scalar face_cols[6] = {
        cv::Scalar(35, 35, 225),   // R: vivid red
        cv::Scalar(225, 65, 30),   // L: vivid blue
        cv::Scalar(195, 45, 195),  // U: vivid magenta-violet
        cv::Scalar(30, 215, 230),  // D: vivid yellow
        cv::Scalar(40, 200, 55),   // F: vivid green
        cv::Scalar(25, 130, 235),  // B: vivid orange
    };
    for (int f = 0; f < 6; ++f) {
        const int r0 = (f / 3) * T;
        const int c0 = (f % 3) * T;
        cv::Mat tile = atlas(cv::Rect(c0, r0, T, T));
        tile.setTo(face_cols[f]);
        // Crisp 3x3 seam grid lines mimicking a Rubik cube
        cv::rectangle(tile, cv::Rect(0, 0, T, T), cv::Scalar(25, 25, 25), 4);
        cv::line(tile, cv::Point(T / 3, 0), cv::Point(T / 3, T), cv::Scalar(25, 25, 25), 3);
        cv::line(tile, cv::Point(2 * T / 3, 0), cv::Point(2 * T / 3, T), cv::Scalar(25, 25, 25), 3);
        cv::line(tile, cv::Point(0, T / 3), cv::Point(T, T / 3), cv::Scalar(25, 25, 25), 3);
        cv::line(tile, cv::Point(0, 2 * T / 3), cv::Point(T, 2 * T / 3), cv::Scalar(25, 25, 25), 3);
    }
    return cv::imwrite(png_path, atlas);
}

bool writeSolidMatteTexture(const std::string& png_path, const cv::Scalar& bgr) {
    cv::Mat img(128, 128, CV_8UC3, bgr);
    return cv::imwrite(png_path, img);
}

// Construct a strictly watertight outward-wound hollow thin-shell tapered cup CAD mesh.
CanonicalMesh buildHollowTaperedCupCad(double r_bot = 0.028,
                                       double r_top = 0.039,
                                       double height = 0.090,
                                       double wall = 0.0026,
                                       int n_seg = 64) {
    CanonicalMesh m;
    m.name = "mujoco_tapered_cup";

    // Closed CCW meridian profile in (r, z)
    const double prof[6][2] = {
        {0.0,           0.0},
        {r_bot,         0.0},
        {r_top,         height},
        {r_top - wall,  height},
        {r_bot - wall,  wall},
        {0.0,           wall},
    };
    constexpr int kP = 6;
    std::vector<std::vector<int>> vid(kP, std::vector<int>(n_seg, -1));
    for (int pi = 0; pi < kP; ++pi) {
        const double rv = prof[pi][0];
        const double zv = prof[pi][1];
        if (rv <= 1e-9) {
            const int id = static_cast<int>(m.vertices.size());
            m.vertices.emplace_back(0.0, 0.0, zv);
            for (int j = 0; j < n_seg; ++j) vid[pi][j] = id;
        } else {
            for (int j = 0; j < n_seg; ++j) {
                const double th = (2.0 * kPi * j) / static_cast<double>(n_seg);
                vid[pi][j] = static_cast<int>(m.vertices.size());
                m.vertices.emplace_back(rv * std::cos(th), rv * std::sin(th), zv);
            }
        }
    }

    for (int pi = 0; pi < kP - 1; ++pi) {
        const int pn = pi + 1;
        for (int j = 0; j < n_seg; ++j) {
            const int jn = (j + 1) % n_seg;
            const int a = vid[pi][j];
            const int b = vid[pi][jn];
            const int c = vid[pn][jn];
            const int d = vid[pn][j];
            if (a == b && c == d) continue;
            if (a == b) {
                m.triangles.emplace_back(a, c, d); // bottom cap outward -Z
            } else if (c == d) {
                m.triangles.emplace_back(a, b, c); // inner floor cap outward +Z
            } else {
                m.triangles.emplace_back(a, b, c);
                m.triangles.emplace_back(a, c, d);
            }
        }
    }

    m.updateBounds();
    m.computeNormals();
    m.normalizeToCanonicalMetric(false, 1.0);
    return m;
}

// Construct a strictly watertight, outward-wound, asymmetric tri-axial sculpted housing
// (curved non-planar walls + non-circular cross-section + flat stable top/bottom pads).
// Rejects both CuboidSolver and Axisymmetric Lathe -> exercises the general Stage 2-4 TSDF pipeline.
CanonicalMesh buildAsymmetricSculptedHousingCad(double rx = 0.044,
                                                double ry = 0.031,
                                                double height = 0.052,
                                                int n_seg = 64,
                                                int n_rings = 21) {
    CanonicalMesh m;
    m.name = "mujoco_asym_housing";

    const double half_h = 0.5 * height;
    std::vector<std::vector<int>> ring_vid(n_rings, std::vector<int>(n_seg, -1));
    for (int iz = 0; iz < n_rings; ++iz) {
        const double u = -1.0 + 2.0 * static_cast<double>(iz) / static_cast<double>(n_rings - 1); // [-1, 1]
        const double z = u * half_h;
        // Smooth barrel profile with flat stable resting pads at z = +-half_h
        const double sz = 0.80 + 0.20 * std::cos(0.5 * kPi * u);
        // Subtle Z-taper so upright vs upside-down are geometrically distinct
        const double z_asym = 1.0 - 0.07 * u;
        for (int j = 0; j < n_seg; ++j) {
            const double th = (2.0 * kPi * j) / static_cast<double>(n_seg);
            const double mod = 1.0 + 0.14 * std::cos(th) + 0.08 * std::sin(2.0 * th);
            const double x = rx * sz * z_asym * mod * std::cos(th);
            const double y = ry * sz * z_asym * mod * std::sin(th);
            ring_vid[iz][j] = static_cast<int>(m.vertices.size());
            m.vertices.emplace_back(x, y, z);
        }
    }

    const int bot_center = static_cast<int>(m.vertices.size());
    m.vertices.emplace_back(0.0, 0.0, -half_h);
    const int top_center = static_cast<int>(m.vertices.size());
    m.vertices.emplace_back(0.0, 0.0, +half_h);

    for (int j = 0; j < n_seg; ++j) {
        const int jn = (j + 1) % n_seg;
        // Bottom cap outward normal = -Z
        m.triangles.emplace_back(bot_center, ring_vid[0][jn], ring_vid[0][j]);
        // Top cap outward normal = +Z
        m.triangles.emplace_back(top_center, ring_vid[n_rings - 1][j], ring_vid[n_rings - 1][jn]);
    }
    for (int iz = 0; iz < n_rings - 1; ++iz) {
        for (int j = 0; j < n_seg; ++j) {
            const int jn = (j + 1) % n_seg;
            const int a = ring_vid[iz][j];
            const int b = ring_vid[iz][jn];
            const int c = ring_vid[iz + 1][jn];
            const int d = ring_vid[iz + 1][j];
            m.triangles.emplace_back(a, b, c);
            m.triangles.emplace_back(a, c, d);
        }
    }

    m.updateBounds();
    m.computeNormals();
    m.normalizeToCanonicalMetric(false, 1.0);
    return m;
}

// Generate a deterministic 6-face RLUDFB cube-map PNG (768x512 = 3x2 tiles of 256x256)
// with crisp multi-scale non-skin high-contrast patterns for ORB/SIFT/LightGlue matching.
bool writeSixFaceCubeTexture(const std::string& png_path) {
    constexpr int T = 256;
    cv::Mat atlas(2 * T, 3 * T, CV_8UC3, cv::Scalar(30, 30, 30));

    // Distinct non-skin base palettes (BGR) for R, L, U, D, F, B faces
    const cv::Scalar bg_cols[6] = {
        cv::Scalar(195, 70, 45),   // R: vivid blue
        cv::Scalar(55, 175, 65),   // L: emerald green
        cv::Scalar(185, 165, 50),  // U: teal-cyan
        cv::Scalar(170, 55, 165),  // D: magenta-violet
        cv::Scalar(45, 165, 205),  // F: gold-amber (high saturation, non-skin)
        cv::Scalar(65, 70, 195),   // B: crimson
    };
    const cv::Scalar fg_cols[6] = {
        cv::Scalar(245, 240, 225),
        cv::Scalar(25, 35, 30),
        cv::Scalar(30, 35, 55),
        cv::Scalar(240, 245, 210),
        cv::Scalar(25, 30, 40),
        cv::Scalar(235, 240, 245),
    };

    for (int f = 0; f < 6; ++f) {
        const int r0 = (f / 3) * T;
        const int c0 = (f % 3) * T;
        cv::Mat tile = atlas(cv::Rect(c0, r0, T, T));
        tile.setTo(bg_cols[f]);

        // Deterministic grid of unique sharp corner blocks (avoids repeating symmetry across faces)
        for (int gy = 0; gy < 8; ++gy) {
            for (int gx = 0; gx < 8; ++gx) {
                const int h = ((gx * 37 + gy * 91 + f * 53) ^ ((gx + 2) * (gy + 3) * (f + 5))) & 255;
                const int x = gx * 32 + 4;
                const int y = gy * 32 + 4;
                if ((h & 3) == 0) {
                    cv::rectangle(tile, cv::Rect(x, y, 22, 22), fg_cols[f], cv::FILLED);
                    cv::rectangle(tile, cv::Rect(x + 6, y + 6, 10, 10), bg_cols[(f + 2) % 6], cv::FILLED);
                } else if ((h & 3) == 1) {
                    cv::Point tri[3] = {{x + 11, y}, {x + 23, y + 22}, {x, y + 22}};
                    cv::fillConvexPoly(tile, tri, 3, fg_cols[f]);
                } else if ((h & 3) == 2) {
                    cv::circle(tile, cv::Point(x + 11, y + 11), 10, fg_cols[f], cv::FILLED);
                    cv::rectangle(tile, cv::Rect(x + 9, y + 2, 4, 18), bg_cols[(f + 3) % 6], cv::FILLED);
                } else {
                    cv::line(tile, cv::Point(x, y), cv::Point(x + 22, y + 22), fg_cols[f], 4);
                    cv::line(tile, cv::Point(x + 22, y), cv::Point(x, y + 22), fg_cols[f], 4);
                }
            }
        }
        // Unique face border & asymmetric corner fiducial
        cv::rectangle(tile, cv::Rect(3, 3, T - 6, T - 6), fg_cols[f], 3);
        cv::rectangle(tile, cv::Rect(14 + f * 18, 14 + (f % 3) * 28, 36, 20), cv::Scalar(250, 250, 250), cv::FILLED);
        cv::rectangle(tile, cv::Rect(18 + f * 18, 18 + (f % 3) * 28, 28, 12), cv::Scalar(15, 15, 15), cv::FILLED);
    }

    return cv::imwrite(png_path, atlas);
}

#ifdef Z2C_HAS_MUJOCO

cv::Point projectCenterUv(const cv::Vec3d& t_cam, const CameraIntrinsics& intr) {
    const double z = std::max(0.05, t_cam[2]);
    return cv::Point(
        std::clamp(static_cast<int>(std::round(t_cam[0] * intr.fx / z + intr.principalX())), 2, intr.width - 3),
        std::clamp(static_cast<int>(std::round(t_cam[1] * intr.fy / z + intr.principalY())), 2, intr.height - 3));
}

int runPerceptionOcclusionGate(double max_p50_ms, double max_track_t_mm = -1.0, double max_track_r_deg = -1.0) {
    const fs::path work_dir = fs::temp_directory_path() / "z2c_mujoco_perc_gate";
    std::error_code ec;
    fs::remove_all(work_dir, ec);
    fs::create_directories(work_dir, ec);

    const CanonicalMesh cad = buildSteppedLBlockCad();
    const std::string cad_path = (work_dir / "stepped_lblock_mesh.ply").string();
    const std::string tex_path = (work_dir / "stepped_lblock_tex.png").string();
    if (!cad.saveBinaryPly(cad_path) || !writeSixFaceCubeTexture(tex_path)) {
        std::cerr << "[FAIL] Failed to write procedural CAD mesh or cube texture\n";
        return 1;
    }

    MuJoCoSimSource sim(640, 480);
    if (!sim.loadTargetMesh(cad_path, tex_path) || !sim.open()) {
        std::cerr << "[FAIL] MuJoCoSimSource failed to open: " << sim.lastErrorMessage() << "\n";
        fs::remove_all(work_dir, ec);
        return 2;
    }

    sim.setCameraOrbitPose(0.95, 0.42, 0.0, 0.0);
    sim.setTargetRotationRpyDeg(0.0, 0.0, 0.0);
    sim.setTargetOffsetXY(0.0, 0.0);
    sim.setOcclusionPercent(0.0);

    RgbdFrame f0;
    if (!sim.grabFrame(f0) || !f0.valid()) {
        std::cerr << "[FAIL] MuJoCoSimSource grabFrame(0) failed\n";
        sim.close();
        fs::remove_all(work_dir, ec);
        return 3;
    }
    cv::Matx33d R_gt0;
    cv::Vec3d t_gt0;
    sim.getGroundTruthPose(R_gt0, t_gt0);

    ModelFreeTracker tracker(1);
    const cv::Point click_uv = projectCenterUv(t_gt0, f0.intrinsics);
    // Verify front-facing exterior depth (guards against inside-out mesh winding / negative unit_scale inversion)
    const double z_center_m = f0.depth_z16.at<uint16_t>(click_uv.y, click_uv.x) * f0.depth_scale;
    if (z_center_m <= 0.05 || z_center_m >= t_gt0[2]) {
        std::cerr << "[FAIL] MuJoCo rendered inverted/back-face depth at target center (z_front="
                  << z_center_m << "m >= z_centroid=" << t_gt0[2] << "m)\n";
        sim.close();
        fs::remove_all(work_dir, ec);
        return 4;
    }
    if (!tracker.initFromClick(f0, click_uv, "mujoco_lblock")) {
        std::cerr << "[FAIL] ModelFreeTracker::initFromClick failed on MuJoCo frame 0 at ("
                  << click_uv.x << "," << click_uv.y << ")\n";
        sim.close();
        fs::remove_all(work_dir, ec);
        return 4;
    }

    std::vector<double> latencies_ms;
    ObjectPose p0 = tracker.processFrame(f0);
    latencies_ms.push_back(tracker.lastLatencyMs());
    if (!p0.valid || p0.is_hold) {
        std::cerr << "[FAIL] ModelFreeTracker initial MuJoCo frame tracking failed\n";
        sim.close();
        fs::remove_all(work_dir, ec);
        return 5;
    }

    // Exact rigid calibration between ModelFreeTracker's frame-0 origin and MuJoCo's canonical CAD frame
    const cv::Matx33d R_mft_from_gt = p0.R.t() * R_gt0;
    const cv::Vec3d t_mft_from_gt = p0.R.t() * (t_gt0 - p0.t);

    double max_track_t_err_mm = 0.0;
    double max_track_r_err_deg = 0.0;

    // Phase 1: 10 smooth active tracking frames orbiting camera & rotating object to build TSDF + Landmark Bank
    for (int k = 1; k <= 10; ++k) {
        sim.setCameraOrbitPose(0.95, 0.42, 2.5 * k, 0.0);
        sim.setTargetRotationRpyDeg(0.0, 0.0, 1.2 * k);
        RgbdFrame fk;
        if (!sim.grabFrame(fk)) {
            std::cerr << "[FAIL] MuJoCo grabFrame failed at step " << k << "\n";
            sim.close();
            fs::remove_all(work_dir, ec);
            return 6;
        }
        cv::Matx33d R_gtk;
        cv::Vec3d t_gtk;
        sim.getGroundTruthPose(R_gtk, t_gtk);

        ObjectPose pk = tracker.processFrame(fk);
        latencies_ms.push_back(tracker.lastLatencyMs());
        if (!pk.valid || pk.is_hold) {
            std::cerr << "[FAIL] ModelFreeTracker lost track during Phase 1 at step " << k << "\n";
            sim.close();
            fs::remove_all(work_dir, ec);
            return 7;
        }
        const cv::Matx33d R_pred = pk.R * R_mft_from_gt;
        const cv::Vec3d t_pred = pk.R * t_mft_from_gt + pk.t;
        const double t_err = cv::norm(t_pred - t_gtk) * 1000.0;
        const double r_err = cv::norm(so3Log(R_pred * R_gtk.t())) * 180.0 / kPi;
        max_track_t_err_mm = std::max(max_track_t_err_mm, t_err);
        max_track_r_err_deg = std::max(max_track_r_err_deg, r_err);
    }

    const size_t tris_before_occ = tracker.extractLiveMesh(false).triangleCount();
    const size_t lm_before_occ = tracker.landmarkCount();

    // Phase 2: 100% Full Occlusion via MuJoCo physical occluder cylinder along camera LOS (5 frames)
    sim.setOcclusionPercent(100.0);
    for (int k = 1; k <= 5; ++k) {
        RgbdFrame fo;
        if (!sim.grabFrame(fo)) {
            std::cerr << "[FAIL] MuJoCo occluded grabFrame failed\n";
            sim.close();
            fs::remove_all(work_dir, ec);
            return 8;
        }
        cv::Matx33d R_gto;
        cv::Vec3d t_gto;
        sim.getGroundTruthPose(R_gto, t_gto);
        const cv::Point c_uv = projectCenterUv(t_gto, fo.intrinsics);
        const double z_meas_m = fo.depth_z16.at<uint16_t>(c_uv.y, c_uv.x) * fo.depth_scale;
        if (k == 1 && (z_meas_m <= 0.05 || z_meas_m > t_gto[2] - 0.06)) {
            std::cerr << "[FAIL] MuJoCo 100% occluder did not block object center ray (z_meas="
                      << z_meas_m << "m vs z_obj=" << t_gto[2] << "m)\n";
            sim.close();
            fs::remove_all(work_dir, ec);
            return 9;
        }

        ObjectPose po = tracker.processFrame(fo);
        latencies_ms.push_back(tracker.lastLatencyMs());
        if (k <= 3) {
            if (!po.valid || !po.is_hold || po.method != "P2P_HOLD") {
                std::cerr << "[FAIL] Expected P2P_HOLD on MuJoCo occluded frame " << k
                          << ", got valid=" << po.valid << " method=" << po.method << "\n";
                sim.close();
                fs::remove_all(work_dir, ec);
                return 10;
            }
        } else {
            if (po.valid || tracker.state() != ModelFreeState::OCCLUDED_MEMORY) {
                std::cerr << "[FAIL] Expected OCCLUDED_MEMORY on MuJoCo occluded frame " << k << "\n";
                sim.close();
                fs::remove_all(work_dir, ec);
                return 11;
            }
        }
    }

    const size_t tris_after_occ = tracker.extractLiveMesh(false).triangleCount();
    if (tris_before_occ == 0 || tris_after_occ != tris_before_occ) {
        std::cerr << "[FAIL] TSDF mesh mutated during 100% occlusion (before=" << tris_before_occ
                  << ", after=" << tris_after_occ << ")\n";
        sim.close();
        fs::remove_all(work_dir, ec);
        return 12;
    }

    // Phase 3: Clear occluder with a rigid 6DoF object jump (+22mm X, -14mm Y, +8 deg yaw) -> instant relocalization!
    sim.setOcclusionPercent(0.0);
    sim.setCameraOrbitPose(0.95, 0.42, 12.0, 0.0);
    sim.setTargetOffsetXY(0.022, -0.014);
    sim.setTargetRotationRpyDeg(0.0, 0.0, 8.0);

    RgbdFrame f_re;
    if (!sim.grabFrame(f_re)) {
        std::cerr << "[FAIL] MuJoCo post-occlusion grabFrame failed\n";
        sim.close();
        fs::remove_all(work_dir, ec);
        return 13;
    }
    cv::Matx33d R_gt_re;
    cv::Vec3d t_gt_re;
    sim.getGroundTruthPose(R_gt_re, t_gt_re);

    ObjectPose p_reloc = tracker.processFrame(f_re);
    latencies_ms.push_back(tracker.lastLatencyMs());
    const cv::Matx33d R_pred_re = p_reloc.R * R_mft_from_gt;
    const cv::Vec3d t_pred_re = p_reloc.R * t_mft_from_gt + p_reloc.t;
    const double reloc_t_err_mm = cv::norm(t_pred_re - t_gt_re) * 1000.0;
    const double reloc_r_err_deg = cv::norm(so3Log(R_pred_re * R_gt_re.t())) * 180.0 / kPi;

    if (!p_reloc.valid || p_reloc.is_hold || p_reloc.method != "P2P_RELOCALIZED" ||
        reloc_t_err_mm > 10.0 || reloc_r_err_deg > 6.0) {
        std::cerr << "[FAIL] MuJoCo 100%-occlusion relocalization gate failed: valid=" << p_reloc.valid
                  << " method=" << p_reloc.method << " t_err=" << reloc_t_err_mm
                  << "mm r_err=" << reloc_r_err_deg << "deg (lm=" << lm_before_occ << ")\n";
        sim.close();
        fs::remove_all(work_dir, ec);
        return 14;
    }

    // Phase 4: Verify 3 post-relocalization tracking frames remain locked and measure pose error vs GT
    double max_post_track_t_err_mm = 0.0;
    double max_post_track_r_err_deg = 0.0;
    for (int k = 1; k <= 3; ++k) {
        sim.setCameraOrbitPose(0.95, 0.42, 12.0 + 2.5 * k, 0.0);
        RgbdFrame fp;
        sim.grabFrame(fp);
        cv::Matx33d R_gtp;
        cv::Vec3d t_gtp;
        sim.getGroundTruthPose(R_gtp, t_gtp);
        ObjectPose pp = tracker.processFrame(fp);
        latencies_ms.push_back(tracker.lastLatencyMs());
        if (!pp.valid || pp.is_hold || pp.method != "P2P_TRACKING") {
            std::cerr << "[FAIL] Post-relocalization tracking failed at frame " << k << "\n";
            sim.close();
            fs::remove_all(work_dir, ec);
            return 15;
        }
        const cv::Matx33d R_pred_p = pp.R * R_mft_from_gt;
        const cv::Vec3d t_pred_p = pp.R * t_mft_from_gt + pp.t;
        const double t_err_p = cv::norm(t_pred_p - t_gtp) * 1000.0;
        const double r_err_p = cv::norm(so3Log(R_pred_p * R_gtp.t())) * 180.0 / kPi;
        max_post_track_t_err_mm = std::max(max_post_track_t_err_mm, t_err_p);
        max_post_track_r_err_deg = std::max(max_post_track_r_err_deg, r_err_p);
    }

    std::sort(latencies_ms.begin(), latencies_ms.end());
    const double p50_ms = latencies_ms[latencies_ms.size() / 2];
    const double p95_ms = latencies_ms[(latencies_ms.size() * 95) / 100];

    sim.close();
    fs::remove_all(work_dir, ec);

    std::cout << std::fixed << std::setprecision(2)
              << "[MuJoCo Point2Pose] phase1_max_err=(" << max_track_t_err_mm << " mm, " << max_track_r_err_deg
              << " deg) | phase4_max_err=(" << max_post_track_t_err_mm << " mm, " << max_post_track_r_err_deg
              << " deg) | 100%_occ_reloc=(" << reloc_t_err_mm << " mm, " << reloc_r_err_deg
              << " deg) | lm=" << lm_before_occ << " | tsdf_tris=" << tris_after_occ
              << " | latency p50=" << p50_ms << " ms, p95=" << p95_ms << " ms\n";

    if (p50_ms > max_p50_ms) {
        std::cerr << "[FAIL] MuJoCo Point2Pose p50 latency " << p50_ms << " ms > gate " << max_p50_ms << " ms\n";
        return 16;
    }
    const double peak_track_t_mm = std::max(max_track_t_err_mm, max_post_track_t_err_mm);
    const double peak_track_r_deg = std::max(max_track_r_err_deg, max_post_track_r_err_deg);
    if ((max_track_t_mm > 0.0 && peak_track_t_mm > max_track_t_mm) ||
        (max_track_r_deg > 0.0 && peak_track_r_deg > max_track_r_deg)) {
        std::cerr << "[FAIL] MuJoCo Point2Pose tracking error gate failed: peak=(" << peak_track_t_mm
                  << " mm, " << peak_track_r_deg << " deg) > gate=(" << max_track_t_mm
                  << " mm, " << max_track_r_deg << " deg)\n";
        return 17;
    }
    std::cout << "[PASS] MuJoCo Point2Pose Tracking, 100% Occlusion Recovery & Latency Gate\n";
    return 0;
}

bool isEqualOrAncestorPath(const fs::path& cand_norm, const fs::path& target_norm) {
    auto it_c = cand_norm.begin();
    auto it_t = target_norm.begin();
    for (; it_c != cand_norm.end(); ++it_c, ++it_t) {
        if (it_t == target_norm.end() || *it_c != *it_t) return false;
    }
    return true;
}

bool isUnsafeExportPath(const fs::path& out_dir, std::string& out_reason) {
    if (out_dir.empty()) {
        out_reason = "empty path";
        return true;
    }
    if (out_dir == out_dir.root_path() || out_dir.parent_path() == out_dir.root_path()) {
        out_reason = "root or top-level system directory";
        return true;
    }
    std::error_code ec;
    fs::path cwd = fs::weakly_canonical(fs::current_path(ec), ec);
    if (cwd.empty()) cwd = fs::current_path(ec).lexically_normal();
    if (!cwd.empty() && isEqualOrAncestorPath(out_dir, cwd)) {
        out_reason = "current working directory or an ancestor of it";
        return true;
    }
    if (const char* home_env = std::getenv("HOME"); home_env && home_env[0] != '\0') {
        fs::path home_p = fs::weakly_canonical(fs::path(home_env), ec);
        if (home_p.empty()) home_p = fs::path(home_env).lexically_normal();
        if (!home_p.empty() && isEqualOrAncestorPath(out_dir, home_p)) {
            out_reason = "HOME directory or an ancestor of HOME";
            return true;
        }
    }
    if (fs::exists(out_dir / ".git", ec) || fs::exists(out_dir / "CMakeLists.txt", ec)) {
        out_reason = "source repository directory";
        return true;
    }
    return false;
}

int exportReconSession(const std::string& out_dir_str, bool allow_overwrite) {
    if (out_dir_str.empty()) {
        std::cerr << "[FAIL] Export directory path must not be empty.\n";
        return 20;
    }
    std::error_code ec;
    fs::path out_dir = fs::weakly_canonical(fs::absolute(out_dir_str, ec), ec);
    if (ec || out_dir.empty()) {
        ec.clear();
        out_dir = fs::absolute(out_dir_str, ec).lexically_normal();
    }

    std::string unsafe_reason;
    if (isUnsafeExportPath(out_dir, unsafe_reason)) {
        std::cerr << "[FAIL] Refusing to export MuJoCo sessions into unsafe path '"
                  << out_dir.string() << "' (" << unsafe_reason << ").\n";
        return 20;
    }

    const fs::path marker_path = out_dir / ".z2c_mujoco_export";
    if (fs::exists(out_dir, ec)) {
        if (!fs::is_directory(out_dir, ec)) {
            std::cerr << "[FAIL] Export target '" << out_dir.string() << "' exists and is not a directory.\n";
            return 20;
        }
        const bool is_empty_dir = fs::is_empty(out_dir, ec);
        if (!is_empty_dir) {
            if (!allow_overwrite || !fs::exists(marker_path, ec)) {
                std::cerr << "[FAIL] Refusing to overwrite existing non-empty directory '" << out_dir.string()
                          << "'. Pass --overwrite only on a directory previously created by this tool "
                             "(containing .z2c_mujoco_export), or specify a new empty directory.\n";
                return 20;
            }
            // Remove only known generated artifacts, never arbitrary user files.
            const std::vector<std::string> known_items = {
                "session_mujoco_rubik_cube",
                "session_mujoco_tapered_cup",
                "session_mujoco_asym_housing",
                "mujoco_rubik_cube_gt_mesh.ply",
                "mujoco_tapered_cup_gt_mesh.ply",
                "mujoco_asym_housing_gt_mesh.ply",
                "rubik_cube_tex.png",
                "tapered_cup_tex.png",
                "asym_housing_tex.png",
                "recon_gt_mujoco.json",
            };
            for (const auto& item : known_items) {
                fs::remove_all(out_dir / item, ec);
            }
        }
    }

    fs::create_directories(out_dir, ec);
    if (ec) {
        std::cerr << "[FAIL] Failed to create export directory '" << out_dir.string() << "': " << ec.message() << "\n";
        return 20;
    }
    {
        std::ofstream mfs(marker_path);
        mfs << "z2c_mujoco_export_v1\n";
    }

    auto recordTwoPassSession = [&](const std::string& name,
                                    const CanonicalMesh& cad,
                                    const std::string& tex_path,
                                    const std::vector<double>& p1_azs,
                                    const std::vector<double>& p2_azs,
                                    double p2_roll_deg,
                                    double cam_h,
                                    double cam_d,
                                    fs::path& out_sess_dir,
                                    std::string& out_cad_path,
                                    int& out_p1,
                                    int& out_p2) -> bool {
        out_sess_dir = out_dir / ("session_" + name);
        fs::create_directories(out_sess_dir, ec);
        out_cad_path = (out_dir / (name + "_gt_mesh.ply")).string();
        if (!cad.saveBinaryPly(out_cad_path)) {
            std::cerr << "[FAIL] Failed to write GT CAD " << out_cad_path << "\n";
            return false;
        }

        MuJoCoSimSource sim(640, 480);
        if (!sim.loadTargetMesh(out_cad_path, tex_path) || !sim.open()) {
            std::cerr << "[FAIL] MuJoCoSimSource failed to open for " << name << ": " << sim.lastErrorMessage() << "\n";
            return false;
        }

        SmartKeyframeCollector collector;
        collector.startCapture(1, out_sess_dir.string(), sim.intrinsics());

        auto captureView = [&](double az_deg, double roll_deg) {
            sim.setTargetRotationRpyDeg(roll_deg, 0.0, 0.0);
            sim.setTargetOffsetXY(0.0, 0.0);
            sim.setOcclusionPercent(0.0);
            sim.setCameraOrbitPose(cam_h, cam_d, az_deg, 0.0);

            RgbdFrame f;
            if (!sim.grabFrame(f) || !f.valid()) return;
            const int before = collector.totalSnapped();
            for (int k = 0; k < 8; ++k) {
                collector.processFrame(f);
            }
            if (collector.totalSnapped() == before) {
                collector.requestManualSnap();
                collector.processFrame(f);
            }
        };

        for (double az : p1_azs) {
            captureView(az, 0.0);
        }

        collector.switchPass(2);
        for (double az : p2_azs) {
            captureView(az, p2_roll_deg);
        }

        out_p1 = collector.passCount(1);
        out_p2 = collector.passCount(2);
        sim.close();
        return (out_p1 >= static_cast<int>(p1_azs.size()) - 1 && out_p2 >= static_cast<int>(p2_azs.size()) - 1);
    };

    // Session 1: 6-color Rubik cube (68 x 68 x 68 mm) at 40 deg elevation corner views -> CuboidSolver 6/6 faces
    const std::string box_tex = (out_dir / "rubik_cube_tex.png").string();
    if (!writeSixFaceBoxTexture(box_tex)) {
        std::cerr << "[FAIL] Failed to write Rubik cube texture\n";
        return 21;
    }
    fs::path cube_sess_dir;
    std::string cube_cad_path;
    int cube_p1 = 0, cube_p2 = 0;
    const std::vector<double> cube_p1_azs = {-140.0, -130.0, -50.0, -40.0, 40.0, 50.0, 130.0, 140.0};
    const std::vector<double> cube_p2_azs = {-135.0, -45.0, 45.0, 135.0};
    if (!recordTwoPassSession("mujoco_rubik_cube", buildColorBoxCad(0.068, 0.068, 0.068), box_tex,
                              cube_p1_azs, cube_p2_azs, 180.0, 1.00, 0.27,
                              cube_sess_dir, cube_cad_path, cube_p1, cube_p2)) {
        return 22;
    }

    // Session 2: Matte hollow thin-shell tapered cup (top 78mm, bot 56mm, H 90mm) -> Axisymmetric Thin-Shell Lathe
    const std::string cup_tex = (out_dir / "tapered_cup_tex.png").string();
    if (!writeSolidMatteTexture(cup_tex, cv::Scalar(185, 210, 228))) {
        std::cerr << "[FAIL] Failed to write tapered cup texture\n";
        return 23;
    }
    fs::path cup_sess_dir;
    std::string cup_cad_path;
    int cup_p1 = 0, cup_p2 = 0;
    const std::vector<double> cup_azs = {-135.0, -45.0, 45.0, 135.0};
    if (!recordTwoPassSession("mujoco_tapered_cup", buildHollowTaperedCupCad(0.028, 0.039, 0.090, 0.0026, 64), cup_tex,
                              cup_azs, cup_azs, 180.0, 0.96, 0.28,
                              cup_sess_dir, cup_cad_path, cup_p1, cup_p2)) {
        return 24;
    }

    // Session 3: Textured asymmetric sculpted housing (~92 x 66 x 52 mm) -> General Stage 2-4 TSDF
    const std::string housing_tex = (out_dir / "asym_housing_tex.png").string();
    if (!writeSixFaceCubeTexture(housing_tex)) {
        std::cerr << "[FAIL] Failed to write asymmetric housing texture\n";
        return 25;
    }
    const CanonicalMesh housing_cad = buildAsymmetricSculptedHousingCad();
    const cv::Vec3d housing_ext_mm = (housing_cad.bbox_max - housing_cad.bbox_min) * 1000.0;
    fs::path housing_sess_dir;
    std::string housing_cad_path;
    int housing_p1 = 0, housing_p2 = 0;
    const std::vector<double> housing_azs = {-155.0, -110.0, -65.0, -20.0, 25.0, 70.0, 115.0, 160.0};
    if (!recordTwoPassSession("mujoco_asym_housing", housing_cad, housing_tex,
                              housing_azs, housing_azs, 180.0, 0.98, 0.28,
                              housing_sess_dir, housing_cad_path, housing_p1, housing_p2)) {
        return 26;
    }

    // Write benchmark GT manifest compatible with tools/run_recon_benchmark.py --assert-gates
    const fs::path gt_json = out_dir / "recon_gt_mujoco.json";
    std::ofstream ofs(gt_json);
    ofs << std::fixed << std::setprecision(1)
        << "{\n"
        << "  \"sessions\": [\n"
        << "    {\n"
        << "      \"name\": \"mujoco_rubik_cube\",\n"
        << "      \"session_dir\": \"" << cube_sess_dir.string() << "\",\n"
        << "      \"cad\": \"" << cube_cad_path << "\",\n"
        << "      \"cad_unit\": \"m\",\n"
        << "      \"cad_exact\": true,\n"
        << "      \"measured_extent_mm\": [68.0, 68.0, 68.0],\n"
        << "      \"gate\": {\n"
        << "        \"require_quality_status\": \"complete\",\n"
        << "        \"require_watertight\": true,\n"
        << "        \"max_chamfer_mm\": 2.0,\n"
        << "        \"max_extent_err_mm\": 3.0,\n"
        << "        \"min_fscore_2mm\": 0.80\n"
        << "      }\n"
        << "    },\n"
        << "    {\n"
        << "      \"name\": \"mujoco_tapered_cup\",\n"
        << "      \"session_dir\": \"" << cup_sess_dir.string() << "\",\n"
        << "      \"cad\": \"" << cup_cad_path << "\",\n"
        << "      \"cad_unit\": \"m\",\n"
        << "      \"cad_exact\": true,\n"
        << "      \"measured_extent_mm\": [78.0, 78.0, 90.0],\n"
        << "      \"gate\": {\n"
        << "        \"require_quality_status\": \"complete\",\n"
        << "        \"require_watertight\": true,\n"
        << "        \"max_chamfer_mm\": 2.5,\n"
        << "        \"max_extent_err_mm\": 4.0,\n"
        << "        \"min_fscore_2mm\": 0.70\n"
        << "      }\n"
        << "    },\n"
        << "    {\n"
        << "      \"name\": \"mujoco_asym_housing\",\n"
        << "      \"session_dir\": \"" << housing_sess_dir.string() << "\",\n"
        << "      \"cad\": \"" << housing_cad_path << "\",\n"
        << "      \"cad_unit\": \"m\",\n"
        << "      \"cad_exact\": true,\n"
        << "      \"measured_extent_mm\": [" << housing_ext_mm[0] << ", " << housing_ext_mm[1] << ", " << housing_ext_mm[2] << "],\n"
        << "      \"gate\": {\n"
        << "        \"require_quality_status\": \"complete\",\n"
        << "        \"require_watertight\": true,\n"
        << "        \"max_chamfer_mm\": 2.5,\n"
        << "        \"max_extent_err_mm\": 4.5,\n"
        << "        \"min_fscore_2mm\": 0.70\n"
        << "      }\n"
        << "    }\n"
        << "  ]\n"
        << "}\n";
    ofs.close();

    std::cout << "[PASS] Exported MuJoCo 2-pass scan sessions: rubik_cube(P1=" << cube_p1 << ",P2=" << cube_p2
              << "), tapered_cup(P1=" << cup_p1 << ",P2=" << cup_p2
              << "), asym_housing(P1=" << housing_p1 << ",P2=" << housing_p2
              << ") | manifest=" << gt_json.string() << "\n";
    return 0;
}

#endif // Z2C_HAS_MUJOCO

} // namespace

int main(int argc, char** argv) {
    bool run_gates = true;
    bool allow_overwrite = false;
    std::string export_dir;
    double max_p50_ms = 12.0;
    double max_track_t_mm = 4.0;
    double max_track_r_deg = 2.5;
    if (const char* env_lat = std::getenv("Z2C_MAX_TRACK_P50_MS")) {
        const double v = std::atof(env_lat);
        if (v > 0.5) max_p50_ms = v;
    }
    if (const char* env_t = std::getenv("Z2C_MAX_TRACK_T_MM")) {
        max_track_t_mm = std::atof(env_t);
    }
    if (const char* env_r = std::getenv("Z2C_MAX_TRACK_R_DEG")) {
        max_track_r_deg = std::atof(env_r);
    }

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--assert-gates") {
            run_gates = true;
        } else if (arg == "--export-recon-session" && i + 1 < argc) {
            export_dir = argv[++i];
            run_gates = false;
        } else if (arg == "--overwrite") {
            allow_overwrite = true;
        } else if (arg == "--max-p50-ms" && i + 1 < argc) {
            max_p50_ms = std::atof(argv[++i]);
        } else if (arg == "--max-track-t-mm" && i + 1 < argc) {
            max_track_t_mm = std::atof(argv[++i]);
        } else if (arg == "--max-track-r-deg" && i + 1 < argc) {
            max_track_r_deg = std::atof(argv[++i]);
        } else if (arg == "--help" || arg == "-h") {
            std::cout << "Usage: " << argv[0]
                      << " [--assert-gates] [--max-p50-ms <ms>] [--max-track-t-mm <mm>] [--max-track-r-deg <deg>]"
                      << " [--export-recon-session <dir> [--overwrite]]\n";
            return 0;
        }
    }

#ifdef Z2C_HAS_MUJOCO
    if (!export_dir.empty()) {
        return exportReconSession(export_dir, allow_overwrite);
    }
    if (run_gates) {
        return runPerceptionOcclusionGate(max_p50_ms, max_track_t_mm, max_track_r_deg);
    }
    return 0;
#else
    (void)run_gates;
    (void)allow_overwrite;
    (void)export_dir;
    (void)max_p50_ms;
    (void)max_track_t_mm;
    (void)max_track_r_deg;
    std::cerr << "[SKIP] bench_mujoco_perception built without MuJoCo (Z2C_HAS_MUJOCO=0)\n";
    return 77;
#endif
}
