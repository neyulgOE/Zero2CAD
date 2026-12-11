#include "UniversalPoseEstimator.h"
#include "PoseObservability.h"
#include <opencv2/imgproc.hpp>
#include <opencv2/calib3d.hpp>
#include <filesystem>
#include <iostream>
#include <fstream>
#include <sstream>
#include <iomanip>
#include <cmath>
#include <algorithm>
#include <cstdlib>
#include <random>
#include <thread>
#include <unordered_map>

namespace tmcad {

namespace {
constexpr double kPi = 3.14159265358979323846;

bool fileExists(const std::string& p) {
    return !p.empty() && std::filesystem::exists(p) && std::filesystem::is_regular_file(p);
}

std::string extractStem(const std::string& p) {
    return std::filesystem::path(p).stem().string();
}

void computeVisibleCadSubset(const cv::Matx33d& R,
                             const cv::Vec3d& t,
                             const std::vector<cv::Vec3f>& mesh_pts,
                             const std::vector<cv::Vec3f>& mesh_normals,
                             double fx,
                             double fy,
                             double cx,
                             double cy,
                             int img_w,
                             int img_h,
                             size_t mesh_stride,
                             std::vector<cv::Vec3d>& out_pts,
                             std::vector<cv::Vec3d>& out_norms,
                             double cad_diag_m = 0.20)
{
    out_pts.clear();
    out_norms.clear();
    if (mesh_pts.empty()) return;
    mesh_stride = std::max<size_t>(1, mesh_stride);

    struct CandPt {
        size_t idx;
        double u;
        double v;
        float z;
    };
    std::vector<CandPt> cands;
    cands.reserve(mesh_pts.size() / mesh_stride + 1);

    double u_min = 1e9, u_max = -1e9, v_min = 1e9, v_max = -1e9;
    for (size_t i = 0; i < mesh_pts.size(); i += mesh_stride) {
        cv::Vec3d p_cam = R * cv::Vec3d(mesh_pts[i]) + t;
        if (p_cam[2] <= 0.05) continue;

        double u = p_cam[0] * fx / p_cam[2] + cx;
        double v = p_cam[1] * fy / p_cam[2] + cy;
        if (u >= -32.0 && u < img_w + 32.0 && v >= -32.0 && v < img_h + 32.0) {
            if (u < u_min) u_min = u;
            if (u > u_max) u_max = u;
            if (v < v_min) v_min = v;
            if (v > v_max) v_max = v;
            cands.push_back(CandPt{i, u, v, static_cast<float>(p_cam[2])});
        }
    }
    if (cands.empty()) return;

    // Lưới Z-buffer cục bộ tự thích nghi mật độ điểm (đảm bảo ~3-4 điểm/ô để mặt lưng không lọt qua pinhole
    // ở mọi mức stride, và bất biến hoàn toàn với chiều pháp tuyến/winding của CAD hở/lắp ghép)
    const int kGrid = std::clamp(static_cast<int>(std::sqrt(static_cast<double>(cands.size()) * 0.45)), 12, 40);
    std::vector<float> z_buf(kGrid * kGrid, 1e6f);
    const double u_span = std::max(1.0, u_max - u_min);
    const double v_span = std::max(1.0, v_max - v_min);
    const double inv_u = static_cast<double>(kGrid - 1) / u_span;
    const double inv_v = static_cast<double>(kGrid - 1) / v_span;

    for (const auto& c : cands) {
        const int gx = std::clamp(static_cast<int>((c.u - u_min) * inv_u), 0, kGrid - 1);
        const int gy = std::clamp(static_cast<int>((c.v - v_min) * inv_v), 0, kGrid - 1);
        float& cell_z = z_buf[gy * kGrid + gx];
        if (c.z < cell_z) cell_z = c.z;
    }

    const float z_tol = static_cast<float>(std::max(0.006, 0.035 * std::max(0.05, cad_diag_m)));
    out_pts.reserve(cands.size());
    out_norms.reserve(cands.size());
    for (const auto& c : cands) {
        const int gx = std::clamp(static_cast<int>((c.u - u_min) * inv_u), 0, kGrid - 1);
        const int gy = std::clamp(static_cast<int>((c.v - v_min) * inv_v), 0, kGrid - 1);
        if (c.z <= z_buf[gy * kGrid + gx] + z_tol) {
            const cv::Vec3d p_cad(mesh_pts[c.idx]);
            cv::Vec3d n_cad(mesh_normals[c.idx]);
            // Chuẩn hóa hướng pháp tuyến mặt trước đã lọc Z-buffer về phía camera (1 lần duy nhất):
            // xử lý sạch file STL bị ngược winding mà vẫn giữ đúng dấu cos_ang giữa mép trái/phải.
            const cv::Vec3d p_cam = R * p_cad + t;
            const cv::Vec3d n_cam = R * n_cad;
            if (n_cam.dot(p_cam) > 0.0) n_cad = -n_cad;
            out_pts.emplace_back(p_cad);
            out_norms.emplace_back(n_cad);
        }
    }
}

// Tính tỷ lệ phủ Depth hợp lệ bên trong hình chiếu CAD nhìn thấy (eta_depth trong [0, 1])
// Dùng cho Adaptive Depth-Quality Gate: eta >= 0.65 => Depth sạch (khóa nhánh 2D RGB Canny)
double computeProjectedDepthCoverage(const cv::Matx33d& R,
                                     const cv::Vec3d& t,
                                     const std::vector<cv::Vec3f>& mesh_pts,
                                     const std::vector<cv::Vec3f>& mesh_normals,
                                     const cv::Mat& depth_z16,
                                     double fx, double fy, double cx, double cy,
                                     double depth_scale,
                                     double cad_diag_m)
{
    if (mesh_pts.empty() || depth_z16.empty() || depth_z16.type() != CV_16UC1) return 0.0;
    std::vector<cv::Vec3d> vis_pts, vis_norms;
    const size_t stride = std::max<size_t>(1, mesh_pts.size() / 1600);
    computeVisibleCadSubset(R, t, mesh_pts, mesh_normals, fx, fy, cx, cy,
                            depth_z16.cols, depth_z16.rows, stride, vis_pts, vis_norms, cad_diag_m);
    if (vis_pts.size() < 16) return 0.0;

    const double d_scale = (depth_scale > 1e-6) ? depth_scale : 0.001;
    const double z_near_tol = std::max(0.04, 0.25 * std::max(0.05, cad_diag_m));
    int total_proj = 0;
    int valid_near = 0;
    for (const auto& vp : vis_pts) {
        const cv::Vec3d p_cam = R * vp + t;
        if (p_cam[2] <= 0.10) continue;
        const int u = static_cast<int>(std::round(fx * p_cam[0] / p_cam[2] + cx));
        const int v = static_cast<int>(std::round(fy * p_cam[1] / p_cam[2] + cy));
        if (u < 0 || u >= depth_z16.cols || v < 0 || v >= depth_z16.rows) continue;
        ++total_proj;
        const uint16_t raw_d = depth_z16.at<uint16_t>(v, u);
        if (raw_d > 0) {
            const double z_obs = static_cast<double>(raw_d) * d_scale;
            if (std::abs(z_obs - p_cam[2]) <= z_near_tol) {
                ++valid_near;
            }
        }
    }
    return (total_proj >= 12) ? (static_cast<double>(valid_near) / static_cast<double>(total_proj)) : 0.0;
}

// DEPTH FREE-SPACE CARVING (Zero-Custom, bất biến với dạng hình học/winding của mọi CAD):
// Tia camera đi qua pixel (u,v) đo được độ sâu z_obs. Nếu một điểm vật liệu CAD bất kỳ (kể cả bị che) nằm ở z_cad
// mà z_obs > z_cad + tol thì tia đã xuyên qua chỗ CAD khẳng định có vật chất => mâu thuẫn không gian trống.
// - Quai/chi tiết CAD chĩa sai hướng ra vùng nền trống => bị phạt nặng.
// - Quai CAD xoay ra sau thân (bị che, z_cad > z_obs) => không bị phạt (đúng vật lý che khuất).
// - Pixel mất Depth (raw == 0) => không biết => bỏ qua (không phạt oan khi quai mất Depth).
// Lấy min-depth trong cửa sổ 3x3 để miễn nhiễm với flying-pixels ở biên silhouette.
double computeFreeSpaceViolation(const cv::Matx33d& R,
                                 const cv::Vec3d& t,
                                 const std::vector<cv::Vec3f>& mesh_pts,
                                 const cv::Mat& depth_z16,
                                 double fx, double fy, double cx, double cy,
                                 double depth_scale,
                                 double cad_diag_m,
                                 size_t max_samples = 700)
{
    if (mesh_pts.empty() || depth_z16.empty() || depth_z16.type() != CV_16UC1) return 0.0;
    const double d_scale = (depth_scale > 1e-6) ? depth_scale : 0.001;
    const double tol = std::clamp(0.08 * cad_diag_m, 0.010, 0.025);
    const int w = depth_z16.cols, h = depth_z16.rows;
    const size_t step = std::max<size_t>(1, mesh_pts.size() / std::max<size_t>(64, max_samples));
    int known = 0, viol = 0;
    for (size_t i = 0; i < mesh_pts.size(); i += step) {
        const cv::Vec3d pc = R * cv::Vec3d(mesh_pts[i]) + t;
        if (pc[2] <= 0.08) continue;
        const int u = static_cast<int>(std::round(fx * pc[0] / pc[2] + cx));
        const int v = static_cast<int>(std::round(fy * pc[1] / pc[2] + cy));
        if (u < 1 || u >= w - 1 || v < 1 || v >= h - 1) continue;
        uint16_t min_raw = 0xFFFF;
        for (int dv = -1; dv <= 1; ++dv) {
            const uint16_t* row = depth_z16.ptr<uint16_t>(v + dv);
            for (int du = -1; du <= 1; ++du) {
                const uint16_t r = row[u + du];
                if (r > 0 && r < min_raw) min_raw = r;
            }
        }
        if (min_raw == 0xFFFF) continue;
        ++known;
        const double z_obs = static_cast<double>(min_raw) * d_scale;
        if (z_obs > pc[2] + tol) ++viol;
    }
    return (known >= 24) ? (static_cast<double>(viol) / static_cast<double>(known)) : 0.0;
}
// Trọng số phạt Free-Space trong xếp hạng giả thuyết toàn cục (đúng: fs≈0; lật/sai: fs≈0.03–0.3)
constexpr double kFreeSpaceWeight = 0.5;

struct RgbEdgeMaps {
    cv::Mat dt_all;
    cv::Mat grad_x;
    cv::Mat grad_y;
    cv::Mat grad_mag;
    cv::Mat dt_outside_mask;
    std::vector<cv::Point> fg_sample_pts;
    cv::Rect fg_mask_bbox;
    bool empty() const { return dt_all.empty() || grad_x.empty() || grad_y.empty(); }
};

void expandMaskWithColorConnectedness(cv::Mat& fg_mask_2d, const cv::Mat& rgb)
{
    if (fg_mask_2d.empty() || rgb.empty() || fg_mask_2d.size() != rgb.size() ||
        fg_mask_2d.type() != CV_8UC1 || rgb.type() != CV_8UC3) {
        return;
    }
    const int orig_area = cv::countNonZero(fg_mask_2d);
    if (orig_area < 150) return;

    const cv::Rect mb = cv::boundingRect(fg_mask_2d);
    if (mb.width < 12 || mb.height < 12) return;

    cv::Mat eroded;
    cv::erode(fg_mask_2d, eroded, cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(15, 15)));
    cv::Mat ring_mask = fg_mask_2d - eroded;
    if (cv::countNonZero(ring_mask) < 30) ring_mask = fg_mask_2d;

    std::vector<int> bs, gs, rs;
    bs.reserve(512); gs.reserve(512); rs.reserve(512);
    for (int v = mb.y; v < mb.y + mb.height; v += 2) {
        const uint8_t* mrow = ring_mask.ptr<uint8_t>(v);
        const cv::Vec3b* crow = rgb.ptr<cv::Vec3b>(v);
        for (int u = mb.x; u < mb.x + mb.width; u += 2) {
            if (mrow[u] > 0) {
                bs.push_back(crow[u][0]);
                gs.push_back(crow[u][1]);
                rs.push_back(crow[u][2]);
            }
        }
    }
    if (bs.size() < 16) return;
    std::nth_element(bs.begin(), bs.begin() + bs.size() / 2, bs.end());
    std::nth_element(gs.begin(), gs.begin() + gs.size() / 2, gs.end());
    std::nth_element(rs.begin(), rs.begin() + rs.size() / 2, rs.end());
    const int b_med = bs[bs.size() / 2];
    const int g_med = gs[gs.size() / 2];
    const int r_med = rs[rs.size() / 2];
    const int bg_med = b_med - g_med;
    const int rg_med = r_med - g_med;

    const int pad = std::clamp(static_cast<int>(std::round(0.45 * std::max(mb.width, mb.height))), 16, 72);
    const int x0 = std::max(0, mb.x - pad);
    const int y0 = std::max(0, mb.y - pad);
    const int x1 = std::min(rgb.cols, mb.x + mb.width + pad);
    const int y1 = std::min(rgb.rows, mb.y + mb.height + pad);
    const cv::Rect roi(x0, y0, x1 - x0, y1 - y0);

    cv::Mat cand_roi = cv::Mat::zeros(roi.size(), CV_8UC1);
    for (int v = y0; v < y1; ++v) {
        const uint8_t* frow = fg_mask_2d.ptr<uint8_t>(v);
        const cv::Vec3b* crow = rgb.ptr<cv::Vec3b>(v);
        uint8_t* orow = cand_roi.ptr<uint8_t>(v - y0);
        for (int u = x0; u < x1; ++u) {
            if (frow[u] > 0) {
                orow[u - x0] = 255;
                continue;
            }
            const int db = static_cast<int>(crow[u][0]) - b_med;
            const int dg = static_cast<int>(crow[u][1]) - g_med;
            const int dr = static_cast<int>(crow[u][2]) - r_med;
            const int dist_sq = db * db + dg * dg + dr * dr;
            const int d_chrom = std::abs(( static_cast<int>(crow[u][0]) - static_cast<int>(crow[u][1])) - bg_med)
                              + std::abs(( static_cast<int>(crow[u][2]) - static_cast<int>(crow[u][1])) - rg_med);
            if (dist_sq <= 36 * 36 && d_chrom <= 24) {
                orow[u - x0] = 255;
            }
        }
    }

    cv::morphologyEx(cand_roi, cand_roi, cv::MORPH_CLOSE,
                     cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(5, 5)));

    cv::Mat labels;
    const int n_labels = cv::connectedComponents(cand_roi, labels, 8, CV_32S);
    if (n_labels <= 1) return;

    std::vector<uint8_t> keep_label(n_labels, 0);
    for (int v = mb.y; v < mb.y + mb.height; v += 2) {
        const uint8_t* frow = fg_mask_2d.ptr<uint8_t>(v);
        const int* lrow = labels.ptr<int>(v - y0);
        for (int u = mb.x; u < mb.x + mb.width; u += 2) {
            if (frow[u] > 0 && lrow[u - x0] > 0) {
                keep_label[lrow[u - x0]] = 1;
            }
        }
    }

    cv::Mat expanded_roi = fg_mask_2d(roi).clone();
    int added = 0;
    for (int r = 0; r < roi.height; ++r) {
        const int* lrow = labels.ptr<int>(r);
        uint8_t* erow = expanded_roi.ptr<uint8_t>(r);
        for (int c = 0; c < roi.width; ++c) {
            if (erow[c] == 0 && lrow[c] > 0 && keep_label[lrow[c]]) {
                erow[c] = 255;
                ++added;
            }
        }
    }

    if (added >= 20 && added <= static_cast<int>(0.48 * orig_area)) {
        expanded_roi.copyTo(fg_mask_2d(roi));
    }
}

RgbEdgeMaps buildRgbCannyDistanceTransform(const cv::Mat& rgb,
                                           const cv::Mat& fg_mask_2d = cv::Mat(),
                                           bool is_observed_fg_mask = true,
                                           const cv::Mat& depth_z16 = cv::Mat(),
                                           double depth_scale = 0.001,
                                           double z_fg_m = -1.0,
                                           double cad_diag_m = 0.20)
{
    RgbEdgeMaps maps;
    if (rgb.empty()) return maps;
    cv::Mat gray, edges, gx, gy;
    if (rgb.channels() == 3) {
        cv::cvtColor(rgb, gray, cv::COLOR_BGR2GRAY);
    } else {
        gray = rgb;
    }
    cv::GaussianBlur(gray, gray, cv::Size(3, 3), 0.8);
    cv::Canny(gray, edges, 45, 130);
    // Background-Depth-Gated Canny: suppress background edges (e.g. monitor text behind foreground object)
    // while preserving a 4px halo around depth == 0 holes for glossy/translucent object boundaries.
    if (z_fg_m > 0.05 && !depth_z16.empty() && depth_z16.size() == edges.size() && depth_z16.type() == CV_16UC1) {
        const double z_bg_thresh_m = z_fg_m + std::max(0.08, 0.45 * cad_diag_m);
        const double safe_scale = (depth_scale > 1e-6) ? depth_scale : 0.001;
        const uint16_t z_bg_raw = static_cast<uint16_t>(std::min(65534.0, std::round(z_bg_thresh_m / safe_scale)));
        cv::Mat zero_near;
        cv::dilate(depth_z16 == 0, zero_near, cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(9, 9)));
        for (int v = 0; v < edges.rows; ++v) {
            uint8_t* erow = edges.ptr<uint8_t>(v);
            const uint16_t* drow = depth_z16.ptr<uint16_t>(v);
            const uint8_t* zrow = zero_near.ptr<uint8_t>(v);
            for (int u = 0; u < edges.cols; ++u) {
                if (erow[u] > 0 && drow[u] > z_bg_raw && zrow[u] == 0) {
                    erow[u] = 0;
                }
            }
        }
    }
    if (!fg_mask_2d.empty() && fg_mask_2d.size() == edges.size() && fg_mask_2d.type() == CV_8UC1) {
        const int dil_sz = 19;
        cv::Mat mask_dil;
        cv::dilate(fg_mask_2d, mask_dil, cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(dil_sz, dil_sz)));
        cv::bitwise_and(edges, mask_dil, edges);
        if (is_observed_fg_mask) {
            maps.fg_mask_bbox = cv::boundingRect(fg_mask_2d);
            cv::Mat mask_allow;
            cv::dilate(fg_mask_2d, mask_allow, cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(7, 7)));
            cv::Mat inv_fg = (mask_allow == 0);
            cv::distanceTransform(inv_fg, maps.dt_outside_mask, cv::DIST_L2, 3);
            cv::Mat fg_grad;
            cv::morphologyEx(fg_mask_2d, fg_grad, cv::MORPH_GRADIENT,
                             cv::getStructuringElement(cv::MORPH_RECT, cv::Size(3, 3)));
            std::vector<cv::Point> all_fg;
            cv::findNonZero(fg_grad, all_fg);
            if (all_fg.size() < 16) cv::findNonZero(fg_mask_2d, all_fg);
            if (!all_fg.empty()) {
                const size_t step_fg = std::max<size_t>(1, all_fg.size() / 160);
                maps.fg_sample_pts.reserve(all_fg.size() / step_fg + 1);
                for (size_t i = 0; i < all_fg.size(); i += step_fg) {
                    maps.fg_sample_pts.push_back(all_fg[i]);
                }
            }
        }
    }
    cv::Sobel(gray, maps.grad_x, CV_32F, 1, 0, 3);
    cv::Sobel(gray, maps.grad_y, CV_32F, 0, 1, 3);
    cv::magnitude(maps.grad_x, maps.grad_y, maps.grad_mag);

    cv::Mat inv_edges;
    cv::bitwise_not(edges, inv_edges);
    cv::distanceTransform(inv_edges, maps.dt_all, cv::DIST_L2, 3);
    return maps;
}

double computeRgbSilhouetteChamferCost(const cv::Matx33d& R,
                                       const cv::Vec3d& t,
                                       const std::vector<cv::Vec3f>& mesh_pts,
                                       const std::vector<cv::Vec3f>& mesh_normals,
                                       const RgbEdgeMaps& edge_maps,
                                       double fx, double fy, double cx, double cy,
                                       bool include_mask_coverage = false)
{
    if (mesh_pts.empty() || edge_maps.empty()) return 50.0;

    const int w = edge_maps.dt_all.cols;
    const int h = edge_maps.dt_all.rows;
    const bool has_normals = (mesh_normals.size() == mesh_pts.size());
    const bool has_out_dt = (include_mask_coverage && !edge_maps.dt_outside_mask.empty() &&
                             edge_maps.dt_outside_mask.cols == w &&
                             edge_maps.dt_outside_mask.rows == h);

    struct ProjSample {
        double u;
        double v;
        double nx;
        double ny;
    };
    const size_t step = std::max<size_t>(1, mesh_pts.size() / 600);
    std::vector<ProjSample> proj_pts;
    proj_pts.reserve(mesh_pts.size() / step + 1);

    int min_v = 100000, max_v = -100000;
    int min_u_all = 100000, max_u_all = -100000;
    double mu_u = 0.0, mu_v = 0.0;
    double sum_out_mask = 0.0;

    for (size_t i = 0; i < mesh_pts.size(); i += step) {
        const cv::Vec3d pc = R * cv::Vec3d(mesh_pts[i]) + t;
        if (pc[2] <= 0.12) continue;
        const double uf = fx * pc[0] / pc[2] + cx;
        const double vf = fy * pc[1] / pc[2] + cy;
        const int u = static_cast<int>(std::round(uf));
        const int v = static_cast<int>(std::round(vf));
        if (u < 2 || u >= w - 2 || v < 2 || v >= h - 2) return 50.0;

        double nx = 0.0, ny = 0.0;
        if (has_normals) {
            const cv::Vec3d nc = R * cv::Vec3d(mesh_normals[i]);
            const double nn = std::hypot(nc[0], nc[1]);
            if (nn > 1e-4) {
                nx = nc[0] / nn;
                ny = nc[1] / nn;
            }
        }
        proj_pts.push_back({uf, vf, nx, ny});
        mu_u += uf;
        mu_v += vf;
        if (has_out_dt) {
            const float d_out = edge_maps.dt_outside_mask.at<float>(v, u);
            if (d_out > 2.0f) sum_out_mask += static_cast<double>(std::min(25.0f, d_out - 2.0f));
        }
        if (v < min_v) min_v = v;
        if (v > max_v) max_v = v;
        if (u < min_u_all) min_u_all = u;
        if (u > max_u_all) max_u_all = u;
    }

    if (proj_pts.size() < 20 || max_v - min_v < 12 || max_u_all - min_u_all < 10) return 50.0;
    mu_u /= static_cast<double>(proj_pts.size());
    mu_v /= static_cast<double>(proj_pts.size());

    // Chia 32 quạt góc cực quanh tâm hình chiếu (mu_u, mu_v) để lấy đúng viền bao ngoài 2D
    constexpr int kAngularBins = 32;
    double best_r[kAngularBins];
    int best_u[kAngularBins], best_v[kAngularBins];
    double best_nx[kAngularBins], best_ny[kAngularBins];
    for (int b = 0; b < kAngularBins; ++b) {
        best_r[b] = -1.0;
        best_u[b] = best_v[b] = -1;
        best_nx[b] = best_ny[b] = 0.0;
    }

    constexpr double kTwoPi = 2.0 * kPi;
    for (const auto& pt : proj_pts) {
        const double du = pt.u - mu_u;
        const double dv = pt.v - mu_v;
        const double r = std::hypot(du, dv);
        if (r < 2.0) continue;
        const double ang = std::atan2(dv, du) + kPi;
        int b = static_cast<int>(ang * (kAngularBins / kTwoPi));
        if (b >= kAngularBins) b = kAngularBins - 1;
        if (b < 0) b = 0;
        if (r > best_r[b]) {
            best_r[b] = r;
            best_u[b] = std::clamp(static_cast<int>(std::round(pt.u)), 2, w - 3);
            best_v[b] = std::clamp(static_cast<int>(std::round(pt.v)), 2, h - 3);
            if (std::hypot(pt.nx, pt.ny) > 0.5) {
                best_nx[b] = pt.nx;
                best_ny[b] = pt.ny;
            } else {
                best_nx[b] = du / r;
                best_ny[b] = dv / r;
            }
        }
    }

    constexpr double kTukeyC = 10.0;
    double sum_left = 0.0, w_left = 0.0;
    double sum_right = 0.0, w_right = 0.0;
    int valid_bins = 0;

    for (int b = 0; b < kAngularBins; ++b) {
        if (best_r[b] < 0.0) continue;
        const int u = best_u[b];
        const int v = best_v[b];
        const float d_canny = std::min(30.0f, edge_maps.dt_all.at<float>(v, u));
        const float gx = edge_maps.grad_x.at<float>(v, u);
        const float gy = edge_maps.grad_y.at<float>(v, u);
        const float gmag = edge_maps.grad_mag.at<float>(v, u);

        double cos_align = 0.0;
        if (gmag > 8.0f) {
            cos_align = std::min(1.0, std::abs(gx * best_nx[b] + gy * best_ny[b]) / static_cast<double>(gmag));
        }
        const double raw_res = static_cast<double>(d_canny) + 3.0 * (1.0 - cos_align);
        const double r_norm = std::min(1.0, raw_res / kTukeyC);
        const double w_tk = std::max(0.12, (1.0 - r_norm * r_norm) * (1.0 - r_norm * r_norm));
        const double robust_cost = std::min(raw_res, kTukeyC);

        if (u < mu_u) {
            sum_left += w_tk * robust_cost;
            w_left += w_tk;
        } else {
            sum_right += w_tk * robust_cost;
            w_right += w_tk;
        }
        ++valid_bins;
    }

    if (valid_bins < 8 || w_left < 0.5 || w_right < 0.5) return 50.0;

    const double mean_left = sum_left / w_left;
    const double mean_right = sum_right / w_right;
    const double mean_all = (sum_left + sum_right) / (w_left + w_right);
    const double bilat_max = std::max(mean_left, mean_right);
    double base_chamfer = 0.55 * mean_all + 0.45 * bilat_max;

    if (include_mask_coverage) {
        if (has_out_dt && !proj_pts.empty()) {
            base_chamfer += 0.45 * (sum_out_mask / static_cast<double>(proj_pts.size()));
        }
        if (!edge_maps.fg_sample_pts.empty()) {
            double sum_uncov = 0.0;
            for (const auto& fp : edge_maps.fg_sample_pts) {
                const double du = static_cast<double>(fp.x) - mu_u;
                const double dv = static_cast<double>(fp.y) - mu_v;
                const double r_fp = std::hypot(du, dv);
                const double ang = std::atan2(dv, du) + kPi;
                int b = static_cast<int>(ang * (kAngularBins / kTwoPi));
                if (b >= kAngularBins) b = kAngularBins - 1;
                if (b < 0) b = 0;
                const double d_tot = (best_r[b] > 0.0) ? std::max(0.0, r_fp - best_r[b]) : 8.0;
                if (d_tot > 2.5) {
                    sum_uncov += std::min(25.0, d_tot - 2.5);
                }
            }
            base_chamfer += 0.45 * (sum_uncov / static_cast<double>(edge_maps.fg_sample_pts.size()));
        }
    }
    return base_chamfer;
}

bool projectCadBounds2D(const cv::Matx33d& R,
                        const cv::Vec3d& t,
                        const cv::Vec3d& cad_min,
                        const cv::Vec3d& cad_max,
                        double fx, double fy, double cx, double cy,
                        int& out_u_min, int& out_u_max,
                        int& out_v_top, int& out_v_bot)
{
    if (t[2] <= 0.10) return false;
    double u0 = 1e9, u1 = -1e9, v0 = 1e9, v1 = -1e9;
    int valid = 0;
    for (int ix = 0; ix < 2; ++ix) {
        for (int iy = 0; iy < 2; ++iy) {
            for (int iz = 0; iz < 2; ++iz) {
                const cv::Vec3d corner(
                    ix ? cad_max[0] : cad_min[0],
                    iy ? cad_max[1] : cad_min[1],
                    iz ? cad_max[2] : cad_min[2]);
                const cv::Vec3d pc = R * corner + t;
                if (pc[2] <= 0.08) continue;
                const double u = fx * pc[0] / pc[2] + cx;
                const double v = fy * pc[1] / pc[2] + cy;
                u0 = std::min(u0, u);
                u1 = std::max(u1, u);
                v0 = std::min(v0, v);
                v1 = std::max(v1, v);
                ++valid;
            }
        }
    }
    if (valid < 4) return false;
    out_u_min = static_cast<int>(std::floor(u0));
    out_u_max = static_cast<int>(std::ceil(u1));
    out_v_top = static_cast<int>(std::floor(v0));
    out_v_bot = static_cast<int>(std::ceil(v1));
    return true;
}

// Tự động suy luận độ sâu Z thực tế của vật thể tại vùng ảnh (u_min..u_max, v_top..v_bot)
// từ các điểm Depth tiền cảnh còn sống ở nắp/viền/đế và giao tuyến mặt phẳng đỡ (Zero Hardcoded Depth).
double estimateLocalForegroundDepth(const cv::Mat& depth_z16,
                                    int u_min, int u_max,
                                    int v_top, int v_bot,
                                    const cv::Vec4d& floor_plane,
                                    bool has_floor,
                                    double fx, double fy, double cx, double cy,
                                    double fallback_z,
                                    double max_z)
{
    std::vector<double> valid_zs;
    valid_zs.reserve(128);

    if (!depth_z16.empty() && depth_z16.type() == CV_16UC1) {
        const int w = depth_z16.cols;
        const int h = depth_z16.rows;
        const int u0 = std::clamp(u_min - 6, 0, w - 1);
        const int u1 = std::clamp(u_max + 6, 0, w - 1);
        const int v0 = std::clamp(v_top - 4, 0, h - 1);
        const int v1 = std::clamp(v_bot + 2, 0, h - 1);

        const int step_v = std::max(1, (v1 - v0) / 16);
        const int step_u = std::max(1, (u1 - u0) / 12);

        for (int v = v0; v <= v1; v += step_v) {
            const uint16_t* row = depth_z16.ptr<uint16_t>(v);
            for (int u = u0; u <= u1; u += step_u) {
                if (row[u] > 150) { // Điểm có tín hiệu cảm biến (> 0.15m)
                    const double z_m = static_cast<double>(row[u]) * 0.001;
                    if (z_m <= max_z) {
                        valid_zs.push_back(z_m);
                    }
                }
            }
        }
    }

    // Nếu phát hiện mặt phẳng đỡ (bàn/sàn), tính thêm độ sâu giao tuyến tia nhìn tại đáy vật thể (v_bot)
    double z_plane = -1.0;
    if (has_floor && std::abs(floor_plane[1]) > 0.25) {
        const double u_mid = 0.5 * (u_min + u_max);
        const double ray_x = (u_mid - cx) / fx;
        const double ray_y = (static_cast<double>(v_bot) - cy) / fy;
        const double denom = floor_plane[0] * ray_x + floor_plane[1] * ray_y + floor_plane[2];
        if (std::abs(denom) > 1e-4) {
            const double zp = -floor_plane[3] / denom;
            if (zp > 0.15 && zp <= max_z) {
                z_plane = zp;
            }
        }
    }

    if (!valid_zs.empty()) {
        std::sort(valid_zs.begin(), valid_zs.end());
        // Lấy phân vị thứ 30 của các điểm trong vùng vật thể để tránh vài pixel tay/bàn phía trước kéo Z tụt về gần.
        const double z_fg = valid_zs[(valid_zs.size() * 3) / 10];
        if (z_plane > 0.15 && std::abs(z_fg - z_plane) <= 0.12) {
            return 0.65 * z_fg + 0.35 * z_plane;
        }
        return z_fg;
    }

    return (z_plane > 0.15) ? z_plane : fallback_z;
}

double computeProjectedZeroDepthFraction(const cv::Matx33d& R,
                                         const cv::Vec3d& t,
                                         const cv::Vec3d& cad_min,
                                         const cv::Vec3d& cad_max,
                                         const cv::Mat& depth_z16,
                                         double fx, double fy, double cx, double cy)
{
    if (depth_z16.empty() || depth_z16.type() != CV_16UC1) return 0.0;
    int u_min = 0, u_max = 0, v_top = 0, v_bot = 0;
    if (!projectCadBounds2D(R, t, cad_min, cad_max, fx, fy, cx, cy, u_min, u_max, v_top, v_bot)) {
        return 0.0;
    }
    const int w = depth_z16.cols;
    const int h = depth_z16.rows;
    const int bw = u_max - u_min;
    const int bh = v_bot - v_top;
    if (bw < 16 || bh < 16) return 0.0;

    const int u0 = std::clamp(u_min + bw / 5, 0, w - 1);
    const int u1 = std::clamp(u_max - bw / 5, 0, w - 1);
    const int v0 = std::clamp(v_top + bh / 5, 0, h - 1);
    const int v1 = std::clamp(v_bot - bh / 5, 0, h - 1);
    int zero_cnt = 0, tot_cnt = 0;
    const int step_v = std::max(1, (v1 - v0) / 14);
    const int step_u = std::max(1, (u1 - u0) / 10);
    for (int v = v0; v <= v1; v += step_v) {
        const uint16_t* row = depth_z16.ptr<uint16_t>(v);
        for (int u = u0; u <= u1; u += step_u) {
            ++tot_cnt;
            if (row[u] == 0) ++zero_cnt;
        }
    }
    return (tot_cnt > 0) ? (static_cast<double>(zero_cnt) / tot_cnt) : 0.0;
}

cv::Vec3d computeVisibleSurfaceCentroid(const cv::Matx33d& R,
                                        const cv::Vec3d& view_ray,
                                        const std::vector<cv::Vec3f>& mesh_pts,
                                        const std::vector<cv::Vec3f>& mesh_normals,
                                        const cv::Vec3d& fallback_mid)
{
    if (mesh_pts.empty() || mesh_normals.size() != mesh_pts.size()) return fallback_mid;
    const size_t step = std::max<size_t>(1, mesh_pts.size() / 400);
    cv::Vec3d sum_vis(0.0, 0.0, 0.0);
    int cnt = 0;
    for (size_t i = 0; i < mesh_pts.size(); i += step) {
        const cv::Vec3d n_cam = R * cv::Vec3d(mesh_normals[i]);
        if (n_cam.dot(view_ray) < -0.05) {
            sum_vis += cv::Vec3d(mesh_pts[i]);
            ++cnt;
        }
    }
    return (cnt >= 8) ? (sum_vis * (1.0 / static_cast<double>(cnt))) : fallback_mid;
}

double refineTranslationOnRgbSilhouette(cv::Matx33d& R,
                                        cv::Vec3d& t,
                                        const cv::Vec3d& cluster_centroid,
                                        const cv::Vec3d& cad_min,
                                        const cv::Vec3d& cad_max,
                                        const cv::Vec4d& floor_plane,
                                        bool has_floor,
                                        const std::vector<cv::Vec3f>& mesh_pts,
                                        const std::vector<cv::Vec3f>& mesh_normals,
                                        const RgbEdgeMaps& edge_maps,
                                        const cv::Mat& depth_z16,
                                        double fx, double fy, double cx, double cy,
                                        double max_z,
                                        bool is_tracking_warm_start = false)
{
    double best_cost = computeRgbSilhouetteChamferCost(R, t, mesh_pts, mesh_normals, edge_maps, fx, fy, cx, cy);
    if (edge_maps.empty() || mesh_pts.empty()) return best_cost;

    // Tạo thêm ứng viên R_up / R_up_flip (vật thể đứng thẳng trên mặt bàn dọc theo pháp tuyến sàn/bàn)
    // để khôi phục hướng đứng khi thân vật thể bị đen Depth chỉ còn điểm ở chân đế làm ICP bị đổ ngang.
    cv::Vec3d up_cam(0.0, -1.0, 0.0);
    const cv::Vec3d fn(floor_plane[0], floor_plane[1], floor_plane[2]);
    if (has_floor && cv::norm(fn) > 1e-6) {
        up_cam = fn * (1.0 / cv::norm(fn));
        if (up_cam[1] > 0.0) up_cam = -up_cam;
    }

    const cv::Vec3d span = cad_max - cad_min;
    int long_ax = 2;
    if (span[0] >= span[1] && span[0] >= span[2]) long_ax = 0;
    else if (span[1] >= span[0] && span[1] >= span[2]) long_ax = 1;
    int vert_ax = long_ax;
    double best_up_dot = -1.0;
    for (int a = 0; a < 3; ++a) {
        const cv::Vec3d col_a(R(0, a), R(1, a), R(2, a));
        const double d = std::abs(col_a.dot(up_cam));
        if (d > best_up_dot) {
            best_up_dot = d;
            if (d > 0.72) vert_ax = a;
        }
    }
    const int ax1 = (vert_ax + 1) % 3;
    const int ax2 = (vert_ax + 2) % 3;
    const int ax_wide = (span[ax1] >= span[ax2]) ? ax1 : ax2;
    const int ax_thin = (ax_wide == ax1) ? ax2 : ax1;
    // Không phạt cứng hướng úp ngược (R(1, vert_ax) > 0.35) với vật 6DoF tự do.

    const cv::Vec3d cad_mid = 0.5 * (cad_min + cad_max);
    const cv::Vec3d center_pose = R * cad_mid + t;
    const cv::Vec3d view_ray = (center_pose[2] > 0.10)
        ? (center_pose * (1.0 / std::max(1e-6, cv::norm(center_pose))))
        : cv::Vec3d(0.0, 0.0, 1.0);
    cv::Vec3d s1 = view_ray.cross(up_cam);
    if (cv::norm(s1) < 1e-4) s1 = cv::Vec3d(1.0, 0.0, 0.0);
    if (s1[0] < 0.0) s1 = -s1;
    s1 *= (1.0 / std::max(1e-9, cv::norm(s1)));
    cv::Vec3d s2 = up_cam.cross(s1);
    s2 *= (1.0 / std::max(1e-9, cv::norm(s2)));

    cv::Matx33d R_up = cv::Matx33d::zeros();
    for (int r = 0; r < 3; ++r) {
        R_up(r, vert_ax) = up_cam[r];
        R_up(r, ax_wide) = s1[r];
        R_up(r, ax_thin) = s2[r];
    }
    if (cv::determinant(R_up) < 0.0) {
        for (int r = 0; r < 3; ++r) R_up(r, ax_thin) = -R_up(r, ax_thin);
    }
    cv::Matx33d R_up_flip = R_up;
    for (int r = 0; r < 3; ++r) {
        R_up_flip(r, vert_ax) = -R_up(r, vert_ax);
        R_up_flip(r, ax_wide) = -R_up(r, ax_wide);
    }
    cv::Matx33d R_in_flip = R;
    for (int r = 0; r < 3; ++r) {
        R_in_flip(r, vert_ax) = -R(r, vert_ax);
        R_in_flip(r, ax_thin) = -R(r, ax_thin);
    }

    const std::vector<cv::Matx33d> R_cands = is_tracking_warm_start
        ? std::vector<cv::Matx33d>{R}
        : std::vector<cv::Matx33d>{R, R_in_flip, R_up, R_up_flip};
    const double surf_z_off = 0.42 * std::min({span[0], span[1], span[2]});
    const double diag_obj = std::max(0.05, cv::norm(span));
    const bool has_fg_cov = (!is_tracking_warm_start && !edge_maps.fg_sample_pts.empty());
    std::vector<cv::Vec3d> anchor_centers = {center_pose};
    if (!is_tracking_warm_start && edge_maps.fg_mask_bbox.area() > 64) {
        double u0 = 1e9, u1 = -1e9, v0 = 1e9, v1 = -1e9;
        const size_t step_b = std::max<size_t>(1, mesh_pts.size() / 400);
        for (size_t i = 0; i < mesh_pts.size(); i += step_b) {
            const cv::Vec3d pc = R * cv::Vec3d(mesh_pts[i]) + t;
            if (pc[2] <= 0.12) continue;
            const double uf = fx * pc[0] / pc[2] + cx;
            const double vf = fy * pc[1] / pc[2] + cy;
            u0 = std::min(u0, uf); u1 = std::max(u1, uf);
            v0 = std::min(v0, vf); v1 = std::max(v1, vf);
        }
        if (u1 > u0 + 8.0 && v1 > v0 + 8.0) {
            const double sw = (u1 - u0) / std::max(8.0, static_cast<double>(edge_maps.fg_mask_bbox.width));
            const double sh = (v1 - v0) / std::max(8.0, static_cast<double>(edge_maps.fg_mask_bbox.height));
            const double z_env = std::clamp(center_pose[2] * (0.5 * (sw + sh)), 0.15, max_z);
            const double fg_cx = edge_maps.fg_mask_bbox.x + 0.5 * edge_maps.fg_mask_bbox.width;
            const double fg_cy = edge_maps.fg_mask_bbox.y + 0.5 * edge_maps.fg_mask_bbox.height;
            const cv::Vec3d c_env((fg_cx - cx) * z_env / fx, (fg_cy - cy) * z_env / fy, z_env);
            anchor_centers.push_back(c_env);
        }
    }
    if (!is_tracking_warm_start && cluster_centroid[2] > 0.15) {
        const cv::Vec3d c_shifted(cluster_centroid[0], cluster_centroid[1], cluster_centroid[2] + surf_z_off);
        if (cv::norm(c_shifted - center_pose) > 0.015) {
            anchor_centers.push_back(c_shifted);
        }
    }
    cv::Matx33d best_R = R;
    cv::Vec3d best_t = t;
    if (has_fg_cov) {
        best_cost = computeRgbSilhouetteChamferCost(R, t, mesh_pts, mesh_normals, edge_maps, fx, fy, cx, cy, true);
    }

    auto resolveDynamicCandidateT = [&](const cv::Matx33d& R_cand, const cv::Vec3d& t_probe) -> cv::Vec3d {
        const double z0 = std::max(0.15, t_probe[2]);
        int u_min = 0, u_max = 0, v_top = 0, v_bot = 0;
        if (!projectCadBounds2D(R_cand, t_probe, cad_min, cad_max, fx, fy, cx, cy, u_min, u_max, v_top, v_bot)) {
            return t_probe;
        }
        const double z_fg = estimateLocalForegroundDepth(
            depth_z16, u_min, u_max, v_top, v_bot, floor_plane, has_floor, fx, fy, cx, cy, z0 - surf_z_off, max_z);
        double z_dyn = z_fg + surf_z_off;
        // Không đẩy cụm tiền cảnh lùi ra sau quá 2cm, và không kéo tụt về trước quá 15% diag (tránh tay/vật cản trước mặt)
        const double max_fwd_pull = std::clamp(0.15 * diag_obj, 0.025, 0.060);
        z_dyn = std::clamp(z_dyn, z0 - max_fwd_pull, z0 + 0.020);
        cv::Vec3d t_dyn(t_probe[0] * (z_dyn / z0), t_probe[1] * (z_dyn / z0), z_dyn);
        if (z0 - z_dyn > 0.04 &&
            projectCadBounds2D(R_cand, t_dyn, cad_min, cad_max, fx, fy, cx, cy, u_min, u_max, v_top, v_bot)) {
            const double z_fg2 = estimateLocalForegroundDepth(
                depth_z16, u_min, u_max, v_top, v_bot, floor_plane, has_floor, fx, fy, cx, cy, z_dyn - surf_z_off, max_z);
            double z_refined = std::clamp(z_fg2 + surf_z_off, z0 - max_fwd_pull, z0 + 0.020);
            t_dyn = cv::Vec3d(t_probe[0] * (z_refined / z0), t_probe[1] * (z_refined / z0), z_refined);
        }
        return t_dyn;
    };

    for (const auto& center_0 : anchor_centers) {
        for (const auto& R_try : R_cands) {
            const cv::Vec3d base_t = center_0 - R_try * cad_mid;
            {
                const double c0 = computeRgbSilhouetteChamferCost(
                    R_try, base_t, mesh_pts, mesh_normals, edge_maps, fx, fy, cx, cy, has_fg_cov);
                if (c0 < best_cost) {
                    best_cost = c0;
                    best_R = R_try;
                    best_t = base_t;
                }
            }
            const double dy_min = is_tracking_warm_start ? -0.024 : -0.045;
            const double dy_max = is_tracking_warm_start ? 0.025 : 0.031;
            const double dx_lim = is_tracking_warm_start ? 0.024 : 0.030;
            const double d_step = is_tracking_warm_start ? 0.008 : 0.015;
            for (double dy = dy_min; dy <= dy_max; dy += d_step) {
                for (double dx = -dx_lim; dx <= dx_lim + 1e-4; dx += d_step) {
                    const cv::Vec3d t_probe(base_t[0] + dx, base_t[1] + dy, base_t[2]);
                    const cv::Vec3d t_try = (is_tracking_warm_start || has_fg_cov) ? t_probe : resolveDynamicCandidateT(R_try, t_probe);
                    const double drift_x = (!is_tracking_warm_start && cluster_centroid[2] > 0.15 && !has_fg_cov)
                        ? std::abs(t_try[0] - cluster_centroid[0])
                        : std::abs(dx);
                    const double reg = is_tracking_warm_start
                        ? (2.0 * (std::abs(dx) + std::abs(dy)))
                        : (has_fg_cov ? (0.4 * (std::abs(dx) + std::abs(dy)))
                                      : (3.0 * drift_x + 2.0 * std::max(0.0, dy)));
                    const double c = computeRgbSilhouetteChamferCost(
                        R_try, t_try, mesh_pts, mesh_normals, edge_maps, fx, fy, cx, cy, has_fg_cov) + reg;
                    if (c < best_cost) {
                        best_cost = c;
                        best_R = R_try;
                        best_t = t_try;
                    }
                }
            }
        }
    }

    // Tinh chỉnh góc tự xoay quanh trục chính của vật thể (kết hợp Visible-Surface Centroid & Bidirectional Mask)
    best_cost = computeRgbSilhouetteChamferCost(best_R, best_t, mesh_pts, mesh_normals, edge_maps, fx, fy, cx, cy);
    {
        const cv::Vec3d win_center = best_R * cad_mid + best_t;
        const cv::Matx33d R_base = best_R;
        const cv::Vec3d t_base = best_t;
        const bool full_mask_search = (!is_tracking_warm_start && !edge_maps.fg_sample_pts.empty());
        double best_yaw_obj = computeRgbSilhouetteChamferCost(
            best_R, best_t, mesh_pts, mesh_normals, edge_maps, fx, fy, cx, cy, full_mask_search);

        std::vector<int> rot_axes = {vert_ax};

        const int yaw_min = full_mask_search ? -180 : (is_tracking_warm_start ? -8 : -30);
        const int yaw_max = full_mask_search ?  165 : (is_tracking_warm_start ?  8 :  30);
        const int yaw_step = full_mask_search ?  15 : (is_tracking_warm_start ?  2 :   5);
        const double yaw_reg = full_mask_search ? 0.002 : (is_tracking_warm_start ? 0.085 : 0.015);

        int best_rot_ax = vert_ax;
        int best_deg = 0;

        auto evalAxisDeg = [&](int r_ax, int deg, bool flip_pole) {
            const int r_a1 = (r_ax + 1) % 3;
            const int r_a2 = (r_ax + 2) % 3;
            const double rad = static_cast<double>(deg) * kPi / 180.0;
            const double cs = std::cos(rad), sn = std::sin(rad);
            cv::Matx33d R_local = cv::Matx33d::eye();
            if (flip_pole) {
                R_local(r_ax, r_ax) = -1.0;
                R_local(r_a1, r_a1) =  cs;  R_local(r_a1, r_a2) =  sn;
                R_local(r_a2, r_a1) =  sn;  R_local(r_a2, r_a2) = -cs;
            } else {
                R_local(r_a1, r_a1) = cs;  R_local(r_a1, r_a2) = -sn;
                R_local(r_a2, r_a1) = sn;  R_local(r_a2, r_a2) = cs;
            }
            const cv::Matx33d R_yaw = R_base * R_local;

            std::vector<cv::Vec3d> t_cands = {
                t_base,
                win_center - R_yaw * cad_mid
            };
            if (!is_tracking_warm_start && cluster_centroid[2] > 0.15) {
                t_cands.push_back(cluster_centroid - R_yaw * computeVisibleSurfaceCentroid(R_yaw, view_ray, mesh_pts, mesh_normals, cad_mid));
            }
            for (const auto& t_yaw : t_cands) {
                const double c_raw = computeRgbSilhouetteChamferCost(
                    R_yaw, t_yaw, mesh_pts, mesh_normals, edge_maps, fx, fy, cx, cy, full_mask_search);
                const double c_obj = c_raw + yaw_reg * std::abs(deg);
                if (c_obj < best_yaw_obj) {
                    best_yaw_obj = c_obj;
                    best_R = R_yaw;
                    best_t = t_yaw;
                    best_rot_ax = r_ax;
                    best_deg = deg;
                }
            }
        };

        bool best_flip_pole = false;
        for (int r_ax : rot_axes) {
            const std::vector<bool> flips = full_mask_search ? std::vector<bool>{false, true} : std::vector<bool>{false};
            for (bool fp : flips) {
                for (int deg = yaw_min; deg <= yaw_max; deg += yaw_step) {
                    if (deg == 0 && !fp) continue;
                    const double prev_best = best_yaw_obj;
                    evalAxisDeg(r_ax, deg, fp);
                    if (best_yaw_obj < prev_best) best_flip_pole = fp;
                }
            }
        }
        if (full_mask_search) {
            for (int d_fine = -12; d_fine <= 12; d_fine += 3) {
                if (d_fine == 0) continue;
                evalAxisDeg(best_rot_ax, best_deg + d_fine, best_flip_pole);
            }
        }
        best_cost = computeRgbSilhouetteChamferCost(best_R, best_t, mesh_pts, mesh_normals, edge_maps, fx, fy, cx, cy, false);
    }

    // Tinh chỉnh mịn theo tỷ lệ pixel quang học (step_xy = 1.5*Z/fx) và kích thước CAD (step_z = 0.02*diag)
    const double z_ref = std::max(0.15, best_t[2]);
    const double step_xy = std::clamp(1.5 * z_ref / std::max(100.0, fx), 0.0015, 0.012);
    const double range_xy = 6.0 * step_xy;
    const double step_z = std::clamp(0.02 * std::max(0.05, cv::norm(span)), 0.004, 0.025);
    const double range_z = has_fg_cov ? (5.0 * step_z) : (3.0 * step_z);

    best_cost = computeRgbSilhouetteChamferCost(best_R, best_t, mesh_pts, mesh_normals, edge_maps, fx, fy, cx, cy, has_fg_cov);
    const cv::Vec3d mid_t = best_t;
    for (double dy = -range_xy; dy <= range_xy + 1e-6; dy += step_xy) {
        for (double dx = -range_xy; dx <= range_xy + 1e-6; dx += step_xy) {
            const cv::Vec3d t_try(mid_t[0] + dx, mid_t[1] + dy, mid_t[2]);
            const double c = computeRgbSilhouetteChamferCost(best_R, t_try, mesh_pts, mesh_normals, edge_maps, fx, fy, cx, cy, has_fg_cov);
            if (c < best_cost) {
                best_cost = c;
                best_t = t_try;
            }
        }
    }
    const cv::Vec3d fine_t = best_t;
    for (double dz = -range_z; dz <= range_z + 1e-6; dz += step_z) {
        if (std::abs(dz) < 1e-4) continue;
        const cv::Vec3d t_try(fine_t[0], fine_t[1], fine_t[2] + dz);
        const double c = computeRgbSilhouetteChamferCost(best_R, t_try, mesh_pts, mesh_normals, edge_maps, fx, fy, cx, cy, has_fg_cov);
        if (c < best_cost) {
            best_cost = c;
            best_t = t_try;
        }
    }

    R = best_R;
    t = best_t;
    return best_cost;
}

struct BidirectionalConsensus {
    double fwd_kernel{0.0};
    double bwd_kernel{0.0};
    double fwd_fit{0.0};
    double rmse_m{0.05};
    double bwd_rmse_m{0.08};
    double free_space_violation{0.0};
    double free_space_lobe_violation{0.0};
    double score{-1e9};
};

struct FreeSpaceMetrics {
    double global_viol{0.0};  // Tỷ lệ vi phạm toàn cục (Watchdog & phạt tổng thể)
    double lobe_viol{0.0};    // Đỉnh vi phạm tập trung trên cặp 2 quạt góc kề nhau (60°)
    int valid_obs_cnt{0};
};

// Đo đồng thời vi phạm Free-Space toàn cục và cục bộ theo 12 quạt góc cực (mỗi quạt 30°).
// - Vành mỏng cốc giấy / cổ chai CHINSU: nhiễu rải đều quanh 12 quạt -> lobe_viol < 0.25 (không bị phạt oan).
// - Phần nhô lệch tâm (quai Hokori) chĩa sai góc -> dồn dày vào 2 quạt kề nhau (lobe_viol = 0.65..1.00).
FreeSpaceMetrics computeSectorFreeSpaceViolation(const std::vector<cv::Vec3d>& pts_cam,
                                                 const cv::Vec3d& pivot_cam,
                                                 const cv::Mat& depth_z16,
                                                 double fx,
                                                 double fy,
                                                 double cx,
                                                 double cy,
                                                 double depth_scale,
                                                 double diag_m,
                                                 int max_samples = 220)
{
    FreeSpaceMetrics out;
    if (pts_cam.empty() || depth_z16.empty() || depth_z16.type() != CV_16UC1) {
        return out;
    }

    const int w = depth_z16.cols;
    const int h = depth_z16.rows;
    const double scale = (depth_scale > 0.0) ? depth_scale : 0.001;
    const double z_margin_global = std::clamp(0.16 * diag_m, 0.025, 0.060);
    const double z_margin_lobe   = std::clamp(0.12 * diag_m, 0.018, 0.045);

    const double pivot_z = std::max(0.10, pivot_cam[2]);
    const double u_center = fx * pivot_cam[0] / pivot_z + cx;
    const double v_center = fy * pivot_cam[1] / pivot_z + cy;

    constexpr int kSectors = 12; // 30° mỗi quạt
    constexpr double kInvTwoPi = 1.0 / (2.0 * kPi);
    int sec_valid[kSectors] = {};
    int sec_viol[kSectors]  = {};

    int global_viol_cnt = 0;
    const size_t step = std::max<size_t>(1, pts_cam.size() / static_cast<size_t>(std::max(48, max_samples)));

    for (size_t i = 0; i < pts_cam.size(); i += step) {
        const cv::Vec3d& pc = pts_cam[i];
        if (pc[2] <= 0.10) continue;

        const double uf = fx * pc[0] / pc[2] + cx;
        const double vf = fy * pc[1] / pc[2] + cy;
        const int u = static_cast<int>(std::round(uf));
        const int v = static_cast<int>(std::round(vf));
        if (u < 1 || u >= w - 1 || v < 1 || v >= h - 1) continue;

        uint16_t min_raw = 0;
        for (int dv = -1; dv <= 1; ++dv) {
            const uint16_t* row = depth_z16.ptr<uint16_t>(v + dv);
            for (int du = -1; du <= 1; ++du) {
                const uint16_t d = row[u + du];
                if (d > 0 && (min_raw == 0 || d < min_raw)) {
                    min_raw = d;
                }
            }
        }
        if (min_raw == 0) continue;

        ++out.valid_obs_cnt;
        const double z_obs = static_cast<double>(min_raw) * scale;
        if (z_obs > pc[2] + z_margin_global) {
            ++global_viol_cnt;
        }

        double ang = std::atan2(vf - v_center, uf - u_center);
        if (ang < 0.0) ang += 2.0 * kPi;
        const int sec = std::clamp(static_cast<int>(ang * kInvTwoPi * kSectors), 0, kSectors - 1);
        ++sec_valid[sec];
        if (z_obs > pc[2] + z_margin_lobe) {
            ++sec_viol[sec];
        }
    }

    if (out.valid_obs_cnt < 20) {
        out.global_viol = 0.0;
        out.lobe_viol = 0.0;
        return out;
    }

    out.global_viol = static_cast<double>(global_viol_cnt) / static_cast<double>(out.valid_obs_cnt);

    double max_lobe = 0.0;
    for (int s = 0; s < kSectors; ++s) {
        const int s_next = (s + 1) % kSectors;
        const int n_pair = sec_valid[s] + sec_valid[s_next];
        if (n_pair < 8) continue;
        const double ratio = static_cast<double>(sec_viol[s] + sec_viol[s_next]) /
                             static_cast<double>(n_pair);
        if (ratio > max_lobe) max_lobe = ratio;
    }
    out.lobe_viol = max_lobe;
    return out;
}

// Helper Tukey Biweight: w(r; c) = (1 - (r/c)^2)^2 nếu |r| < c, ngược lại = 0.0
inline double tukeyBiweight(double abs_r, double c)
{
    if (abs_r >= c || c <= 1e-9) return 0.0;
    const double u = abs_r / c;
    const double t = 1.0 - u * u;
    return t * t;
}

// Tính tỷ lệ vi phạm không gian trống (Free-Space Violation) trong [0, 1].
// Lấy min_depth hợp lệ trong cửa sổ 3x3 px (chống phạt oan chi tiết mảnh như quai cốc/chân bàn)
// và bỏ qua pixel depth == 0 (an toàn cho vật vỏ bóng/CHINSU bị hố đen Depth).
double computeFreeSpaceViolationFromCadPts(const std::vector<cv::Vec3d>& vis_pts_cad,
                                           const cv::Matx33d& R,
                                           const cv::Vec3d& t,
                                           const cv::Mat& depth_z16,
                                           double fx,
                                           double fy,
                                           double cx,
                                           double cy,
                                           double depth_scale,
                                           double diag_m,
                                           int max_samples = 180)
{
    if (vis_pts_cad.empty() || depth_z16.empty() || depth_z16.type() != CV_16UC1) {
        return 0.0;
    }

    const int w = depth_z16.cols;
    const int h = depth_z16.rows;
    const double scale = (depth_scale > 0.0) ? depth_scale : 0.001;
    const double z_margin = std::clamp(0.16 * diag_m, 0.025, 0.060);
    const size_t step = std::max<size_t>(1, vis_pts_cad.size() / static_cast<size_t>(std::max(32, max_samples)));

    int valid_obs_cnt = 0;
    int viol_cnt = 0;

    for (size_t i = 0; i < vis_pts_cad.size(); i += step) {
        const cv::Vec3d pc = R * vis_pts_cad[i] + t;
        if (pc[2] <= 0.10) continue;

        const int u = static_cast<int>(std::round(fx * pc[0] / pc[2] + cx));
        const int v = static_cast<int>(std::round(fy * pc[1] / pc[2] + cy));
        if (u < 1 || u >= w - 1 || v < 1 || v >= h - 1) continue;

        uint16_t min_raw = 0;
        for (int dv = -1; dv <= 1; ++dv) {
            const uint16_t* row = depth_z16.ptr<uint16_t>(v + dv);
            for (int du = -1; du <= 1; ++du) {
                const uint16_t d = row[u + du];
                if (d > 0 && (min_raw == 0 || d < min_raw)) {
                    min_raw = d;
                }
            }
        }
        if (min_raw == 0) continue;

        ++valid_obs_cnt;
        const double z_obs = static_cast<double>(min_raw) * scale;
        if (z_obs > pc[2] + z_margin) {
            ++viol_cnt;
        }
    }

    if (valid_obs_cnt < 20) return 0.0;
    return static_cast<double>(viol_cnt) / static_cast<double>(valid_obs_cnt);
}

// Tính pháp tuyến bề mặt 3D (hướng về phía camera) cho từng điểm obs_pts từ ảnh depth_z16.
// Dùng ngưỡng nhảy độ sâu theo hình nón quang học (tan 75°) và trả thêm cờ is_core để loại gờ sắc 90° khỏi C_norm.
std::vector<cv::Vec3f> computeObsNormalsFromDepth(const std::vector<cv::Vec3d>& obs_pts,
                                                  const cv::Mat& depth_z16,
                                                  const CameraIntrinsics& intr,
                                                  int step_px = 2,
                                                  std::vector<uint8_t>* out_is_core = nullptr)
{
    std::vector<cv::Vec3f> normals(obs_pts.size(), cv::Vec3f(0.0f, 0.0f, 0.0f));
    if (out_is_core) out_is_core->assign(obs_pts.size(), 0);
    if (obs_pts.empty() || depth_z16.empty() || depth_z16.type() != CV_16UC1) {
        return normals;
    }

    const int w = depth_z16.cols;
    const int h = depth_z16.rows;
    const float fx = (intr.fx > 100.0) ? static_cast<float>(intr.fx) : (0.95f * w);
    const float fy = (intr.fy > 100.0) ? static_cast<float>(intr.fy) : fx;
    const float cx = (intr.ppx > 10.0) ? static_cast<float>(intr.ppx)
                   : ((intr.cx > 10.0) ? static_cast<float>(intr.cx) : (0.5f * w));
    const float cy = (intr.ppy > 10.0) ? static_cast<float>(intr.ppy)
                   : ((intr.cy > 10.0) ? static_cast<float>(intr.cy) : (0.5f * h));
    const float scale = (intr.depth_scale > 0.0) ? static_cast<float>(intr.depth_scale) : 0.001f;
    const int s = std::max(1, step_px);
    constexpr float kTan75 = 3.7320508f;

    auto backproject = [&](int u, int v, float z_ref, float max_dz, cv::Vec3f& out_p) -> bool {
        if (u < 0 || u >= w || v < 0 || v >= h) return false;
        const uint16_t raw = depth_z16.at<uint16_t>(v, u);
        if (raw == 0) return false;
        const float z = static_cast<float>(raw) * scale;
        if (z <= 0.08f || std::abs(z - z_ref) > max_dz) return false;
        out_p = cv::Vec3f((static_cast<float>(u) - cx) * z / fx,
                          (static_cast<float>(v) - cy) * z / fy,
                          z);
        return true;
    };

    for (size_t i = 0; i < obs_pts.size(); ++i) {
        const cv::Vec3f pc(static_cast<float>(obs_pts[i][0]),
                           static_cast<float>(obs_pts[i][1]),
                           static_cast<float>(obs_pts[i][2]));
        if (pc[2] <= 0.08f) continue;

        const int u = static_cast<int>(std::round(fx * pc[0] / pc[2] + cx));
        const int v = static_cast<int>(std::round(fy * pc[1] / pc[2] + cy));
        if (u < s || u >= w - s || v < s || v >= h - s) continue;

        const float max_dz = std::max(0.008f, (static_cast<float>(s) * pc[2] / fx) * kTan75);
        cv::Vec3f p_l, p_r, p_u, p_d;
        const bool ok_l = backproject(u - s, v, pc[2], max_dz, p_l);
        const bool ok_r = backproject(u + s, v, pc[2], max_dz, p_r);
        const bool ok_u = backproject(u, v - s, pc[2], max_dz, p_u);
        const bool ok_d = backproject(u, v + s, pc[2], max_dz, p_d);

        cv::Vec3f du, dv;
        if (ok_l && ok_r)      du = p_r - p_l;
        else if (ok_r)         du = p_r - pc;
        else if (ok_l)         du = pc - p_l;
        else                   continue;

        if (ok_u && ok_d)      dv = p_d - p_u;
        else if (ok_d)         dv = p_d - pc;
        else if (ok_u)         dv = pc - p_u;
        else                   continue;

        cv::Vec3f n = dv.cross(du);
        const float n_len = cv::norm(n);
        if (n_len < 1e-7f) continue;
        n *= (1.0f / n_len);
        if (n.dot(pc) > 0.0f) n = -n;
        normals[i] = n;

        if (out_is_core && ok_l && ok_r && ok_u && ok_d) {
            const float d2u = std::abs(p_l[2] + p_r[2] - 2.0f * pc[2]);
            const float d2v = std::abs(p_u[2] + p_d[2] - 2.0f * pc[2]);
            if (d2u < 0.35f * max_dz && d2v < 0.35f * max_dz) {
                (*out_is_core)[i] = 1;
            }
        }
    }
    return normals;
}

inline double computeNormalConsistencyWeight(const cv::Vec3f& n_obs,
                                             const cv::Vec3d& n_vis_cam)
{
    if (n_obs.dot(n_obs) < 0.25f) return 1.0;
    const double n_vis_len = cv::norm(n_vis_cam);
    if (n_vis_len < 1e-6) return 1.0;
    // Signed dot product: cả n_obs và n_vis_cam đã chuẩn hóa hướng về camera tại computeVisibleCadSubset,
    // nên ghép nhầm mép trái↔phải hoặc lật mặt (cos < 0.25) bị loại sạch (weight = 0).
    const double cos_ang = (
        static_cast<double>(n_obs[0]) * n_vis_cam[0] +
        static_cast<double>(n_obs[1]) * n_vis_cam[1] +
        static_cast<double>(n_obs[2]) * n_vis_cam[2]) / n_vis_len;
    constexpr double kCosReject = 0.25; // ~75.5°
    constexpr double kCosFull   = 0.80; // ~36.9°
    if (cos_ang <= kCosReject) return 0.0;
    if (cos_ang >= kCosFull)   return 1.0;
    return (cos_ang - kCosReject) / (kCosFull - kCosReject);
}

struct SchurDecompCad {
    cv::Vec3d u_cad[3] = {{1,0,0}, {0,1,0}, {0,0,1}};
    cv::Vec3d w_cad[3] = {{1,0,0}, {0,1,0}, {0,0,1}};
    double mu_r[3] = {1.0, 1.0, 1.0};
    double mu_t[3] = {1.0, 1.0, 1.0};
    IcpObservability6DoF obs_cam;
};

// Phân tích độ quan sát Hessian 6x6 qua phần bù Schur 3x3 (khử tương tác chéo xoay-tịnh tiến).
// H_cad được tích lũy trong hệ CAD quanh tâm visible; R_cam chuyển các vector riêng sang hệ camera.
SchurDecompCad analyzeHessianSchur6DoF(const cv::Matx66d& H_cad,
                                       int inliers,
                                       double cad_diag_m,
                                       const cv::Matx33d& R_cam,
                                       double c_norm,
                                       int norm_valid_cnt,
                                       double tau_obs = 0.18)
{
    SchurDecompCad out;
    out.obs_cam.normal_consistency = c_norm;
    out.obs_cam.normal_valid_inliers = norm_valid_cnt;
    out.obs_cam.total_inliers = inliers;
    if (inliers < 10) return out;

    const double d = std::max(0.03, cad_diag_m);
    cv::Matx33d Hrr, Hrt, Htr, Htt;
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            Hrr(r, c) = H_cad(r, c);
            Hrt(r, c) = H_cad(r, c + 3);
            Htr(r, c) = H_cad(r + 3, c);
            Htt(r, c) = H_cad(r + 3, c + 3);
        }
    }

    const double eps_t = 1e-4;
    const double eps_r = 1e-4 * d * d;
    cv::Matx33d Htt_reg = Htt;
    cv::Matx33d Hrr_reg = Hrr;
    for (int i = 0; i < 3; ++i) {
        Htt_reg(i, i) += eps_t;
        Hrr_reg(i, i) += eps_r;
    }

    cv::Matx33d S_rr = Hrr - Hrt * Htt_reg.inv(cv::DECOMP_SVD) * Htr;
    cv::Matx33d S_tt = Htt - Htr * Hrr_reg.inv(cv::DECOMP_SVD) * Hrt;
    S_rr = 0.5 * (S_rr + S_rr.t());
    S_tt = 0.5 * (S_tt + S_tt.t());

    cv::Mat eig_r_val, eig_r_vec, eig_t_val, eig_t_vec;
    cv::eigen(cv::Mat(S_rr), eig_r_val, eig_r_vec);
    cv::eigen(cv::Mat(S_tt), eig_t_val, eig_t_vec);

    constexpr double kNRef = 48.0;
    const double lam_r_ref = 0.04 * kNRef * d * d;
    const double lam_t_ref = 0.15 * kNRef;

    const double lam_r0 = std::max(0.0, eig_r_val.at<double>(0, 0));
    const double lam_r2 = std::max(1e-12, eig_r_val.at<double>(2, 0));
    const double lam_t0 = std::max(0.0, eig_t_val.at<double>(0, 0));
    const double lam_t2 = std::max(1e-12, eig_t_val.at<double>(2, 0));

    const double denom_r = std::max(lam_r0, lam_r_ref);
    const double denom_t = std::max(lam_t0, lam_t_ref);

    int weak_r = 0, weak_t = 0;
    for (int k = 0; k < 3; ++k) {
        const double lr = std::max(0.0, eig_r_val.at<double>(k, 0));
        const double lt = std::max(0.0, eig_t_val.at<double>(k, 0));
        out.mu_r[k] = std::clamp(lr / denom_r, 0.0, 1.0);
        out.mu_t[k] = std::clamp(lt / denom_t, 0.0, 1.0);

        cv::Vec3d uc(eig_r_vec.at<double>(k, 0), eig_r_vec.at<double>(k, 1), eig_r_vec.at<double>(k, 2));
        const double un = cv::norm(uc);
        if (un > 1e-6) uc *= (1.0 / un);
        out.u_cad[k] = uc;

        cv::Vec3d wc(eig_t_vec.at<double>(k, 0), eig_t_vec.at<double>(k, 1), eig_t_vec.at<double>(k, 2));
        const double wn = cv::norm(wc);
        if (wn > 1e-6) wc *= (1.0 / wn);
        out.w_cad[k] = wc;

        cv::Vec3d u_cam = R_cam * uc;
        const double ucn = cv::norm(u_cam);
        if (ucn > 1e-6) u_cam *= (1.0 / ucn);
        out.obs_cam.rot_axes[k] = u_cam;
        out.obs_cam.rot_obs[k] = out.mu_r[k];

        cv::Vec3d w_cam = R_cam * wc;
        const double wcn = cv::norm(w_cam);
        if (wcn > 1e-6) w_cam *= (1.0 / wcn);
        out.obs_cam.trans_axes[k] = w_cam;
        out.obs_cam.trans_obs[k] = out.mu_t[k];

        if (out.mu_r[k] < tau_obs) ++weak_r;
        if (out.mu_t[k] < tau_obs) ++weak_t;
    }

    out.obs_cam.valid = true;
    out.obs_cam.rot_cond_ratio = std::max(lam_r0, 1e-12) / lam_r2;
    out.obs_cam.trans_cond_ratio = std::max(lam_t0, 1e-12) / lam_t2;
    out.obs_cam.weak_rot_count = weak_r;
    out.obs_cam.weak_trans_count = weak_t;
    out.obs_cam.has_weak_rot_axis = (weak_r > 0 || out.obs_cam.rot_cond_ratio > 8.0);
    out.obs_cam.weak_axis_cam = out.obs_cam.rot_axes[2];
    return out;
}

// Công thức Rodrigues: tạo ma trận xoay 3x3 quanh trục đơn vị u với góc theta (rad)
cv::Matx33d axisAngleToMat33(const cv::Vec3d& unit_axis, double theta)
{
    const double c = std::cos(theta);
    const double s = std::sin(theta);
    const double t = 1.0 - c;
    const double x = unit_axis[0];
    const double y = unit_axis[1];
    const double z = unit_axis[2];
    return cv::Matx33d(
        t * x * x + c,     t * x * y - s * z, t * x * z + s * y,
        t * x * y + s * z, t * y * y + c,     t * y * z - s * x,
        t * x * z - s * y, t * y * z + s * x, t * z * z + c
    );
}

// Tạo bản sao ứng viên có trục +Z căn chỉnh theo pháp tuyến mặt sàn (không ghi đè pose gốc)
ObjectPose makeFloorAlignedCandidate(const ObjectPose& base_pose,
                                     const cv::Vec4d& floor_plane,
                                     const cv::Vec3d& cad_min,
                                     const cv::Vec3d& cad_max)
{
    ObjectPose cand = base_pose;
    cv::Vec3d z_axis(floor_plane[0], floor_plane[1], floor_plane[2]);
    const double n_len = cv::norm(z_axis);
    if (n_len < 1e-6) return cand;
    z_axis *= (1.0 / n_len);
    if (z_axis[1] > 0.0) z_axis = -z_axis;

    cv::Vec3d y_axis(base_pose.R(0, 1), base_pose.R(1, 1), base_pose.R(2, 1));
    y_axis -= z_axis * z_axis.dot(y_axis);
    const double y_len = cv::norm(y_axis);
    if (y_len < 1e-5) {
        cv::Vec3d x_old(base_pose.R(0, 0), base_pose.R(1, 0), base_pose.R(2, 0));
        y_axis = z_axis.cross(x_old);
        y_axis *= (1.0 / std::max(1e-6, cv::norm(y_axis)));
    } else {
        y_axis *= (1.0 / y_len);
    }

    cv::Vec3d x_axis = y_axis.cross(z_axis);
    x_axis *= (1.0 / std::max(1e-6, cv::norm(x_axis)));

    const cv::Vec3d cad_center = 0.5 * (cad_min + cad_max);
    const cv::Vec3d world_center = base_pose.R * cad_center + base_pose.t;

    cand.R = cv::Matx33d(
        x_axis[0], y_axis[0], z_axis[0],
        x_axis[1], y_axis[1], z_axis[1],
        x_axis[2], y_axis[2], z_axis[2]
    );
    cand.t = world_center - cand.R * cad_center;
    return cand;
}

// Tinh chỉnh góc xoay 1 chiều quanh đúng trục xoay yếu (weak_axis_cam) bằng viền 2D RGB.
// Tự động bám theo quai cốc/chi tiết viền khi xoay tại chỗ; giữ nguyên deg = 0° khi vật là trụ tròn trơn.
double refineWeakAxisWithRgbContour(cv::Matx33d& R,
                                    cv::Vec3d& t,
                                    const cv::Vec3d& weak_axis_cam,
                                    const cv::Vec3d& cad_min,
                                    const cv::Vec3d& cad_max,
                                    const std::vector<cv::Vec3f>& mesh_pts,
                                    const std::vector<cv::Vec3f>& mesh_normals,
                                    const RgbEdgeMaps& edge_maps,
                                    double fx, double fy, double cx, double cy)
{
    if (mesh_pts.empty() || edge_maps.empty()) return 1e6;

    // Dùng trọng tâm bề mặt lưới (mesh_center) thay cho tâm bbox (cad_min+cad_max)/2
    // để xoay quanh trục trụ tại chỗ (không làm văng thân cốc lệch ngang vì quai nhô ra).
    cv::Vec3d mesh_center(0.0, 0.0, 0.0);
    const size_t mc_step = std::max<size_t>(1, mesh_pts.size() / 500);
    int mc_cnt = 0;
    for (size_t i = 0; i < mesh_pts.size(); i += mc_step) {
        mesh_center += cv::Vec3d(mesh_pts[i]);
        ++mc_cnt;
    }
    if (mc_cnt > 0) mesh_center *= (1.0 / static_cast<double>(mc_cnt));
    else mesh_center = 0.5 * (cad_min + cad_max);
    const cv::Vec3d world_center = R * mesh_center + t;

    auto evalAngle = [&](double deg, cv::Matx33d& out_R, cv::Vec3d& out_t) -> double {
        const double rad = deg * kPi / 180.0;
        const cv::Matx33d R_delta = axisAngleToMat33(weak_axis_cam, rad);
        out_R = R_delta * R;
        out_t = world_center - out_R * mesh_center;
        const double sil_cost = computeRgbSilhouetteChamferCost(
            out_R, out_t, mesh_pts, mesh_normals, edge_maps, fx, fy, cx, cy);
        return sil_cost + 0.008 * std::abs(deg);
    };

    cv::Matx33d best_R = R;
    cv::Vec3d best_t = t;
    double best_deg = 0.0;
    const double base_cost = evalAngle(0.0, best_R, best_t);
    double best_cost = base_cost;

    // 1. Quét thô [-9°, +9°], bước 1.5°
    for (double deg = -9.0; deg <= 9.01; deg += 1.5) {
        if (std::abs(deg) < 1e-3) continue;
        cv::Matx33d R_try;
        cv::Vec3d t_try;
        const double c = evalAngle(deg, R_try, t_try);
        if (c < best_cost) {
            best_cost = c;
            best_deg = deg;
            best_R = R_try;
            best_t = t_try;
        }
    }

    // 2. Quét mịn quanh góc tốt nhất [best_deg - 1.5°, best_deg + 1.5°], bước 0.5°
    const double center_deg = best_deg;
    for (double deg = center_deg - 1.5; deg <= center_deg + 1.51; deg += 0.5) {
        if (std::abs(deg - center_deg) < 1e-3) continue;
        cv::Matx33d R_try;
        cv::Vec3d t_try;
        const double c = evalAngle(deg, R_try, t_try);
        if (c < best_cost) {
            best_cost = c;
            best_deg = deg;
            best_R = R_try;
            best_t = t_try;
        }
    }

    if (best_cost + 0.03 < base_cost) {
        R = best_R;
        t = best_t;
        return best_cost;
    }
    return base_cost;
}

// Lưới Voxel 3D CSR (Compressed Sparse Row) tìm láng giềng gần nhất chính xác 100% trong O(1):
// Khi cell_size >= bán kính tìm kiếm tối đa R, mọi điểm nằm trong bán kính R chắc chắn thuộc lân cận 3x3x3 ô.
struct SpatialVoxelGrid3D {
    cv::Vec3d bmin{0.0, 0.0, 0.0};
    double inv_cell{1.0};
    int nx{1}, ny{1}, nz{1};
    std::vector<int> offsets;
    std::vector<int> indices;
    bool valid{false};

    void build(const std::vector<cv::Vec3d>& pts, double min_cell_size, size_t stride = 1, int max_dim = 28) {
        valid = false;
        if (pts.empty()) return;
        stride = std::max<size_t>(1, stride);

        cv::Vec3d mn(1e9, 1e9, 1e9), mx(-1e9, -1e9, -1e9);
        size_t n_used = 0;
        for (size_t i = 0; i < pts.size(); i += stride) {
            const auto& p = pts[i];
            if (p[0] < mn[0]) mn[0] = p[0];
            if (p[1] < mn[1]) mn[1] = p[1];
            if (p[2] < mn[2]) mn[2] = p[2];
            if (p[0] > mx[0]) mx[0] = p[0];
            if (p[1] > mx[1]) mx[1] = p[1];
            if (p[2] > mx[2]) mx[2] = p[2];
            ++n_used;
        }
        if (n_used == 0) return;

        const cv::Vec3d span = mx - mn;
        const double max_span = std::max({span[0], span[1], span[2], 1e-4});
        const double cell = std::max({min_cell_size, max_span / static_cast<double>(max_dim), 1e-4});
        bmin = mn;
        inv_cell = 1.0 / cell;
        nx = std::clamp(static_cast<int>(std::floor(span[0] * inv_cell)) + 1, 1, max_dim + 1);
        ny = std::clamp(static_cast<int>(std::floor(span[1] * inv_cell)) + 1, 1, max_dim + 1);
        nz = std::clamp(static_cast<int>(std::floor(span[2] * inv_cell)) + 1, 1, max_dim + 1);

        const int n_cells = nx * ny * nz;
        offsets.assign(static_cast<size_t>(n_cells) + 1, 0);
        for (size_t i = 0; i < pts.size(); i += stride) {
            const int gx = std::clamp(static_cast<int>(std::floor((pts[i][0] - bmin[0]) * inv_cell)), 0, nx - 1);
            const int gy = std::clamp(static_cast<int>(std::floor((pts[i][1] - bmin[1]) * inv_cell)), 0, ny - 1);
            const int gz = std::clamp(static_cast<int>(std::floor((pts[i][2] - bmin[2]) * inv_cell)), 0, nz - 1);
            offsets[(gz * ny + gy) * nx + gx + 1] += 1;
        }
        for (int c = 1; c <= n_cells; ++c) {
            offsets[c] += offsets[c - 1];
        }
        indices.resize(n_used);
        std::vector<int> cursor(offsets.begin(), offsets.begin() + n_cells);
        for (size_t i = 0; i < pts.size(); i += stride) {
            const int gx = std::clamp(static_cast<int>(std::floor((pts[i][0] - bmin[0]) * inv_cell)), 0, nx - 1);
            const int gy = std::clamp(static_cast<int>(std::floor((pts[i][1] - bmin[1]) * inv_cell)), 0, ny - 1);
            const int gz = std::clamp(static_cast<int>(std::floor((pts[i][2] - bmin[2]) * inv_cell)), 0, nz - 1);
            const int cid = (gz * ny + gy) * nx + gx;
            indices[cursor[cid]++] = static_cast<int>(i);
        }
        valid = true;
    }

    template <typename Visitor>
    inline void forEachNeighbor(const cv::Vec3d& p, Visitor&& fn) const {
        if (!valid) return;
        const int gx = static_cast<int>(std::floor((p[0] - bmin[0]) * inv_cell));
        const int gy = static_cast<int>(std::floor((p[1] - bmin[1]) * inv_cell));
        const int gz = static_cast<int>(std::floor((p[2] - bmin[2]) * inv_cell));
        if (gx < -1 || gx > nx || gy < -1 || gy > ny || gz < -1 || gz > nz) return;

        const int x0 = std::max(0, gx - 1), x1 = std::min(nx - 1, gx + 1);
        const int y0 = std::max(0, gy - 1), y1 = std::min(ny - 1, gy + 1);
        const int z0 = std::max(0, gz - 1), z1 = std::min(nz - 1, gz + 1);
        for (int iz = z0; iz <= z1; ++iz) {
            const int z_off = iz * ny;
            for (int iy = y0; iy <= y1; ++iy) {
                const int row_off = (z_off + iy) * nx;
                for (int ix = x0; ix <= x1; ++ix) {
                    const int cid = row_off + ix;
                    const int b = offsets[cid];
                    const int e = offsets[cid + 1];
                    for (int k = b; k < e; ++k) {
                        fn(indices[k]);
                    }
                }
            }
        }
    }
};

BidirectionalConsensus evaluateBidirectionalConsensus(const cv::Matx33d& R,
                                                     const cv::Vec3d& t,
                                                     double cad_diag,
                                                     const std::vector<cv::Vec3f>& mesh_pts,
                                                     const std::vector<cv::Vec3f>& mesh_normals,
                                                     const std::vector<cv::Vec3d>& scene_fg_pts,
                                                     double fx,
                                                     double fy,
                                                     double cx,
                                                     double cy,
                                                     int img_w,
                                                     int img_h,
                                                     bool fast_search = false,
                                                     const std::vector<cv::Vec3f>* obs_normals = nullptr,
                                                     const cv::Mat* depth_z16 = nullptr,
                                                     double depth_scale = 0.001)
{
    (void)fast_search;
    BidirectionalConsensus res;
    if (mesh_pts.empty() || scene_fg_pts.empty()) return res;

    const size_t vis_stride = std::max<size_t>(1, mesh_pts.size() / 3600);
    std::vector<cv::Vec3d> vis_pts, vis_norms;
    computeVisibleCadSubset(R, t, mesh_pts, mesh_normals, fx, fy, cx, cy, img_w, img_h, vis_stride, vis_pts, vis_norms, cad_diag);
    if (vis_pts.size() < 20) {
        // Retry without frustum margin clamp in case coarse estimate was shifted
        vis_pts.clear();
        vis_norms.clear();
        for (size_t i = 0; i < mesh_pts.size(); i += vis_stride) {
            cv::Vec3d p_cam = R * cv::Vec3d(mesh_pts[i]) + t;
            cv::Vec3d n_cam = R * cv::Vec3d(mesh_normals[i]);
            if (p_cam[2] > 0.05 && n_cam.dot(p_cam) <= 0.15 * cv::norm(p_cam)) {
                vis_pts.emplace_back(mesh_pts[i]);
                vis_norms.emplace_back(mesh_normals[i]);
            }
        }
        if (vis_pts.size() < 20) return res;
    }

    const bool use_obs_normals = (obs_normals != nullptr && obs_normals->size() == scene_fg_pts.size());

    const double tol = std::clamp(cad_diag * 0.055, 0.008, 0.020);
    const double tol_sq = tol * tol;
    // Chỉ khử sai số rời rạc Point-to-Plane trong bán kính khoảng cách lưới điểm (<= 8mm),
    // giữ nguyên khoảng cách Euclidean cho các điểm lệch quai/nắp (> 8mm) để không phá phân biệt góc xoay.
    const double p2pl_rad = std::min(0.008, 0.65 * tol);
    const double max_p2pl_sq = p2pl_rad * p2pl_rad;
    const double sigma = std::clamp(cad_diag * 0.022, 0.008, 0.028);
    const double inv_2sig2 = 0.5 / (sigma * sigma);
    const double clamp_fwd = (3.0 * tol) * (3.0 * tol);
    const double clamp_bwd = (5.0 * tol) * (5.0 * tol);

    const cv::Matx33d R_inv = R.t();
    const size_t max_samp = 220;
    const size_t fg_step = std::max<size_t>(1, scene_fg_pts.size() / max_samp);
    double fwd_kern_sum = 0.0;
    double dsq_sum = 0.0;
    int fwd_inliers = 0;
    int fwd_total = 0;

    SpatialVoxelGrid3D vis_grid;
    const bool use_vis_grid = (vis_pts.size() >= 120);
    if (use_vis_grid) {
        // cell_size >= 3*tol => chính xác 100% cho mọi điểm trong bán kính clamp_fwd
        vis_grid.build(vis_pts, 3.0 * tol, 1, 24);
    }

    for (size_t i = 0; i < scene_fg_pts.size(); i += fg_step) {
        const cv::Vec3d p_cad = R_inv * (scene_fg_pts[i] - t);
        const cv::Vec3f n_obs = use_obs_normals ? (*obs_normals)[i] : cv::Vec3f(0.0f, 0.0f, 0.0f);
        const bool has_n_obs = (n_obs.dot(n_obs) > 0.25f);
        const cv::Vec3f n_obs_cad_f = has_n_obs ? cv::Vec3f(R_inv * cv::Vec3d(n_obs)) : cv::Vec3f(0.0f, 0.0f, 0.0f);

        double min_score_dsq = 1e10;
        double best_min_dsq = 1e10;
        size_t best_j = 0;
        double best_w_n = 1.0;
        auto checkVisIdx = [&](int ji) {
            const size_t j = static_cast<size_t>(ji);
            const cv::Vec3d d = p_cad - vis_pts[j];
            const double dsq = d.dot(d);
            if (dsq >= min_score_dsq) return;
            const double w_n = (has_n_obs && j < vis_norms.size())
                ? computeNormalConsistencyWeight(n_obs_cad_f, vis_norms[j])
                : 1.0;
            const double pen_dsq = dsq * (1.0 + 0.6 * (1.0 - w_n));
            if (pen_dsq < min_score_dsq) {
                min_score_dsq = pen_dsq;
                best_min_dsq = dsq;
                best_j = j;
                best_w_n = w_n;
            }
        };
        if (use_vis_grid && vis_grid.valid) {
            vis_grid.forEachNeighbor(p_cad, checkVisIdx);
        } else {
            for (size_t j = 0; j < vis_pts.size(); ++j) {
                checkVisIdx(static_cast<int>(j));
            }
        }
        double eff_dsq = best_min_dsq;
        if (best_min_dsq < max_p2pl_sq && best_j < vis_norms.size()) {
            const cv::Vec3d d = p_cad - vis_pts[best_j];
            const double d_euc = std::sqrt(best_min_dsq);
            const double d_p2pl = std::abs(d.dot(vis_norms[best_j]));
            const double d_tan = std::sqrt(std::max(0.0, best_min_dsq - d_p2pl * d_p2pl));
            const double d_eff = std::min(d_euc, d_p2pl + 0.15 * d_tan);
            eff_dsq = d_eff * d_eff;
        }
        const double w_k = has_n_obs ? (0.65 + 0.35 * best_w_n) : 1.0;
        fwd_kern_sum += std::exp(-eff_dsq * inv_2sig2) * w_k;
        dsq_sum += std::min(eff_dsq, clamp_fwd);
        if (eff_dsq <= tol_sq) ++fwd_inliers;
        ++fwd_total;
    }

    const size_t cad_step = std::max<size_t>(1, vis_pts.size() / max_samp);
    double bwd_kern_sum = 0.0;
    double bwd_dsq_sum = 0.0;
    int bwd_total = 0;
    for (size_t j = 0; j < vis_pts.size(); j += cad_step) {
        const cv::Vec3d p_cam = R * vis_pts[j] + t;
        double min_dsq = 1e10;
        size_t best_i = 0;
        for (size_t i = 0; i < scene_fg_pts.size(); i += fg_step) {
            const cv::Vec3d d = p_cam - scene_fg_pts[i];
            const double dsq = d.dot(d);
            if (dsq < min_dsq) {
                min_dsq = dsq;
                best_i = i;
            }
        }
        double eff_dsq = min_dsq;
        const cv::Vec3d vn_cam = (j < vis_norms.size()) ? (R * vis_norms[j]) : cv::Vec3d(0.0, 0.0, 0.0);
        if (min_dsq < max_p2pl_sq && j < vis_norms.size()) {
            const cv::Vec3d d = p_cam - scene_fg_pts[best_i];
            const double d_euc = std::sqrt(min_dsq);
            const double d_p2pl = std::abs(d.dot(vn_cam));
            const double d_tan = std::sqrt(std::max(0.0, min_dsq - d_p2pl * d_p2pl));
            const double d_eff = std::min(d_euc, d_p2pl + 0.15 * d_tan);
            eff_dsq = d_eff * d_eff;
        }
        double w_bwd = 1.0;
        if (use_obs_normals && j < vis_norms.size() && (*obs_normals)[best_i].dot((*obs_normals)[best_i]) > 0.25f) {
            w_bwd = 0.65 + 0.35 * computeNormalConsistencyWeight((*obs_normals)[best_i], vn_cam);
        }
        bwd_kern_sum += std::exp(-eff_dsq * inv_2sig2) * w_bwd;
        bwd_dsq_sum += std::min(eff_dsq, clamp_bwd);
        ++bwd_total;
    }

    if (fwd_total > 0 && bwd_total > 0) {
        res.fwd_kernel = fwd_kern_sum / static_cast<double>(fwd_total);
        res.bwd_kernel = bwd_kern_sum / static_cast<double>(bwd_total);
        res.fwd_fit = static_cast<double>(fwd_inliers) / static_cast<double>(fwd_total);
        res.rmse_m = std::sqrt(dsq_sum / static_cast<double>(fwd_total));
        res.bwd_rmse_m = std::sqrt(bwd_dsq_sum / static_cast<double>(bwd_total));
        const double arith_mean = 0.5 * (res.fwd_kernel + res.bwd_kernel);
        const double geom_mean = std::sqrt(std::max(0.0, res.fwd_kernel) * std::max(0.0, res.bwd_kernel));
        res.score = 0.25 * arith_mean + 0.75 * geom_mean
                  - 1.5 * std::min(0.06, 0.5 * (res.rmse_m + res.bwd_rmse_m));

        // Phạt toàn cục (vùng chết 12%) + phạt cục bộ theo 12 quạt góc cực (vùng chết 35%)
        res.free_space_violation = 0.0;
        res.free_space_lobe_violation = 0.0;
        if (depth_z16 != nullptr && !depth_z16->empty() && !vis_pts.empty()) {
            const size_t fs_step = std::max<size_t>(1, vis_pts.size() / 220);
            std::vector<cv::Vec3d> vis_pts_cam;
            vis_pts_cam.reserve(vis_pts.size() / fs_step + 1);
            cv::Vec3d pivot_cam(0.0, 0.0, 0.0);
            for (size_t i = 0; i < vis_pts.size(); i += fs_step) {
                const cv::Vec3d pc = R * vis_pts[i] + t;
                vis_pts_cam.push_back(pc);
                pivot_cam += pc;
            }
            if (!vis_pts_cam.empty()) {
                pivot_cam *= (1.0 / static_cast<double>(vis_pts_cam.size()));
                const FreeSpaceMetrics fs = computeSectorFreeSpaceViolation(
                    vis_pts_cam, pivot_cam, *depth_z16, fx, fy, cx, cy, depth_scale, cad_diag, 200);
                res.free_space_violation = fs.global_viol;
                res.free_space_lobe_violation = fs.lobe_viol;

                double penalty_factor = 1.0;
                const double global_excess = std::max(0.0, fs.global_viol - 0.12);
                if (global_excess > 0.0) {
                    penalty_factor *= std::clamp(1.0 - 2.0 * global_excess, 0.10, 1.0);
                }
                // Vùng chết cục bộ 60% để không phạt oan miệng cốc rỗng (paper_cup) hay nắp chai thon (CHINSU),
                // nhưng vẫn phạt mạnh phần nhô lệch tâm đâm hẳn ra nền trống (lobe_viol = 0.75..1.00).
                const double lobe_excess = std::max(0.0, fs.lobe_viol - 0.60);
                if (lobe_excess > 0.0) {
                    penalty_factor *= std::clamp(1.0 - 0.85 * lobe_excess, 0.45, 1.0);
                }
                res.score *= penalty_factor;
            }
        }
    }
    return res;
}

void runPointToPlaneIcpGeneric(const cv::Matx33d& R_init,
                               const cv::Vec3d& t_init,
                               const std::vector<cv::Vec3f>& mesh_pts,
                               const std::vector<cv::Vec3f>& mesh_normals,
                               const std::vector<cv::Vec3d>& fg_pts,
                               size_t fg_stride,
                               size_t mesh_stride,
                               const std::vector<double>& dist_scales,
                               int max_iters_per_scale,
                               double fx,
                               double fy,
                               double cx,
                               double cy,
                               int img_w,
                               int img_h,
                               cv::Matx33d& out_R,
                               cv::Vec3d& out_t,
                               const cv::Matx33d* R_prior = nullptr,
                               double prior_rot_weight = 0.0,
                               IcpObservability6DoF* out_obs = nullptr,
                               const std::vector<cv::Vec3f>* obs_normals = nullptr,
                               const std::vector<uint8_t>* obs_is_core = nullptr,
                               const cv::Vec3d* t_prior = nullptr,
                               double prior_trans_weight = 0.0,
                               double cad_diag_m = 0.20)
{
    out_R = R_init;
    out_t = t_init;
    if (out_obs) *out_obs = IcpObservability6DoF{};
    if (mesh_pts.empty() || fg_pts.size() < 18) return;

    const bool use_obs_normals = (obs_normals != nullptr && obs_normals->size() == fg_pts.size());
    const bool use_obs_core = (obs_is_core != nullptr && obs_is_core->size() == fg_pts.size());
    constexpr double kTauObs = 0.18;

    SchurDecompCad last_schur;
    bool has_last_schur = false;

    fg_stride = std::max<size_t>(1, fg_stride);
    cv::Matx33d R_icp = R_init.t();
    cv::Vec3d t_icp = -R_icp * t_init;

    std::vector<cv::Vec3d> cad_vis_pts;
    std::vector<cv::Vec3d> cad_vis_norms;

    // Tâm hình học thực của mô hình CAD (trùng trục đối xứng với vật trụ) để khử tương tác giả H_rt
    cv::Vec3d cad_center(0.0, 0.0, 0.0);
    {
        const size_t c_step = std::max<size_t>(1, mesh_pts.size() / 600);
        int c_cnt = 0;
        for (size_t i = 0; i < mesh_pts.size(); i += c_step) {
            cad_center += cv::Vec3d(mesh_pts[i]);
            ++c_cnt;
        }
        if (c_cnt > 0) cad_center *= (1.0 / static_cast<double>(c_cnt));
    }

    for (double max_corr : dist_scales) {
        max_corr = std::max(0.003, max_corr);
        cv::Matx33d R_cur = R_icp.t();
        cv::Vec3d t_cur = -R_cur * t_icp;
        computeVisibleCadSubset(R_cur, t_cur, mesh_pts, mesh_normals, fx, fy, cx, cy, img_w, img_h,
                                mesh_stride, cad_vis_pts, cad_vis_norms);
        if (cad_vis_pts.size() < 32) {
            cad_vis_pts.clear();
            cad_vis_norms.clear();
            const size_t fb_stride = std::max<size_t>(1, mesh_pts.size() / 1500);
            for (size_t i = 0; i < mesh_pts.size(); i += fb_stride) {
                cad_vis_pts.emplace_back(mesh_pts[i]);
                cad_vis_norms.emplace_back(mesh_normals[i]);
            }
        }

        const double c_tukey_fine   = std::min(std::max(0.0025, max_corr * 0.72),
                                               std::clamp(0.10 * cad_diag_m, 0.015, 0.035));
        const double c_tukey_coarse = std::max(c_tukey_fine,
                                               std::min(max_corr * 0.95, std::clamp(0.18 * cad_diag_m, 0.025, 0.065)));
        const double huber_delta    = std::clamp(0.06 * cad_diag_m, 0.008, 0.020);
        const double max_corr_sq = max_corr * max_corr;
        double prev_residual = 1e10;

        SpatialVoxelGrid3D icp_grid;
        const bool use_icp_grid = (cad_vis_pts.size() >= 80);
        if (use_icp_grid) {
            icp_grid.build(cad_vis_pts, max_corr, 1, 28);
        }

        for (int iter = 0; iter < max_iters_per_scale; ++iter) {
            const cv::Matx33d R_icp_backup = R_icp;
            const cv::Vec3d   t_icp_backup = t_icp;

            // Lịch GNC: iter 0 dùng Huber kéo hội tụ nhanh khi tay nhích mạnh;
            // iter >= 1 chuyển sang Tukey Biweight thu hẹp ngưỡng để cắt tuyệt đối lực kéo bàn tay về 0.0.
            const bool use_tukey = (iter >= 1);
            const double progress = (max_iters_per_scale > 2)
                ? std::clamp(static_cast<double>(iter - 1) / static_cast<double>(max_iters_per_scale - 2), 0.0, 1.0)
                : 1.0;
            const double c_tukey = c_tukey_coarse * (1.0 - progress) + c_tukey_fine * progress;

            cv::Matx66d JtJ = cv::Matx66d::zeros();
            cv::Matx61d Jtb = cv::Matx61d::zeros();
            int n_corr = 0;
            double sum_res = 0.0;
            double sum_cnorm = 0.0;
            int cnt_cnorm = 0;

            for (size_t fi = 0; fi < fg_pts.size(); fi += fg_stride) {
                const cv::Vec3d p_trans = R_icp * fg_pts[fi] + t_icp;
                double best_dsq = max_corr_sq + 1e-12;
                int best_j = -1;
                if (use_icp_grid && icp_grid.valid) {
                    icp_grid.forEachNeighbor(p_trans, [&](int ji) {
                        const cv::Vec3d d = p_trans - cad_vis_pts[ji];
                        const double dsq = d.dot(d);
                        if (dsq < best_dsq) {
                            best_dsq = dsq;
                            best_j = ji;
                        }
                    });
                } else {
                    for (size_t j = 0; j < cad_vis_pts.size(); ++j) {
                        const cv::Vec3d d = p_trans - cad_vis_pts[j];
                        const double dsq = d.dot(d);
                        if (dsq < best_dsq) {
                            best_dsq = dsq;
                            best_j = static_cast<int>(j);
                        }
                    }
                }
                if (best_dsq > max_corr_sq || best_j < 0) continue;

                cv::Vec3d n = cad_vis_norms[best_j];
                double n_norm = cv::norm(n);
                if (n_norm < 1e-6) continue;
                n *= (1.0 / n_norm);

                // Cổng nhất quán pháp tuyến có dấu (cả n_obs và cad_vis_norms đã hướng về camera):
                // chặn ghép nhầm mép trái↔phải trên cốc thành mỏng và chống lật mặt 180° trên vật phẳng.
                double w_norm = 1.0;
                if (use_obs_normals) {
                    const cv::Vec3f& n_obs_cam = (*obs_normals)[fi];
                    if (n_obs_cam.dot(n_obs_cam) > 0.25f) {
                        const cv::Vec3d n_obs_cad = R_icp * cv::Vec3d(n_obs_cam);
                        const double cos_ang = n_obs_cad.dot(n);
                        if (!use_obs_core || (*obs_is_core)[fi]) {
                            sum_cnorm += std::max(0.0, cos_ang);
                            ++cnt_cnorm;
                        }
                        if (cos_ang < 0.35) continue;
                        w_norm = std::clamp((cos_ang - 0.35) / 0.55, 0.25, 1.0);
                    }
                }

                const cv::Vec3d res = p_trans - cad_vis_pts[best_j];
                const double r = n.dot(res);
                const double abs_r = std::abs(r);
                double w_robust = 1.0;
                if (use_tukey) {
                    w_robust = tukeyBiweight(abs_r, c_tukey);
                    if (w_robust <= 1e-6) continue;
                } else {
                    w_robust = (abs_r <= huber_delta) ? 1.0 : (huber_delta / abs_r);
                }
                const double w = w_robust * w_norm;
                if (w < 1e-8) continue;

                const cv::Vec3d p_rel = p_trans - cad_center;
                const cv::Vec3d cross_np = p_rel.cross(n);
                const double J[6] = {cross_np[0], cross_np[1], cross_np[2], n[0], n[1], n[2]};
                for (int a = 0; a < 6; ++a) {
                    for (int b = 0; b < 6; ++b) {
                        JtJ(a, b) += w * J[a] * J[b];
                    }
                    Jtb(a, 0) -= w * J[a] * r;
                }
                sum_res += w * r * r;
                ++n_corr;
            }

            if (n_corr < 12) {
                R_icp = R_icp_backup;
                t_icp = t_icp_backup;
                break;
            }

            const double c_norm_iter = (cnt_cnorm > 0) ? (sum_cnorm / static_cast<double>(cnt_cnorm)) : 1.0;
            const bool need_schur = (out_obs != nullptr) || (R_prior != nullptr) || (t_prior != nullptr);
            SchurDecompCad schur;
            if (need_schur) {
                schur = analyzeHessianSchur6DoF(JtJ, n_corr, cad_diag_m, R_icp.t(), c_norm_iter, cnt_cnorm, kTauObs);
                if (schur.obs_cam.valid) {
                    last_schur = schur;
                    has_last_schur = true;
                }
            }

            // Temporal Prior chọn lọc theo không gian con suy biến (chỉ ghì các trục có mu_k < tau_obs,
            // hoàn toàn không gây trễ lên các trục có ràng buộc hình học 3D mạnh).
            if (schur.obs_cam.valid && R_prior != nullptr && prior_rot_weight > 0.0) {
                const cv::Matx33d R_prior_icp = R_prior->t();
                const cv::Vec3d e_r_cad = so3Log(R_prior_icp * R_icp.t());
                const double gamma_r_max = prior_rot_weight * std::max(24.0, static_cast<double>(n_corr));
                cv::Matx33d Lambda_r = cv::Matx33d::zeros();
                for (int k = 0; k < 3; ++k) {
                    const double wk = std::clamp(1.0 - schur.mu_r[k] / kTauObs, 0.0, 1.0);
                    if (wk <= 1e-6) continue;
                    const double gr = gamma_r_max * wk;
                    const cv::Vec3d& u = schur.u_cad[k];
                    for (int a = 0; a < 3; ++a) {
                        for (int b = 0; b < 3; ++b) {
                            Lambda_r(a, b) += gr * u[a] * u[b];
                        }
                    }
                }
                const cv::Vec3d rhs_r = Lambda_r * e_r_cad;
                for (int a = 0; a < 3; ++a) {
                    for (int b = 0; b < 3; ++b) {
                        JtJ(a, b) += Lambda_r(a, b);
                    }
                    Jtb(a, 0) += rhs_r[a];
                }
            }

            if (schur.obs_cam.valid && R_prior != nullptr && t_prior != nullptr && prior_trans_weight > 0.0) {
                const cv::Vec3d c_w_prior = (*R_prior) * cad_center + (*t_prior);
                const cv::Vec3d e_t_cad = cad_center - (R_icp * c_w_prior + t_icp);
                const double gamma_t_max = prior_trans_weight * std::max(24.0, static_cast<double>(n_corr));
                cv::Matx33d Lambda_t = cv::Matx33d::zeros();
                for (int k = 0; k < 3; ++k) {
                    const double wk = std::clamp(1.0 - schur.mu_t[k] / kTauObs, 0.0, 1.0);
                    if (wk <= 1e-6) continue;
                    const double gt = gamma_t_max * wk;
                    const cv::Vec3d& wv = schur.w_cad[k];
                    for (int a = 0; a < 3; ++a) {
                        for (int b = 0; b < 3; ++b) {
                            Lambda_t(a, b) += gt * wv[a] * wv[b];
                        }
                    }
                }
                const cv::Vec3d rhs_t = Lambda_t * e_t_cad;
                for (int a = 0; a < 3; ++a) {
                    for (int b = 0; b < 3; ++b) {
                        JtJ(a + 3, b + 3) += Lambda_t(a, b);
                    }
                    Jtb(a + 3, 0) += rhs_t[a];
                }
            }

            for (int d = 0; d < 6; ++d) JtJ(d, d) += 1e-5;

            cv::Matx61d delta;
            if (!cv::solve(JtJ, Jtb, delta, cv::DECOMP_CHOLESKY)) {
                if (!cv::solve(JtJ, Jtb, delta, cv::DECOMP_SVD)) break;
            }

            const cv::Vec3d d_w(delta(0, 0), delta(1, 0), delta(2, 0));
            const cv::Vec3d d_t(delta(3, 0), delta(4, 0), delta(5, 0));
            const double d_theta = cv::norm(d_w);

            cv::Matx33d d_R = cv::Matx33d::eye();
            if (d_theta > 1e-8) {
                const double clamp_th = std::min(d_theta, 0.25);
                d_R = so3Exp(d_w * (clamp_th / d_theta));
            }

            R_icp = d_R * R_icp;
            t_icp = d_R * t_icp + (cad_center - d_R * cad_center) + d_t;

            const double rmse = std::sqrt(sum_res / n_corr);
            if (cv::norm(d_t) < 1e-5 && d_theta < 1e-5) break;
            if (std::abs(rmse - prev_residual) / (prev_residual + 1e-10) < 1e-5) break;
            prev_residual = rmse;
        }
    }

    out_R = R_icp.t();
    out_t = -out_R * t_icp;
    if (out_obs != nullptr && has_last_schur) {
        *out_obs = last_schur.obs_cam;
        // Đồng bộ hướng trục sang tư thế cuối cùng out_R
        for (int k = 0; k < 3; ++k) {
            cv::Vec3d uc = out_R * last_schur.u_cad[k];
            const double un = cv::norm(uc);
            if (un > 1e-6) uc *= (1.0 / un);
            out_obs->rot_axes[k] = uc;

            cv::Vec3d wc = out_R * last_schur.w_cad[k];
            const double wn = cv::norm(wc);
            if (wn > 1e-6) wc *= (1.0 / wn);
            out_obs->trans_axes[k] = wc;
        }
        out_obs->weak_axis_cam = out_obs->rot_axes[2];
    }
}

cv::Vec3d computeVisibleSurfaceOffset(const cv::Matx33d& R,
                                      const cv::Vec3d& c_target,
                                      const cv::Vec3d& cad_mid,
                                      const std::vector<cv::Vec3f>& mesh_pts,
                                      const std::vector<cv::Vec3f>& mesh_normals)
{
    cv::Vec3d t_guess = c_target - R * cad_mid;
    if (mesh_pts.empty()) return t_guess;

    const cv::Vec3d view_dir = c_target * (1.0 / std::max(1e-6, cv::norm(c_target)));
    const size_t step = std::max<size_t>(1, mesh_pts.size() / 800);

    // Tìm độ sâu mặt trước gần camera nhất (min_proj) của mô hình CAD ở hướng xoay R
    double min_proj = 1e9, max_proj = -1e9;
    for (size_t i = 0; i < mesh_pts.size(); i += step) {
        const cv::Vec3d p_rot = R * (cv::Vec3d(mesh_pts[i]) - cad_mid);
        const double pr = p_rot.dot(view_dir);
        if (pr < min_proj) min_proj = pr;
        if (pr > max_proj) max_proj = pr;
    }
    const double front_shell_cutoff = min_proj + 0.42 * (max_proj - min_proj);

    cv::Vec3d vis_sum(0.0, 0.0, 0.0);
    int vis_cnt = 0;
    for (size_t i = 0; i < mesh_pts.size(); i += step) {
        const cv::Vec3d p_local(mesh_pts[i]);
        const cv::Vec3d p_rot = R * (p_local - cad_mid);
        if (p_rot.dot(view_dir) > front_shell_cutoff) continue; // Loại bỏ mặt lưng & vách sâu phía sau
        vis_sum += p_local;
        ++vis_cnt;
    }
    if (vis_cnt >= 10) {
        const cv::Vec3d vis_mean_local = vis_sum * (1.0 / static_cast<double>(vis_cnt));
        return c_target - R * vis_mean_local;
    }
    return t_guess;
}

cv::Vec3d computePcaSigmas(const std::vector<cv::Vec3d>& pts)
{
    if (pts.size() < 6) return cv::Vec3d(0.0, 0.0, 0.0);
    cv::Vec3d mean(0.0, 0.0, 0.0);
    for (const auto& p : pts) mean += p;
    mean *= (1.0 / static_cast<double>(pts.size()));

    cv::Matx33d cov = cv::Matx33d::zeros();
    for (const auto& p : pts) {
        const cv::Vec3d d = p - mean;
        cov += d * d.t();
    }
    cv::Mat eig_vals;
    cv::eigen(cv::Mat(cov), eig_vals);
    const double inv_n = 1.0 / static_cast<double>(pts.size());
    double s0 = std::sqrt(std::max(0.0, eig_vals.at<double>(0, 0) * inv_n));
    double s1 = std::sqrt(std::max(0.0, eig_vals.at<double>(1, 0) * inv_n));
    double s2 = std::sqrt(std::max(0.0, eig_vals.at<double>(2, 0) * inv_n));
    if (s0 < s1) std::swap(s0, s1);
    if (s1 < s2) std::swap(s1, s2);
    if (s0 < s1) std::swap(s0, s1);
    return cv::Vec3d(s0, s1, s2);
}

void computeSilhouetteAndEmptyBehind(const cv::Matx33d& R,
                                     const cv::Vec3d& t,
                                     const std::vector<cv::Vec3f>& mesh_pts,
                                     const cv::Mat& depth_z16,
                                     double fx,
                                     double fy,
                                     double cx,
                                     double cy,
                                     double diag,
                                     double& out_empty_behind_frac,
                                     double& out_ring_jump_frac,
                                     double& out_wide_out_frac,
                                     double& out_wide_convex_ratio,
                                     int& out_ring_tot)
{
    out_empty_behind_frac = 0.0;
    out_ring_jump_frac = 1.0;
    out_wide_out_frac = 1.0;
    out_wide_convex_ratio = 1.0;
    out_ring_tot = 0;

    if (depth_z16.empty() || depth_z16.type() != CV_16UC1 ||
        depth_z16.cols < 64 || depth_z16.rows < 64 || mesh_pts.empty()) {
        return;
    }

    const int sw = depth_z16.cols / 2;
    const int sh = depth_z16.rows / 2;
    const double hfx = fx * 0.5;
    const double hfy = fy * 0.5;
    const double hcx = cx * 0.5;
    const double hcy = cy * 0.5;

    cv::Mat mask(sh, sw, CV_8UC1, cv::Scalar(0));
    cv::Mat z_pred(sh, sw, CV_32FC1, cv::Scalar(1e6f));

    int min_x = sw, max_x = -1, min_y = sh, max_y = -1;
    const size_t stride = std::max<size_t>(1, mesh_pts.size() / 5000);
    for (size_t j = 0; j < mesh_pts.size(); j += stride) {
        const cv::Vec3d p_cam = R * cv::Vec3d(mesh_pts[j]) + t;
        if (p_cam[2] <= 0.10) continue;
        const int sx = static_cast<int>(std::round(hfx * p_cam[0] / p_cam[2] + hcx));
        const int sy = static_cast<int>(std::round(hfy * p_cam[1] / p_cam[2] + hcy));
        if (sx >= 1 && sx < sw - 1 && sy >= 1 && sy < sh - 1) {
            mask.at<uint8_t>(sy, sx) = 255;
            const float zf = static_cast<float>(p_cam[2]);
            if (zf < z_pred.at<float>(sy, sx)) {
                z_pred.at<float>(sy, sx) = zf;
            }
            if (sx < min_x) min_x = sx;
            if (sx > max_x) max_x = sx;
            if (sy < min_y) min_y = sy;
            if (sy > max_y) max_y = sy;
        }
    }

    if (max_x <= min_x || max_y <= min_y) return;

    const int pad_px = 14;
    const int rx0 = std::max(0, min_x - pad_px);
    const int ry0 = std::max(0, min_y - pad_px);
    const int rx1 = std::min(sw, max_x + pad_px + 1);
    const int ry1 = std::min(sh, max_y + pad_px + 1);
    const cv::Rect roi(rx0, ry0, rx1 - rx0, ry1 - ry0);
    if (roi.width < 6 || roi.height < 6) return;

    cv::Mat mask_roi = mask(roi);
    cv::Mat zp_roi = z_pred(roi);
    cv::Mat closed_roi, dil_roi, dil5_roi, dil17_roi;
    cv::Mat k3 = cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(3, 3));
    cv::Mat k5 = cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(5, 5));
    const int k_ring = (depth_z16.cols >= 1200) ? 9 : 7;
    const int k_wide = (depth_z16.cols >= 1200) ? 17 : 13;
    cv::Mat kr = cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(k_ring, k_ring));
    cv::Mat kw = cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(k_wide, k_wide));
    cv::dilate(mask_roi, closed_roi, k3);
    cv::erode(closed_roi, closed_roi, k3);
    cv::dilate(closed_roi, dil_roi, kr);
    cv::dilate(closed_roi, dil5_roi, k5);
    cv::dilate(closed_roi, dil17_roi, kw);
    cv::Mat ring_roi = dil_roi - closed_roi;
    cv::Mat wide_roi = dil17_roi - dil5_roi;

    const float empty_tol = static_cast<float>(std::clamp(0.11 * diag, 0.016, 0.035));
    const float jump_tol = static_cast<float>(std::clamp(0.075 * diag, 0.010, 0.024));

    auto nearestMaskZ = [&](int ly, int lx, int rad) -> float {
        float zr = 1e6f;
        int best_d2 = 9999;
        const int ny0 = std::max(0, ly - rad);
        const int ny1 = std::min(roi.height - 1, ly + rad);
        const int nx0 = std::max(0, lx - rad);
        const int nx1 = std::min(roi.width - 1, lx + rad);
        for (int ny = ny0; ny <= ny1; ++ny) {
            const uint8_t* nm = mask_roi.ptr<uint8_t>(ny);
            const float* nzp = zp_roi.ptr<float>(ny);
            const int dy = ny - ly;
            for (int nx = nx0; nx <= nx1; ++nx) {
                if (nm[nx] > 0) {
                    const int dx = nx - lx;
                    const int d2 = dx * dx + dy * dy;
                    if (d2 < best_d2) {
                        best_d2 = d2;
                        zr = nzp[nx];
                    }
                }
            }
        }
        return zr;
    };

    int z_tot = 0;
    int z_empty = 0;
    int r_tot = 0;
    int r_jump = 0;
    int w_tot = 0;
    int w_out = 0;
    int w_in = 0;

    for (int ly = 0; ly < roi.height; ++ly) {
        const int sy = ry0 + ly;
        const int py = sy * 2;
        if (py < 0 || py >= depth_z16.rows) continue;
        const uint16_t* dep_row = depth_z16.ptr<uint16_t>(py);
        const uint8_t* m_row = mask_roi.ptr<uint8_t>(ly);
        const uint8_t* r_row = ring_roi.ptr<uint8_t>(ly);
        const uint8_t* w_row = wide_roi.ptr<uint8_t>(ly);
        const float* zp_row = zp_roi.ptr<float>(ly);

        for (int lx = 0; lx < roi.width; ++lx) {
            const int sx = rx0 + lx;
            const int px = sx * 2;
            if (px < 0 || px >= depth_z16.cols) continue;
            const uint16_t d = dep_row[px];
            if (m_row[lx] > 0 && d > 0) {
                const float z_obs = static_cast<float>(d) * 0.001f;
                ++z_tot;
                if (z_obs > zp_row[lx] + empty_tol) {
                    ++z_empty;
                }
            } else {
                const bool in_near = (r_row[lx] > 0);
                const bool in_wide = (w_row[lx] > 0);
                if (!in_near && !in_wide) continue;
                const float zr = nearestMaskZ(ly, lx, in_wide ? 8 : 5);
                if (zr >= 1e5f) continue;

                if (in_near) {
                    ++r_tot;
                    if (d == 0 || std::abs(static_cast<float>(d) * 0.001f - zr) > jump_tol) {
                        ++r_jump;
                    }
                }
                if (in_wide) {
                    ++w_tot;
                    if (d == 0) {
                        ++w_out;
                    } else {
                        const float diff = static_cast<float>(d) * 0.001f - zr;
                        if (diff > jump_tol) ++w_out;
                        else if (diff < -jump_tol) ++w_in;
                    }
                }
            }
        }
    }

    if (z_tot >= 20) {
        out_empty_behind_frac = static_cast<double>(z_empty) / static_cast<double>(z_tot);
    }
    out_ring_tot = r_tot;
    if (r_tot > 0) {
        out_ring_jump_frac = static_cast<double>(r_jump) / static_cast<double>(r_tot);
    }
    if (w_tot >= 40) {
        out_wide_out_frac = static_cast<double>(w_out) / static_cast<double>(w_tot);
        const int w_noncop = w_out + w_in;
        out_wide_convex_ratio = (w_noncop >= 20) ? (static_cast<double>(w_out) / static_cast<double>(w_noncop)) : out_wide_out_frac;
    }
}
} // anonymous namespace

UniversalPoseEstimator::UniversalPoseEstimator()
    : _ort_env(ORT_LOGGING_LEVEL_WARNING, "TMCAD_UniversalPose"),
      _ort_mem_info(Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault))
{
    _symmetry_matrices.push_back(cv::Matx33d::eye());
}

UniversalPoseEstimator::~UniversalPoseEstimator()
{
    _ort_session.reset();
}

bool UniversalPoseEstimator::initialize(const std::string& onnx_or_model_dir)
{
    std::string req = onnx_or_model_dir;
    if (req.empty()) {
        const char* env_model = std::getenv("TMCAD_ONNX_MODEL");
        if (env_model && env_model[0] != '\0') {
            req = std::string(env_model);
        } else {
            req = "TABLE-DEMO";
        }
    }

    // 1. Dynamically discover any .onnx file in the provided path or models/ directory
    std::vector<std::string> candidates;
    if (!req.empty()) {
        if (fileExists(req) && req.size() > 5 && req.substr(req.size() - 5) == ".onnx") {
            candidates.push_back(req);
        } else {
            candidates.push_back(req + ".onnx");
            candidates.push_back("models/" + req + ".onnx");
            candidates.push_back("deploy_orange_pi_5b/" + req + "/" + req + ".onnx");
            candidates.push_back(req + "/model_obs_npu.onnx");
        }
    }

    // Scan models/ folder dynamically for any available .onnx if req was not explicitly found
    if (std::filesystem::exists("models") && std::filesystem::is_directory("models")) {
        for (const auto& entry : std::filesystem::directory_iterator("models")) {
            if (entry.path().extension() == ".onnx") {
                candidates.push_back(entry.path().string());
            }
        }
    }

    for (const auto& cand : candidates) {
        if (fileExists(cand) && loadModelOnnx(cand)) {
            return true;
        }
    }

    std::cerr << "[UniversalPoseEstimator] No valid .onnx model found for request: " << req << std::endl;
    return false;
}

static void filterCleanCadFeatureEdges(std::vector<FeatureEdge3D>& edges,
                                       const cv::Vec3d& cad_min,
                                       const cv::Vec3d& cad_max,
                                       bool is_floor_standing)
{
    if (edges.size() <= 4) return;
    const double model_diag = std::max(0.05, cv::norm(cad_max - cad_min));
    const float perp_tol = static_cast<float>(std::clamp(0.004 * model_diag, 0.0015, 0.006));
    const float gap_tol = static_cast<float>(std::clamp(0.012 * model_diag, 0.004, 0.020));
    const float min_keep = static_cast<float>(std::clamp(0.018 * model_diag, 0.005, 0.030));

    // 1. Collinear Line Welding (gộp các đoạn thẳng đồng tuyến bị cắt vụn bởi lưới STL)
    std::vector<FeatureEdge3D> segs = std::move(edges);
    std::sort(segs.begin(), segs.end(), [](const FeatureEdge3D& a, const FeatureEdge3D& b) {
        return a.length_m > b.length_m;
    });

    std::vector<bool> merged(segs.size(), false);
    std::vector<FeatureEdge3D> welded;
    welded.reserve(segs.size());

    const float main_min_len = is_floor_standing
        ? std::max(min_keep, static_cast<float>(model_diag * 0.065))
        : min_keep;
    const float foot_min_len = std::max(min_keep, static_cast<float>(model_diag * 0.028));
    const float foot_zone_z = static_cast<float>(cad_min[2] + (cad_max[2] - cad_min[2]) * 0.14);

    for (size_t i = 0; i < segs.size(); ++i) {
        if (merged[i]) continue;
        merged[i] = true;

        cv::Vec3f a = segs[i].p0;
        cv::Vec3f b = segs[i].p1;
        cv::Vec3f dir = b - a;
        float len = static_cast<float>(cv::norm(dir));
        if (len < 1e-4f) continue;
        dir *= (1.0f / len);

        bool grew = true;
        while (grew) {
            grew = false;
            for (size_t j = i + 1; j < segs.size(); ++j) {
                if (merged[j]) continue;
                cv::Vec3f dj = segs[j].p1 - segs[j].p0;
                const float lj = segs[j].length_m;
                if (lj < 1e-4f) continue;
                dj *= (1.0f / lj);
                if (std::abs(dir.dot(dj)) < 0.996f) continue;

                const cv::Vec3f diff = segs[j].p0 - a;
                const cv::Vec3f perp = diff - dir * diff.dot(dir);
                if (cv::norm(perp) > perp_tol) continue;

                float tj0 = (segs[j].p0 - a).dot(dir);
                float tj1 = (segs[j].p1 - a).dot(dir);
                if (tj0 > tj1) std::swap(tj0, tj1);

                if (tj1 >= -gap_tol && tj0 <= len + gap_tol) {
                    const float new_min = std::min(0.0f, tj0);
                    const float new_max = std::max(len, tj1);
                    b = a + dir * new_max;
                    a = a + dir * new_min;
                    len = new_max - new_min;
                    merged[j] = true;
                    grew = true;
                }
            }
        }

        const bool is_foot_edge = is_floor_standing && (std::min(a[2], b[2]) <= foot_zone_z);
        const float req_len = is_foot_edge ? foot_min_len : main_min_len;
        if (len >= req_len) {
            welded.push_back(FeatureEdge3D{a, b, segs[i].n0, segs[i].n1, len});
        }
    }

    if (!is_floor_standing) {
        edges = std::move(welded);
        return;
    }

    // 2. 2D Cross-Section Corner Hull (khử rãnh T-slot và giữ 4 cạnh biên ngoài cho kết cấu đứng sàn)
    std::sort(welded.begin(), welded.end(), [](const FeatureEdge3D& e1, const FeatureEdge3D& e2) {
        return e1.length_m > e2.length_m;
    });

    std::vector<bool> grouped(welded.size(), false);
    std::vector<FeatureEdge3D> clean_edges;
    clean_edges.reserve(welded.size());
    const float beam_cluster_radius = static_cast<float>(model_diag * 0.050);
    const float dup_perp_tol = static_cast<float>(std::clamp(0.006 * model_diag, 0.002, 0.010));
    const float corner_pad = static_cast<float>(0.003 * model_diag);

    for (size_t i = 0; i < welded.size(); ++i) {
        if (grouped[i]) continue;
        grouped[i] = true;

        const auto& seed = welded[i];
        cv::Vec3f dir = seed.p1 - seed.p0;
        dir *= (1.0f / std::max(1e-5f, seed.length_m));
        if (dir[0] + dir[1] + dir[2] < 0.0f) dir = -dir;

        const cv::Vec3f origin = 0.5f * (seed.p0 + seed.p1);
        std::vector<size_t> cluster = {i};

        for (size_t j = i + 1; j < welded.size(); ++j) {
            if (grouped[j]) continue;
            cv::Vec3f dj = welded[j].p1 - welded[j].p0;
            dj *= (1.0f / std::max(1e-5f, welded[j].length_m));
            if (std::abs(dir.dot(dj)) < 0.992f) continue;

            const cv::Vec3f mid_j = 0.5f * (welded[j].p0 + welded[j].p1);
            const cv::Vec3f diff = mid_j - origin;
            const float axial = std::abs(diff.dot(dir));
            const cv::Vec3f perp = diff - dir * diff.dot(dir);

            if (cv::norm(perp) <= beam_cluster_radius &&
                axial <= 0.60f * (seed.length_m + welded[j].length_m)) {
                grouped[j] = true;
                cluster.push_back(j);
            }
        }

        if (cluster.size() <= 2) {
            for (size_t idx : cluster) clean_edges.push_back(welded[idx]);
            continue;
        }

        const cv::Vec3f ref_up = (std::abs(dir[2]) < 0.85f) ? cv::Vec3f(0, 0, 1) : cv::Vec3f(1, 0, 0);
        cv::Vec3f u_axis = dir.cross(ref_up);
        u_axis *= (1.0f / std::max(1e-6f, static_cast<float>(cv::norm(u_axis))));
        cv::Vec3f v_axis = dir.cross(u_axis);
        v_axis *= (1.0f / std::max(1e-6f, static_cast<float>(cv::norm(v_axis))));

        float u_min = 1e9f, u_max = -1e9f, v_min = 1e9f, v_max = -1e9f;
        std::vector<cv::Vec2f> uv_coords(cluster.size());
        for (size_t c = 0; c < cluster.size(); ++c) {
            const auto& e = welded[cluster[c]];
            const cv::Vec3f mid = 0.5f * (e.p0 + e.p1) - origin;
            const float u = mid.dot(u_axis);
            const float v = mid.dot(v_axis);
            uv_coords[c] = cv::Vec2f(u, v);
            u_min = std::min(u_min, u);
            u_max = std::max(u_max, u);
            v_min = std::min(v_min, v);
            v_max = std::max(v_max, v);
        }

        const float span_u = u_max - u_min;
        const float span_v = v_max - v_min;
        const cv::Vec2f corners_2d[4] = {
            cv::Vec2f(u_min, v_min), cv::Vec2f(u_max, v_min),
            cv::Vec2f(u_max, v_max), cv::Vec2f(u_min, v_max)
        };

        std::vector<size_t> selected_in_cluster;
        for (int cor = 0; cor < 4; ++cor) {
            int best_c = -1;
            float best_score = 1e9f;
            for (size_t c = 0; c < cluster.size(); ++c) {
                const float dist_corner = static_cast<float>(cv::norm(uv_coords[c] - corners_2d[cor]));
                if (dist_corner > 0.32f * std::max(span_u, span_v) + corner_pad) continue;
                const float score = dist_corner - 0.015f * welded[cluster[c]].length_m;
                if (score < best_score) {
                    best_score = score;
                    best_c = static_cast<int>(c);
                }
            }
            if (best_c >= 0) {
                const size_t chosen_idx = cluster[best_c];
                bool dup = false;
                for (size_t prev_idx : selected_in_cluster) {
                    if (prev_idx == chosen_idx) { dup = true; break; }
                    const cv::Vec3f d_mid = 0.5f * (welded[chosen_idx].p0 + welded[chosen_idx].p1) -
                                            0.5f * (welded[prev_idx].p0 + welded[prev_idx].p1);
                    const cv::Vec3f perp = d_mid - dir * d_mid.dot(dir);
                    if (cv::norm(perp) < dup_perp_tol) { dup = true; break; }
                }
                if (!dup) selected_in_cluster.push_back(chosen_idx);
            }
        }

        for (size_t idx : selected_in_cluster) {
            clean_edges.push_back(welded[idx]);
        }
    }

    edges = std::move(clean_edges);
}

bool UniversalPoseEstimator::loadModelOnnx(const std::string& onnx_path)
{
    if (!fileExists(onnx_path)) return false;

    try {
        const unsigned hw_threads = std::max(2u, std::thread::hardware_concurrency() / 2);
        Ort::SessionOptions opts;
        opts.SetIntraOpNumThreads(static_cast<int>(hw_threads));
        opts.SetInterOpNumThreads(1);
        opts.AddConfigEntry("session.intra_op.allow_spinning", "0");
        opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);

        const char* force_cpu = std::getenv("Z2C_FORCE_CPU");
        const bool want_cuda = !(force_cpu && std::string(force_cpu) == "1");
        bool cuda_ok = false;
        if (want_cuda) {
            try {
                OrtCUDAProviderOptions cuda_opts;
                cuda_opts.device_id = 0;
                cuda_opts.cudnn_conv_algo_search = OrtCudnnConvAlgoSearchHeuristic;
                cuda_opts.do_copy_in_default_stream = 1;
                opts.AppendExecutionProvider_CUDA(cuda_opts);
                cuda_ok = true;
            } catch (const std::exception& e) {
                std::cerr << "[UniversalPoseEstimator] CUDA EP unavailable (" << e.what() << "), falling back to CPU.\n";
            }
        }
        try {
            _ort_session = std::make_unique<Ort::Session>(_ort_env, onnx_path.c_str(), opts);
        } catch (const std::exception& e) {
            if (!cuda_ok) throw;
            std::cerr << "[UniversalPoseEstimator] CUDA session failed (" << e.what() << "), retrying on CPU.\n";
            Ort::SessionOptions cpu_opts;
            cpu_opts.SetIntraOpNumThreads(static_cast<int>(hw_threads));
            cpu_opts.SetInterOpNumThreads(1);
            cpu_opts.AddConfigEntry("session.intra_op.allow_spinning", "0");
            cpu_opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
            _ort_session = std::make_unique<Ort::Session>(_ort_env, onnx_path.c_str(), cpu_opts);
        }
        _ort_loaded = true;
        _loaded_onnx_path = onnx_path;
        _model_name = extractStem(onnx_path);

        if (_model_name == "model_obs_npu" || _model_name == "model_obs_backbone") {
            auto parent = std::filesystem::path(onnx_path).parent_path().filename().string();
            if (!parent.empty() && parent != "models") _model_name = parent;
        }

        // Reset cached CAD buffers before unpacking new model
        _cad_descriptors.clear();
        _cad_centroids.clear();
        _mesh_pts.clear();
        _mesh_normals.clear();
        _mesh_colors_rgb.clear();
        _has_surface_colors = false;
        _cad_feature_edges.clear();
        _cad_top_polygon.clear();
        _cad_foot_centers.clear();
        _meta_unpacked = false;
        _symmetry_code = 0;
        _real_bounding_diag_m = 0.0;
        _is_floor_standing = false;
        _enable_2d_frame_anchor = false;
        _initialized = false;
        _last_valid_depth_pts = 0;
        _last_floor_locked = false;
        _last_floor_pitch_deg = 0.0;
        _last_sparse_depth_fallback = false;
        _last_ai_latency_ms = 0.0;
        _last_solve_latency_ms = 0.0;
        _last_total_latency_ms = 0.0;
        _last_segmented_points.clear();
        _mask_matcher.clearTemplates();
        resetTemporalTrack();

        if (unpackBlackBoxOnnx()) {
            unpackBlackBoxOnnxMetadata();

            // Auto-load Shared 2D Vision Backbones (FastSAM + DINOv2) & Per-CAD Multi-View Templates
            std::vector<std::filesystem::path> ancestor_roots;
            {
                std::filesystem::path onnx_p = std::filesystem::absolute(onnx_path);
                std::filesystem::path cur = onnx_p.parent_path();
                for (int up = 0; up < 5 && !cur.empty(); ++up) {
                    ancestor_roots.push_back(cur);
                    if (!cur.has_parent_path() || cur.parent_path() == cur) break;
                    cur = cur.parent_path();
                }

                std::vector<std::filesystem::path> shared_dirs;
                shared_dirs.push_back(onnx_p.parent_path() / "shared");
                for (const auto& anc : ancestor_roots) {
                    shared_dirs.push_back(anc / "models" / "shared");
                }
                shared_dirs.push_back(std::filesystem::path("models") / "shared");
                for (const auto& sd : shared_dirs) {
                    const std::string fs_p = (sd / "fastsam_s.onnx").string();
                    const std::string dn_p = (sd / "dinov2_vits14.onnx").string();
                    if (fileExists(fs_p) && fileExists(dn_p)) {
                        _mask_matcher.initBackbones(fs_p, dn_p);
                        break;
                    }
                }
                std::vector<std::string> tpl_cands = {
                    (onnx_p.parent_path() / (_model_name + "_templates.bin")).string()
                };
                for (const auto& anc : ancestor_roots) {
                    tpl_cands.push_back((anc / "models" / (_model_name + "_templates.bin")).string());
                    tpl_cands.push_back((anc / "output" / "cad2pose" / "onnx_models" / (_model_name + "_templates.bin")).string());
                }
                tpl_cands.push_back("models/" + _model_name + "_templates.bin");
                for (const auto& tp : tpl_cands) {
                    if (fileExists(tp) && _mask_matcher.loadTemplates(tp)) {
                        break;
                    }
                }
            }

            // Auto-discover optional <CAD_NAME>_profile.json for adaptive solver hints
            std::filesystem::path onnx_p = std::filesystem::absolute(onnx_path);
            std::vector<std::string> profile_cands = {
                (onnx_p.parent_path() / (_model_name + "_profile.json")).string(),
                "output/cad2pose/cad_assets/" + _model_name + "/" + _model_name + "_profile.json",
                "CAD_DATA/" + _model_name + "/" + _model_name + "_profile.json",
                "configs/" + _model_name + "_profile.json"
            };
            for (const auto& anc : ancestor_roots) {
                profile_cands.push_back((anc / "output" / "cad2pose" / "cad_assets" / _model_name / (_model_name + "_profile.json")).string());
                profile_cands.push_back((anc / "CAD_DATA" / _model_name / (_model_name + "_profile.json")).string());
                profile_cands.push_back((anc / "configs" / (_model_name + "_profile.json")).string());
            }
            for (const auto& prof : profile_cands) {
                if (fileExists(prof) && loadUniversalProfile(prof)) {
                    break;
                }
            }

            if (_symmetry_code == 0) {
                std::vector<std::string> sym_cands = {
                    (onnx_p.parent_path() / (_model_name + "_symmetry.json")).string(),
                    "output/cad2pose/cad_assets/" + _model_name + "/" + _model_name + "_symmetry.json",
                    "CAD_DATA/" + _model_name + "/" + _model_name + "_symmetry.json"
                };
                for (const auto& anc : ancestor_roots) {
                    sym_cands.push_back((anc / "output" / "cad2pose" / "cad_assets" / _model_name / (_model_name + "_symmetry.json")).string());
                    sym_cands.push_back((anc / "CAD_DATA" / _model_name / (_model_name + "_symmetry.json")).string());
                }
                for (const auto& sym_p : sym_cands) {
                    if (fileExists(sym_p)) {
                        std::ifstream sifs(sym_p);
                        std::stringstream sss;
                        sss << sifs.rdbuf();
                        const std::string sc = sss.str();
                        if (sc.find("C4") != std::string::npos || sc.find("D2") != std::string::npos) {
                            _symmetry_code = 2;
                        } else if (sc.find("C2") != std::string::npos || sc.find("\"is_symmetric\": true") != std::string::npos) {
                            _symmetry_code = 1;
                        }
                        break;
                    }
                }
            }

            filterCleanCadFeatureEdges(_cad_feature_edges, _cad_min, _cad_max, _is_floor_standing);
            detectSo2RotationalSymmetry();
            std::vector<cv::Matx33d> tracker_syms = _symmetry_matrices;
            if (_has_surface_colors) {
                tracker_syms = {cv::Matx33d::eye()};
            } else if (_is_so2_rot_symmetric && _so2_sym_axis >= 0 && _so2_sym_axis < 3) {
                tracker_syms.clear();
                tracker_syms.reserve(36);
                cv::Vec3d sym_ax(0.0, 0.0, 0.0);
                sym_ax[_so2_sym_axis] = 1.0;
                for (int deg = 0; deg < 360; deg += 10) {
                    tracker_syms.push_back(axisAngleToMat33(sym_ax, static_cast<double>(deg) * kPi / 180.0));
                }
            }
            _tracker_symmetry_matrices = tracker_syms;
            _tracker.configure(_real_bounding_diag_m, _cad_min, _cad_max, _is_floor_standing, tracker_syms);
            _multi_trackers.clear();
            _multi_discovery_counter = 0;

            _initialized = true;
            std::cout << "[UniversalPoseEstimator] Ready with Black-Box ONNX (" << _model_name
                      << ") | Mode: " << (_is_floor_standing ? "FLOOR_STANDING" : "FREE_6DOF")
                      << " | Diag: " << _real_bounding_diag_m << " m"
                      << " | CAD Pts: " << _cad_centroids.size()
                      << " | Surf Pts: " << _mesh_pts.size()
                      << " | Edges: " << _cad_feature_edges.size()
                      << " | SymMats: " << _symmetry_matrices.size()
                      << " | ColorSurf: " << (_has_surface_colors ? "YES" : "NO")
                      << " | SO2Sym: " << (_is_so2_rot_symmetric ? ("YES(ax=" + std::to_string(_so2_sym_axis) + ")") : "NO")
                      << std::endl;
            return true;
        }
    } catch (const std::exception& e) {
        std::cerr << "[UniversalPoseEstimator] ONNX load error: " << e.what() << std::endl;
        _ort_loaded = false;
    }
    return false;
}

bool UniversalPoseEstimator::unpackBlackBoxOnnx()
{
    if (!_ort_loaded || !_ort_session) return false;
    const size_t num_outputs = _ort_session->GetOutputCount();
    if (num_outputs < 5) return false;

    Ort::AllocatorWithDefaultOptions alloc;
    auto in_name_ptr = _ort_session->GetInputNameAllocated(0, alloc);
    const char* in_names[] = {in_name_ptr.get()};

    // Map all available ONNX outputs by exact tensor name (schema-agnostic & future-proof)
    std::vector<Ort::AllocatedStringPtr> out_name_ptrs;
    std::vector<const char*> out_names;
    std::unordered_map<std::string, size_t> name_to_idx;
    out_name_ptrs.reserve(num_outputs);
    out_names.reserve(num_outputs);

    for (size_t i = 0; i < num_outputs; ++i) {
        out_name_ptrs.push_back(_ort_session->GetOutputNameAllocated(i, alloc));
        const char* name_cstr = out_name_ptrs.back().get();
        out_names.push_back(name_cstr);
        name_to_idx[std::string(name_cstr)] = i;
    }

    // Determine expected observation point count from ONNX input shape if fixed
    {
        auto in_shape = _ort_session->GetInputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();
        if (in_shape.size() == 3 && in_shape[1] > 0) {
            _num_obs_points = static_cast<size_t>(in_shape[1]);
        }
    }

    std::vector<float> dummy_in(_num_obs_points * 3, 0.0f);
    std::array<int64_t, 3> in_shape{1, static_cast<int64_t>(_num_obs_points), 3};
    Ort::Value in_tensor = Ort::Value::CreateTensor<float>(
        _ort_mem_info, dummy_in.data(), dummy_in.size(), in_shape.data(), in_shape.size());

    auto outs = _ort_session->Run(Ort::RunOptions{nullptr}, in_names, &in_tensor, 1,
                                  out_names.data(), out_names.size());

    auto findOut = [&](const std::string& key) -> const Ort::Value* {
        auto it = name_to_idx.find(key);
        if (it != name_to_idx.end() && it->second < outs.size()) {
            return &outs[it->second];
        }
        return nullptr;
    };

    // 1. cad_descriptors: (M, D)
    if (const Ort::Value* v = findOut("cad_descriptors")) {
        auto shape = v->GetTensorTypeAndShapeInfo().GetShape();
        const float* ptr = v->GetTensorData<float>();
        if (shape.size() == 2 && shape[0] > 0 && shape[1] > 0 && ptr) {
            _num_cad_samples = static_cast<size_t>(shape[0]);
            _desc_dim = static_cast<size_t>(shape[1]);
            _cad_descriptors.assign(ptr, ptr + _num_cad_samples * _desc_dim);
        }
    }

    // 2. cad_centroids: (M, 3)
    if (const Ort::Value* v = findOut("cad_centroids")) {
        auto shape = v->GetTensorTypeAndShapeInfo().GetShape();
        const float* ptr = v->GetTensorData<float>();
        if (shape.size() == 2 && shape[1] == 3 && ptr) {
            size_t m = static_cast<size_t>(shape[0]);
            _cad_centroids.resize(m);
            for (size_t i = 0; i < m; ++i) {
                _cad_centroids[i] = cv::Vec3f(ptr[i * 3 + 0], ptr[i * 3 + 1], ptr[i * 3 + 2]);
            }
        }
    }

    // 3. cad_surface_pts & cad_surface_normals: (N_surf, 3)
    if (const Ort::Value* vp = findOut("cad_surface_pts")) {
        auto shape_p = vp->GetTensorTypeAndShapeInfo().GetShape();
        const float* p_ptr = vp->GetTensorData<float>();
        const Ort::Value* vn = findOut("cad_surface_normals");
        const float* n_ptr = vn ? vn->GetTensorData<float>() : nullptr;
        if (shape_p.size() == 2 && shape_p[1] == 3 && p_ptr) {
            size_t n_surf = static_cast<size_t>(shape_p[0]);
            _mesh_pts.resize(n_surf);
            _mesh_normals.resize(n_surf);
            for (size_t i = 0; i < n_surf; ++i) {
                _mesh_pts[i] = cv::Vec3f(p_ptr[i * 3 + 0], p_ptr[i * 3 + 1], p_ptr[i * 3 + 2]);
                if (n_ptr) {
                    _mesh_normals[i] = cv::Vec3f(n_ptr[i * 3 + 0], n_ptr[i * 3 + 1], n_ptr[i * 3 + 2]);
                } else {
                    _mesh_normals[i] = cv::Vec3f(0.0f, 0.0f, 1.0f);
                }
            }
        }
    }

    // 3b. Optional cad_surface_colors: (N_surf, 3) RGB in [0, 1], or -1 if uncolored
    _mesh_colors_rgb.clear();
    _has_surface_colors = false;
    if (const Ort::Value* vc = findOut("cad_surface_colors")) {
        auto shape_c = vc->GetTensorTypeAndShapeInfo().GetShape();
        const float* c_ptr = vc->GetTensorData<float>();
        if (shape_c.size() == 2 && shape_c[1] == 3 && c_ptr &&
            static_cast<size_t>(shape_c[0]) == _mesh_pts.size() && !_mesh_pts.empty()) {
            _mesh_colors_rgb.resize(_mesh_pts.size());
            double mean_rgb[3] = {0.0, 0.0, 0.0};
            size_t valid_cols = 0;
            for (size_t i = 0; i < _mesh_pts.size(); ++i) {
                const float r = c_ptr[i * 3 + 0];
                const float g = c_ptr[i * 3 + 1];
                const float b = c_ptr[i * 3 + 2];
                _mesh_colors_rgb[i] = cv::Vec3f(r, g, b);
                if (r >= 0.0f && g >= 0.0f && b >= 0.0f) {
                    mean_rgb[0] += r;
                    mean_rgb[1] += g;
                    mean_rgb[2] += b;
                    ++valid_cols;
                }
            }
            if (valid_cols >= 64) {
                mean_rgb[0] /= static_cast<double>(valid_cols);
                mean_rgb[1] /= static_cast<double>(valid_cols);
                mean_rgb[2] /= static_cast<double>(valid_cols);
                double var_rgb[3] = {0.0, 0.0, 0.0};
                for (size_t i = 0; i < _mesh_pts.size(); ++i) {
                    const auto& c = _mesh_colors_rgb[i];
                    if (c[0] >= 0.0f && c[1] >= 0.0f && c[2] >= 0.0f) {
                        var_rgb[0] += (c[0] - mean_rgb[0]) * (c[0] - mean_rgb[0]);
                        var_rgb[1] += (c[1] - mean_rgb[1]) * (c[1] - mean_rgb[1]);
                        var_rgb[2] += (c[2] - mean_rgb[2]) * (c[2] - mean_rgb[2]);
                    }
                }
                const double max_std = std::sqrt(
                    std::max({var_rgb[0], var_rgb[1], var_rgb[2]}) / static_cast<double>(valid_cols));
                _has_surface_colors = (max_std >= 0.045);
            }
            if (!_has_surface_colors) {
                _mesh_colors_rgb.clear();
            }
        }
    }

    // 4. cad_feature_edges (E, 13) [p0(3), p1(3), n0(3), n1(3), len] or cad_wireframe_edges (E, 6)
    if (const Ort::Value* v = findOut("cad_feature_edges")) {
        auto shape = v->GetTensorTypeAndShapeInfo().GetShape();
        const float* e_ptr = v->GetTensorData<float>();
        if (shape.size() == 2 && e_ptr) {
            size_t n_edges = static_cast<size_t>(shape[0]);
            size_t cols = static_cast<size_t>(shape[1]);
            _cad_feature_edges.clear();
            _cad_feature_edges.reserve(n_edges);
            if (cols >= 13) {
                for (size_t i = 0; i < n_edges; ++i) {
                    const float* r = e_ptr + i * cols;
                    cv::Vec3f p0(r[0], r[1], r[2]);
                    cv::Vec3f p1(r[3], r[4], r[5]);
                    cv::Vec3f n0(r[6], r[7], r[8]);
                    cv::Vec3f n1(r[9], r[10], r[11]);
                    float len = r[12];
                    if (len <= 1e-5f) len = static_cast<float>(cv::norm(p1 - p0));
                    if (len > 1e-4f) {
                        _cad_feature_edges.push_back(FeatureEdge3D{p0, p1, n0, n1, len});
                    }
                }
            } else if (cols >= 6) {
                for (size_t i = 0; i < n_edges; ++i) {
                    const float* r = e_ptr + i * cols;
                    cv::Vec3f p0(r[0], r[1], r[2]);
                    cv::Vec3f p1(r[3], r[4], r[5]);
                    float len = static_cast<float>(cv::norm(p1 - p0));
                    if (len > 1e-4f) {
                        _cad_feature_edges.push_back(FeatureEdge3D{p0, p1, {0, 0, 1}, {0, 0, 1}, len});
                    }
                }
            }
        }
    } else if (const Ort::Value* vw = findOut("cad_wireframe_edges")) {
        auto shape = vw->GetTensorTypeAndShapeInfo().GetShape();
        const float* e_ptr = vw->GetTensorData<float>();
        if (shape.size() >= 2 && e_ptr) {
            size_t n_edges = static_cast<size_t>(shape[0]);
            _cad_feature_edges.clear();
            _cad_feature_edges.reserve(n_edges);
            for (size_t i = 0; i < n_edges; ++i) {
                cv::Vec3f p0(e_ptr[i * 6 + 0], e_ptr[i * 6 + 1], e_ptr[i * 6 + 2]);
                cv::Vec3f p1(e_ptr[i * 6 + 3], e_ptr[i * 6 + 4], e_ptr[i * 6 + 5]);
                float len = static_cast<float>(cv::norm(p1 - p0));
                if (len > 1e-4f) {
                    _cad_feature_edges.push_back(FeatureEdge3D{p0, p1, {0, 0, 1}, {0, 0, 1}, len});
                }
            }
        }
    }

    // 5. cad_top_poly & cad_foot_centers
    if (const Ort::Value* v = findOut("cad_top_poly")) {
        auto shape = v->GetTensorTypeAndShapeInfo().GetShape();
        const float* ptr = v->GetTensorData<float>();
        if (shape.size() == 2 && shape[1] == 3 && ptr) {
            size_t n = static_cast<size_t>(shape[0]);
            _cad_top_polygon.resize(n);
            for (size_t i = 0; i < n; ++i) {
                _cad_top_polygon[i] = cv::Vec3f(ptr[i * 3 + 0], ptr[i * 3 + 1], ptr[i * 3 + 2]);
            }
        }
    }
    if (const Ort::Value* v = findOut("cad_foot_centers")) {
        auto shape = v->GetTensorTypeAndShapeInfo().GetShape();
        const float* ptr = v->GetTensorData<float>();
        if (shape.size() == 2 && shape[1] == 3 && ptr) {
            size_t n = static_cast<size_t>(shape[0]);
            _cad_foot_centers.resize(n);
            for (size_t i = 0; i < n; ++i) {
                _cad_foot_centers[i] = cv::Vec3f(ptr[i * 3 + 0], ptr[i * 3 + 1], ptr[i * 3 + 2]);
            }
        }
    }

    // 6. cad_meta (16,) from export_hierarchy_onnx.py (canonical schema)
    if (const Ort::Value* v = findOut("cad_meta")) {
        auto count = v->GetTensorTypeAndShapeInfo().GetElementCount();
        const float* ptr = v->GetTensorData<float>();
        if (count >= 12 && ptr) {
            _cad_min = cv::Vec3d(ptr[0], ptr[1], ptr[2]);
            _cad_max = cv::Vec3d(ptr[3], ptr[4], ptr[5]);
            _half_w  = static_cast<double>(ptr[6]);
            _half_l  = static_cast<double>(ptr[7]);
            _top_z   = static_cast<double>(ptr[8]);
            _bot_z   = static_cast<double>(ptr[9]);
            _symmetry_code = static_cast<int>(std::round(ptr[10]));
            _is_floor_standing = (ptr[11] > 0.5f);
            _enable_2d_frame_anchor = _is_floor_standing;
            _meta_unpacked = true;
        }
    } else {
        // Optional fallback schema: cad_bbox_bounds + object_meta_flags
        if (const Ort::Value* vb = findOut("cad_bbox_bounds")) {
            auto count = vb->GetTensorTypeAndShapeInfo().GetElementCount();
            const float* b_ptr = vb->GetTensorData<float>();
            if (count >= 6 && b_ptr) {
                _cad_min = cv::Vec3d(b_ptr[0], b_ptr[1], b_ptr[2]);
                _cad_max = cv::Vec3d(b_ptr[3], b_ptr[4], b_ptr[5]);
                _meta_unpacked = true;
            }
        }
        if (const Ort::Value* vm = findOut("object_meta_flags")) {
            auto count = vm->GetTensorTypeAndShapeInfo().GetElementCount();
            const float* m_ptr = vm->GetTensorData<float>();
            if (count >= 2 && m_ptr) {
                _is_floor_standing = (m_ptr[0] > 0.5f);
                _real_bounding_diag_m = static_cast<double>(m_ptr[1]);
                _meta_unpacked = true;
            }
        }
    }

    // Optional symmetry_matrices output (K, 3, 3) or (K, 4, 4); fallback synthesize from _symmetry_code
    _symmetry_matrices.clear();
    if (const Ort::Value* vsym = findOut("symmetry_matrices")) {
        auto s_shape = vsym->GetTensorTypeAndShapeInfo().GetShape();
        auto s_count = vsym->GetTensorTypeAndShapeInfo().GetElementCount();
        const float* sp = vsym->GetTensorData<float>();
        if (sp && s_count >= 9) {
            const size_t stride = (s_shape.size() >= 3 && s_shape[1] == 4 && s_shape[2] == 4) ? 16 : 9;
            const size_t K = static_cast<size_t>(s_count) / stride;
            for (size_t k = 0; k < K; ++k) {
                const float* m = sp + k * stride;
                if (stride == 16) {
                    _symmetry_matrices.emplace_back(
                        m[0], m[1], m[2],
                        m[4], m[5], m[6],
                        m[8], m[9], m[10]);
                } else {
                    _symmetry_matrices.emplace_back(
                        m[0], m[1], m[2],
                        m[3], m[4], m[5],
                        m[6], m[7], m[8]);
                }
            }
        }
    }
    if (_symmetry_matrices.empty()) {
        _symmetry_matrices.push_back(cv::Matx33d::eye());
        if (_symmetry_code == 1 || _symmetry_code == 4) { // C2 or D2: Rz(180)
            _symmetry_matrices.emplace_back(-1, 0, 0, 0, -1, 0, 0, 0, 1);
        }
        if (_symmetry_code == 2) { // C4: Rz(90, 180, 270)
            _symmetry_matrices.emplace_back(0, -1, 0, 1, 0, 0, 0, 0, 1);
            _symmetry_matrices.emplace_back(-1, 0, 0, 0, -1, 0, 0, 0, 1);
            _symmetry_matrices.emplace_back(0, 1, 0, -1, 0, 0, 0, 0, 1);
        }
        if (_symmetry_code == 4) { // D2: Rx(180), Ry(180)
            _symmetry_matrices.emplace_back(1, 0, 0, 0, -1, 0, 0, 0, -1);
            _symmetry_matrices.emplace_back(-1, 0, 0, 0, 1, 0, 0, 0, -1);
        }
    }

    return (!_cad_descriptors.empty() && !_cad_centroids.empty());
}

bool UniversalPoseEstimator::unpackBlackBoxOnnxMetadata()
{
    if (!_meta_unpacked) {
        std::string upper_name = _model_name;
        std::transform(upper_name.begin(), upper_name.end(), upper_name.begin(), ::toupper);

        if (upper_name.find("TABLE") != std::string::npos ||
            upper_name.find("PALLET") != std::string::npos ||
            upper_name.find("RACK") != std::string::npos) {
            _is_floor_standing = true;
        }
    }

    // Fallback bbox calculation from mesh/centroids if cad_meta wasn't present
    if (!_meta_unpacked && !_mesh_pts.empty()) {
        cv::Vec3d bmin(1e9, 1e9, 1e9), bmax(-1e9, -1e9, -1e9);
        for (const auto& p : _mesh_pts) {
            for (int k = 0; k < 3; ++k) {
                bmin[k] = std::min(bmin[k], static_cast<double>(p[k]));
                bmax[k] = std::max(bmax[k], static_cast<double>(p[k]));
            }
        }
        _cad_min = bmin;
        _cad_max = bmax;
    }

    _half_w = 0.5 * (_cad_max[0] - _cad_min[0]);
    _half_l = 0.5 * (_cad_max[1] - _cad_min[1]);
    _bot_z  = _cad_min[2];
    _top_z  = _cad_max[2];

    // Tính tâm thân chính bằng trung vị tọa độ (O(N), miễn nhiễm với phần nhô lệch tâm như quai cốc)
    _cad_body_pivot = 0.5 * (_cad_min + _cad_max);
    if (_mesh_pts.size() >= 16) {
        const size_t step = std::max<size_t>(1, _mesh_pts.size() / 2000);
        std::vector<double> xs, ys, zs;
        xs.reserve(_mesh_pts.size() / step + 1);
        ys.reserve(xs.capacity());
        zs.reserve(xs.capacity());
        for (size_t i = 0; i < _mesh_pts.size(); i += step) {
            xs.push_back(static_cast<double>(_mesh_pts[i][0]));
            ys.push_back(static_cast<double>(_mesh_pts[i][1]));
            zs.push_back(static_cast<double>(_mesh_pts[i][2]));
        }
        const size_t mid = xs.size() / 2;
        std::nth_element(xs.begin(), xs.begin() + mid, xs.end());
        std::nth_element(ys.begin(), ys.begin() + mid, ys.end());
        std::nth_element(zs.begin(), zs.begin() + mid, zs.end());
        _cad_body_pivot = cv::Vec3d(xs[mid], ys[mid], zs[mid]);
    }

    // Tự động tách tập đỉnh phần nhô bất đối xứng (_protrusion_indices, vd: quai cốc Hokori) 1 lần duy nhất.
    // Chọn trục dọc chính (trục có bán kính mặt cắt p80 trung vị nhỏ nhất), rồi tách đỉnh vượt r_body(h) + max(4mm, 10%).
    // Vật đối xứng trục (paper_cup_9oz) hoặc đối xứng 2 bên (CHINSU) -> rỗng (tự tắt refineWeakAxisFull360).
    _protrusion_indices.clear();
    _cad_protrusion_center = _cad_body_pivot;
    _cad_body_radius_m = std::max(0.015, 0.25 * _real_bounding_diag_m);
    if (!_is_floor_standing && !_is_so2_rot_symmetric && _mesh_pts.size() >= 64) {
        constexpr int kSlices = 16;
        int ax_long = 2;
        double min_rb_med = 1e9;
        double best_r_body_slice[kSlices] = {};

        for (int ax = 0; ax < 3; ++ax) {
            const int a1 = (ax + 1) % 3;
            const int a2 = (ax + 2) % 3;
            const double h_min = _cad_min[ax];
            const double h_span = std::max(1e-4, _cad_max[ax] - h_min);

            std::vector<std::vector<double>> slice_r(kSlices);
            const size_t r_step = std::max<size_t>(1, _mesh_pts.size() / 2500);
            for (size_t i = 0; i < _mesh_pts.size(); i += r_step) {
                const double h = static_cast<double>(_mesh_pts[i][ax]);
                const int sl = std::clamp(static_cast<int>((h - h_min) / h_span * kSlices), 0, kSlices - 1);
                const double d1 = static_cast<double>(_mesh_pts[i][a1]) - _cad_body_pivot[a1];
                const double d2 = static_cast<double>(_mesh_pts[i][a2]) - _cad_body_pivot[a2];
                slice_r[sl].push_back(std::hypot(d1, d2));
            }

            double r_body_slice[kSlices] = {};
            std::vector<double> valid_body_rs;
            for (int sl = 0; sl < kSlices; ++sl) {
                if (slice_r[sl].size() < 8) continue;
                const size_t idx80 = static_cast<size_t>(0.80 * static_cast<double>(slice_r[sl].size() - 1));
                std::nth_element(slice_r[sl].begin(), slice_r[sl].begin() + idx80, slice_r[sl].end());
                r_body_slice[sl] = slice_r[sl][idx80];
                valid_body_rs.push_back(r_body_slice[sl]);
            }
            if (valid_body_rs.size() < 4) continue;
            const size_t bmid = valid_body_rs.size() / 2;
            std::nth_element(valid_body_rs.begin(), valid_body_rs.begin() + bmid, valid_body_rs.end());
            const double rb_med = valid_body_rs[bmid];
            if (rb_med >= 0.008 && rb_med < min_rb_med) {
                min_rb_med = rb_med;
                ax_long = ax;
                for (int sl = 0; sl < kSlices; ++sl) best_r_body_slice[sl] = r_body_slice[sl];
            }
        }

        if (min_rb_med < 1e8) {
            const int a1 = (ax_long + 1) % 3;
            const int a2 = (ax_long + 2) % 3;
            const double h_min = _cad_min[ax_long];
            const double h_span = std::max(1e-4, _cad_max[ax_long] - h_min);

            std::vector<size_t> cand_idx;
            double sum_u1 = 0.0, sum_u2 = 0.0;
            cv::Vec3d p_sum(0.0, 0.0, 0.0);
            for (size_t i = 0; i < _mesh_pts.size(); ++i) {
                const double h = static_cast<double>(_mesh_pts[i][ax_long]);
                const int sl = std::clamp(static_cast<int>((h - h_min) / h_span * kSlices), 0, kSlices - 1);
                const double rb = (best_r_body_slice[sl] > 1e-4) ? best_r_body_slice[sl] : min_rb_med;
                const double d1 = static_cast<double>(_mesh_pts[i][a1]) - _cad_body_pivot[a1];
                const double d2 = static_cast<double>(_mesh_pts[i][a2]) - _cad_body_pivot[a2];
                const double ri = std::hypot(d1, d2);
                const double thr = rb + std::max(0.004, 0.10 * rb);
                if (ri > thr) {
                    cand_idx.push_back(i);
                    const double inv_r = 1.0 / std::max(1e-6, ri);
                    sum_u1 += d1 * inv_r;
                    sum_u2 += d2 * inv_r;
                    p_sum += cv::Vec3d(_mesh_pts[i][0], _mesh_pts[i][1], _mesh_pts[i][2]);
                }
            }

            const double frac = static_cast<double>(cand_idx.size()) / static_cast<double>(_mesh_pts.size());
            if (frac >= 0.015 && frac <= 0.28 && cand_idx.size() >= 24) {
                const double r_bar = std::hypot(sum_u1, sum_u2) / static_cast<double>(cand_idx.size());
                const cv::Vec3d pc = p_sum * (1.0 / static_cast<double>(cand_idx.size()));
                const double off_r = std::hypot(pc[a1] - _cad_body_pivot[a1], pc[a2] - _cad_body_pivot[a2]);
                if (r_bar >= 0.50 && off_r >= 0.45 * min_rb_med) {
                    _protrusion_indices = std::move(cand_idx);
                    _cad_protrusion_center = pc;
                    _cad_body_radius_m = min_rb_med;
                    std::cout << "[UniversalPoseEstimator] Detected asymmetric protrusion: "
                              << _protrusion_indices.size() << "/" << _mesh_pts.size()
                              << " pts (ax=" << ax_long << ", body_r=" << std::fixed << std::setprecision(1)
                              << (_cad_body_radius_m * 1000.0) << " mm, r_bar=" << std::setprecision(2)
                              << r_bar << ")\n";
                }
            }
        }
    }
    if (_real_bounding_diag_m <= 0.01) {
        _real_bounding_diag_m = std::max(0.05, cv::norm(_cad_max - _cad_min));
    }

    float length_m = static_cast<float>(std::max(_cad_max[0] - _cad_min[0], _cad_max[1] - _cad_min[1]));
    float width_m  = static_cast<float>(std::min(_cad_max[0] - _cad_min[0], _cad_max[1] - _cad_min[1]));
    float height_m = static_cast<float>(_cad_max[2] - _cad_min[2]);

    _topology_type = _is_floor_standing ? "FLOOR_STANDING" : "FREE_6DOF";
    _scene_segmenter.setExpectedObjectDimensions(length_m, width_m, height_m, _is_floor_standing);
    _scene_segmenter.setMultiInstanceMode(!_is_floor_standing && _multi_instance_enabled, _max_instances);
    return true;
}

bool UniversalPoseEstimator::loadUniversalProfile(const std::string& profile_json_path)
{
    if (!_scene_segmenter.loadProfileConfig(profile_json_path)) return false;
    std::ifstream ifs(profile_json_path);
    std::stringstream ss;
    ss << ifs.rdbuf();
    std::string content = ss.str();
    _is_floor_standing = (content.find("\"placement_mode\": \"FLOOR_STANDING\"") != std::string::npos ||
                          content.find("FRAME_HOLLOW") != std::string::npos);
    _enable_2d_frame_anchor = (content.find("\"enable_2d_frame_anchor\": true") != std::string::npos);
    _topology_type = _is_floor_standing ? "FLOOR_STANDING" : "FREE_6DOF";
    _scene_segmenter.setMultiInstanceMode(!_is_floor_standing && _multi_instance_enabled, _max_instances);
    return true;
}

void UniversalPoseEstimator::setMultiInstanceMode(bool enable, int max_instances)
{
    _multi_instance_enabled = enable;
    _max_instances = std::max(1, max_instances);
    _scene_segmenter.setMultiInstanceMode(!_is_floor_standing && _multi_instance_enabled, _max_instances);
    if (!enable) {
        _multi_trackers.clear();
        _multi_discovery_counter = 0;
    }
}

bool UniversalPoseEstimator::isInTargetWorkspace(const cv::Vec3d& t) const
{
    if (!std::isfinite(t[0]) || !std::isfinite(t[1]) || !std::isfinite(t[2])) return false;

    if (_is_floor_standing) {
        return (t[0] >= -1.35 && t[0] <= 1.35) &&
               (t[1] >= -0.95 && t[1] <= 0.65) &&
               (t[2] >= 0.45 && t[2] <= 2.95);
    }

    double max_z = std::clamp(_real_bounding_diag_m * 4.2 + 0.35, 1.00, 2.50);
    return (std::abs(t[0]) <= 1.20) &&
           (std::abs(t[1]) <= 1.00) &&
           (t[2] >= 0.15 && t[2] <= max_z);
}

bool UniversalPoseEstimator::isCandidateRotationValid(const cv::Matx33d& R_candidate) const
{
    // Không cấm góc nghiêng để hỗ trợ vật đặt dốc, nhấc lên hoặc cầm tay (Plane-Free mặc định).
    (void)R_candidate;
    return true;
}

bool UniversalPoseEstimator::runInference(const std::vector<cv::Vec3f>& obs_pts,
                                          std::vector<float>& out_obs_desc) const
{
    if (!_ort_loaded || !_ort_session || obs_pts.empty()) return false;

    std::vector<float> input_buf(_num_obs_points * 3, 0.0f);
    for (size_t i = 0; i < _num_obs_points; ++i) {
        const auto& p = obs_pts[i % obs_pts.size()];
        input_buf[i * 3 + 0] = p[0];
        input_buf[i * 3 + 1] = p[1];
        input_buf[i * 3 + 2] = p[2];
    }

    std::array<int64_t, 3> in_shape{1, static_cast<int64_t>(_num_obs_points), 3};
    Ort::Value in_tensor = Ort::Value::CreateTensor<float>(
        _ort_mem_info, input_buf.data(), input_buf.size(), in_shape.data(), in_shape.size());

    Ort::AllocatorWithDefaultOptions alloc;
    auto in_name = _ort_session->GetInputNameAllocated(0, alloc);
    const char* in_names[] = {in_name.get()};
    const char* out_names[] = {"D_obs"};

    try {
        auto outs = _ort_session->Run(Ort::RunOptions{nullptr}, in_names, &in_tensor, 1, out_names, 1);
        if (outs.empty()) return false;
        const float* ptr = outs[0].GetTensorData<float>();
        if (!ptr) return false;
        out_obs_desc.assign(ptr, ptr + _num_obs_points * _desc_dim);
        return true;
    } catch (...) {
        auto out0_name = _ort_session->GetOutputNameAllocated(0, alloc);
        const char* fallback_names[] = {out0_name.get()};
        auto outs = _ort_session->Run(Ort::RunOptions{nullptr}, in_names, &in_tensor, 1, fallback_names, 1);
        if (outs.empty()) return false;
        const float* ptr = outs[0].GetTensorData<float>();
        if (!ptr) return false;
        out_obs_desc.assign(ptr, ptr + _num_obs_points * _desc_dim);
        return true;
    }
}

ObjectPose UniversalPoseEstimator::solveRansacKabsch(const std::vector<cv::Vec3f>& obs_pts,
                                                     const std::vector<float>& obs_desc,
                                                     const cv::Vec4d& floor_plane,
                                                     bool has_floor) const
{
    ObjectPose best_pose;
    best_pose.model_name = _model_name;
    if (obs_pts.size() < 16 || _cad_centroids.empty() || obs_desc.empty() || _cad_descriptors.empty()) {
        return best_pose;
    }

    const size_t N = std::min(obs_pts.size(), _num_obs_points);
    const size_t M = _cad_centroids.size();
    if (_cad_descriptors.size() < M * _desc_dim || obs_desc.size() < N * _desc_dim) {
        return best_pose;
    }

    // 1. Cosine similarity matching (obs_i -> cad_j) + 2nd-best margin tracking
    std::vector<int> matches(N, 0);
    std::vector<float> top_scores(N, 0.0f);
    std::vector<float> margins(N, 0.0f);
    float max_best_sim = -2.0f;
    for (size_t i = 0; i < N; ++i) {
        const float* o_vec = &obs_desc[i * _desc_dim];
        float best_sim = -2.0f;
        float second_sim = -2.0f;
        int best_j = 0;
        for (size_t j = 0; j < M; ++j) {
            const float* c_vec = &_cad_descriptors[j * _desc_dim];
            float dot = 0.0f;
            for (size_t d = 0; d < _desc_dim; ++d) dot += o_vec[d] * c_vec[d];
            if (dot > best_sim) {
                second_sim = best_sim;
                best_sim = dot;
                best_j = static_cast<int>(j);
            } else if (dot > second_sim) {
                second_sim = dot;
            }
        }
        matches[i] = best_j;
        top_scores[i] = best_sim;
        margins[i] = (M > 1) ? std::max(0.0f, best_sim - second_sim) : 1.0f;
        if (best_sim > max_best_sim) max_best_sim = best_sim;
    }

    // 2. Cluster NMS: keep top 3 observation points per CAD centroid so symmetric modes stay balanced
    std::unordered_map<int, std::vector<int>> centroid_to_obs;
    centroid_to_obs.reserve(M);
    for (size_t i = 0; i < N; ++i) {
        centroid_to_obs[matches[i]].push_back(static_cast<int>(i));
    }
    double sum_cnt_sq = 0.0;
    for (const auto& kv : centroid_to_obs) {
        const double c = static_cast<double>(kv.second.size());
        sum_cnt_sq += c * c;
    }
    const double n_eff_centroids = (sum_cnt_sq > 0.0)
        ? (static_cast<double>(N) * static_cast<double>(N) / sum_cnt_sq)
        : 0.0;
    const float corr_uniqueness_ratio = static_cast<float>(
        n_eff_centroids / static_cast<double>(std::max<size_t>(1, std::min(N, M))));

    std::vector<int> nms_indices;
    nms_indices.reserve(N);
    for (auto& kv : centroid_to_obs) {
        auto& indices = kv.second;
        std::sort(indices.begin(), indices.end(), [&](int a, int b) {
            return top_scores[a] > top_scores[b];
        });
        int take = std::min(3, static_cast<int>(indices.size()));
        for (int k = 0; k < take; ++k) {
            nms_indices.push_back(indices[k]);
        }
    }
    if (nms_indices.size() < 16) {
        nms_indices.resize(N);
        for (size_t i = 0; i < N; ++i) nms_indices[i] = static_cast<int>(i);
    }
    double margin_sum = 0.0;
    for (int idx : nms_indices) margin_sum += static_cast<double>(margins[idx]);
    const float corr_mean_margin = static_cast<float>(margin_sum / static_cast<double>(std::max<size_t>(1, nms_indices.size())));
    best_pose.corr_uniqueness_ratio = corr_uniqueness_ratio;
    best_pose.corr_mean_margin = corr_mean_margin;

    const double density_factor = (M <= 160) ? 0.085 : ((M <= 320) ? 0.062 : 0.048);
    const double inlier_thresh = _is_floor_standing
        ? std::clamp(_real_bounding_diag_m * 0.038, 0.008, 0.045)
        : std::clamp(_real_bounding_diag_m * density_factor, 0.015, 0.045);

    int best_inliers = 0;
    double best_err_sum = 1e18;
    std::vector<uint8_t> best_mask(N, 0);

    cv::Vec3d obs_center(0.0, 0.0, 0.0);
    for (size_t i = 0; i < N; ++i) obs_center += cv::Vec3d(obs_pts[i]);
    obs_center *= (1.0 / static_cast<double>(N));
    const cv::Vec3d cad_mid = 0.5 * (_cad_min + _cad_max);
    const double bbox_pad = std::max(0.020, 0.14 * _real_bounding_diag_m);
    const cv::Vec3d box_lo = _cad_min - cv::Vec3d(bbox_pad, bbox_pad, bbox_pad);
    const cv::Vec3d box_hi = _cad_max + cv::Vec3d(bbox_pad, bbox_pad, bbox_pad);

    std::vector<size_t> check_idx;
    if (!_is_floor_standing) {
        const size_t cstep = std::max<size_t>(1, N / 64);
        for (size_t i = 0; i < N; i += cstep) check_idx.push_back(i);
    }
    auto passesClusterContainment = [&](const cv::Matx33d& R_cand, const cv::Vec3d& t_cand) -> bool {
        if (_is_floor_standing) return true;
        const cv::Vec3d pred_mid = R_cand * cad_mid + t_cand;
        if (cv::norm(pred_mid - obs_center) > 0.65 * _real_bounding_diag_m + 0.035) return false;
        if (check_idx.empty()) return true;
        const cv::Matx33d Rt = R_cand.t();
        int inside = 0;
        for (size_t idx : check_idx) {
            const cv::Vec3d p_loc = Rt * (cv::Vec3d(obs_pts[idx]) - t_cand);
            if (p_loc[0] >= box_lo[0] && p_loc[0] <= box_hi[0] &&
                p_loc[1] >= box_lo[1] && p_loc[1] <= box_hi[1] &&
                p_loc[2] >= box_lo[2] && p_loc[2] <= box_hi[2]) {
                ++inside;
            }
        }
        return inside >= static_cast<int>(0.42 * check_idx.size());
    };

    cv::Vec3d n_fl(floor_plane[0], floor_plane[1], floor_plane[2]);
    double n_fl_norm = cv::norm(n_fl);
    bool valid_floor = has_floor && (n_fl_norm > 1e-6);
    if (valid_floor) {
        n_fl *= (1.0 / n_fl_norm);
        if (n_fl[1] > 0.0) n_fl = -n_fl;
    }

    // 3. Deterministic Floor-Aligned PCA Hypothesis (for FLOOR_STANDING frames like TABLE-DEMO)
    if (_is_floor_standing && valid_floor) {
        cv::Vec3d mu_obs_all(0.0, 0.0, 0.0);
        for (size_t i = 0; i < N; ++i) {
            mu_obs_all += cv::Vec3d(obs_pts[i]);
        }
        mu_obs_all *= (1.0 / static_cast<double>(N));

        // Project centered observations onto the floor plane before PCA
        cv::Matx33d cov = cv::Matx33d::zeros();
        for (size_t i = 0; i < N; ++i) {
            cv::Vec3d d = cv::Vec3d(obs_pts[i]) - mu_obs_all;
            d -= n_fl * d.dot(n_fl);
            cov += d * d.t();
        }
        cv::Matx33d U_cov, Vt_cov;
        cv::Vec3d W_cov;
        cv::SVD::compute(cov, W_cov, U_cov, Vt_cov);
        cv::Vec3d v_beam(Vt_cov(0, 0), Vt_cov(0, 1), Vt_cov(0, 2));
        if (v_beam[0] < 0.0) v_beam = -v_beam;

        cv::Vec3d cad_y = v_beam - v_beam.dot(n_fl) * n_fl;
        double y_norm = cv::norm(cad_y);
        if (y_norm > 1e-6) {
            cad_y *= (1.0 / y_norm);
            cv::Vec3d cad_z = n_fl;
            cv::Vec3d cad_x = cad_y.cross(cad_z);
            double x_norm = cv::norm(cad_x);
            if (x_norm > 1e-6) {
                cad_x *= (1.0 / x_norm);
                if (cad_x[2] > 0.0) { cad_x = -cad_x; cad_y = -cad_y; }

                cv::Matx33d R_fl(
                    cad_x[0], cad_y[0], cad_z[0],
                    cad_x[1], cad_y[1], cad_z[1],
                    cad_x[2], cad_y[2], cad_z[2]
                );
                const cv::Matx33d R_180(-1.0,  0.0, 0.0,
                                         0.0, -1.0, 0.0,
                                         0.0,  0.0, 1.0);
                const cv::Matx33d R_90( 0.0, -1.0, 0.0,
                                        1.0,  0.0, 0.0,
                                        0.0,  0.0, 1.0);
                const cv::Matx33d R_270( 0.0,  1.0, 0.0,
                                        -1.0,  0.0, 0.0,
                                         0.0,  0.0, 1.0);
                cv::Matx33d R_cands[4] = {R_fl, R_fl * R_180, R_fl * R_90, R_fl * R_270};

                const bool use_mesh_score = !_mesh_pts.empty();
                const size_t mesh_step = use_mesh_score ? std::max<size_t>(1, _mesh_pts.size() / 400) : 1;
                const double thresh_sq = inlier_thresh * inlier_thresh;

                for (int h = 0; h < 4; ++h) {
                    const auto& R_cand = R_cands[h];
                    if (!isCandidateRotationValid(R_cand)) continue;
                    cv::Vec3d t_cand = mu_obs_all - R_cand * cad_mid;
                    if (!isInTargetWorkspace(t_cand)) continue;

                    const cv::Matx33d Rt_cand = R_cand.t();
                    int inliers = 0;
                    double err_sum = 0.0;
                    std::vector<uint8_t> mask(N, 0);
                    for (size_t i = 0; i < N; ++i) {
                        if (use_mesh_score) {
                            const cv::Vec3d p_loc = Rt_cand * (cv::Vec3d(obs_pts[i]) - t_cand);
                            double min_dsq = 1e10;
                            for (size_t j = 0; j < _mesh_pts.size(); j += mesh_step) {
                                const cv::Vec3d d = p_loc - cv::Vec3d(_mesh_pts[j]);
                                const double dsq = d.dot(d);
                                if (dsq < min_dsq) min_dsq = dsq;
                            }
                            if (min_dsq <= thresh_sq) {
                                ++inliers;
                                err_sum += min_dsq;
                                mask[i] = 1;
                            }
                        } else {
                            cv::Vec3d pred = R_cand * cv::Vec3d(_cad_centroids[matches[i]]) + t_cand;
                            double e = cv::norm(pred - cv::Vec3d(obs_pts[i]));
                            if (e <= inlier_thresh) {
                                ++inliers;
                                err_sum += e * e;
                                mask[i] = 1;
                            }
                        }
                    }
                    if (inliers > best_inliers || (inliers == best_inliers && err_sum < best_err_sum)) {
                        best_inliers = inliers;
                        best_err_sum = err_sum;
                        best_mask = std::move(mask);
                        best_pose.valid = true;
                        best_pose.R = R_cand;
                        best_pose.t = t_cand;
                    }
                }
            }
        }
    }

    // 4. Confidence-Weighted Correspondence Pool + KISS-Matcher Graph (Matula-Beck k-core + Maximal Cliques)
    std::mt19937 rng(1337);
    std::vector<float> sample_weights(nms_indices.size());
    for (size_t i = 0; i < nms_indices.size(); ++i) {
        const int obs_idx = nms_indices[i];
        const float sc = top_scores[obs_idx];
        const float margin_boost = 0.65f + 0.35f * std::clamp(margins[obs_idx] / 0.15f, 0.0f, 1.0f);
        if (_is_floor_standing) {
            sample_weights[i] = std::pow(std::max(0.001f, sc), 1.5f) * margin_boost;
        } else {
            sample_weights[i] = std::max(0.01f, std::exp((sc - max_best_sim) / 0.10f)) * margin_boost;
        }
    }

    // 4a. Deterministic O(|V|+|E|) KISS Compatibility Graph Solver (< 1 ms, handles >85% clutter outliers!)
    if (nms_indices.size() >= 8) {
        std::vector<z2c::Correspondence3D> kiss_corrs;
        kiss_corrs.reserve(nms_indices.size());
        for (size_t k = 0; k < nms_indices.size(); ++k) {
            const int idx = nms_indices[k];
            z2c::Correspondence3D c;
            c.p_obs = obs_pts[idx];
            c.q_cad = _cad_centroids[matches[idx]];
            c.weight = sample_weights[k];
            kiss_corrs.push_back(c);
        }
        z2c::KissCompatibilityGraph::Config kcfg;
        kcfg.distance_tol_m = std::clamp(inlier_thresh * 0.85, 0.006, 0.032);
        kcfg.min_pair_sep_m = std::clamp(_real_bounding_diag_m * 0.08, 0.008, 0.050);
        kcfg.min_clique_size = 4;
        kcfg.max_hypotheses = 4;
        kcfg.inlier_gate_m = inlier_thresh;

        auto graph_hyps = z2c::KissCompatibilityGraph::solveMultiHypotheses(kiss_corrs, kcfg);
        for (const auto& gh : graph_hyps) {
            if (!gh.valid) continue;
            if (!isCandidateRotationValid(gh.R) || !isInTargetWorkspace(gh.t) ||
                !passesClusterContainment(gh.R, gh.t)) {
                continue;
            }
            int inliers = 0;
            double err_sum = 0.0;
            std::vector<uint8_t> mask(N, 0);
            for (size_t i = 0; i < N; ++i) {
                const cv::Vec3d pred = gh.R * cv::Vec3d(_cad_centroids[matches[i]]) + gh.t;
                const double e = cv::norm(pred - cv::Vec3d(obs_pts[i]));
                if (e <= inlier_thresh) {
                    ++inliers;
                    err_sum += e * e;
                    mask[i] = 1;
                }
            }
            if (inliers > best_inliers || (inliers == best_inliers && err_sum < best_err_sum)) {
                best_inliers = inliers;
                best_err_sum = err_sum;
                best_mask = std::move(mask);
                best_pose.valid = true;
                best_pose.R = gh.R;
                best_pose.t = gh.t;
            }
        }
    }

    // 4b. Adaptive Residual RANSAC Kabsch (cuts iterations 10x when KISS-Matcher already locked strong clique!)
    std::discrete_distribution<int> dist(sample_weights.begin(), sample_weights.end());
    const bool kiss_locked = (best_pose.valid && (best_inliers >= static_cast<int>(0.38 * N) || best_inliers >= 32));
    const int max_ransac_iters = kiss_locked ? 80 : (_is_floor_standing ? 450 : 650);
    for (int iter = 0; iter < max_ransac_iters; ++iter) {
        int idxs[4];
        for (int s = 0; s < 4; ++s) {
            idxs[s] = nms_indices[dist(rng)];
        }
        if (idxs[0] == idxs[1] || idxs[1] == idxs[2] || idxs[0] == idxs[2] ||
            idxs[3] == idxs[0] || idxs[3] == idxs[1] || idxs[3] == idxs[2]) continue;

        cv::Vec3d p_mean(0.0, 0.0, 0.0), q_mean(0.0, 0.0, 0.0);
        for (int s = 0; s < 4; ++s) {
            p_mean += cv::Vec3d(obs_pts[idxs[s]]);
            q_mean += cv::Vec3d(_cad_centroids[matches[idxs[s]]]);
        }
        p_mean *= 0.25;
        q_mean *= 0.25;

        cv::Matx33d H = cv::Matx33d::zeros();
        for (int s = 0; s < 4; ++s) {
            cv::Vec3d dp = cv::Vec3d(obs_pts[idxs[s]]) - p_mean;
            cv::Vec3d dq = cv::Vec3d(_cad_centroids[matches[idxs[s]]]) - q_mean;
            H += dp * dq.t();
        }

        cv::Matx33d U, Vt;
        cv::Vec3d W;
        cv::SVD::compute(H, W, U, Vt);
        // Reject degenerate / collinear / single-centroid correspondence hypotheses
        if (W[0] < 1e-6 || W[1] < 1e-7) continue;
        cv::Matx33d R_cand = U * Vt;
        if (cv::determinant(R_cand) < 0.0) {
            cv::Matx33d fix = cv::Matx33d::eye();
            fix(2, 2) = -1.0;
            R_cand = U * fix * Vt;
        }

        if (!isCandidateRotationValid(R_cand)) continue;

        cv::Vec3d t_cand = p_mean - R_cand * q_mean;
        if (!isInTargetWorkspace(t_cand)) continue;
        if (!passesClusterContainment(R_cand, t_cand)) continue;

        int inliers = 0;
        double err_sum = 0.0;
        std::vector<uint8_t> mask(N, 0);
        for (size_t i = 0; i < N; ++i) {
            cv::Vec3d pred = R_cand * cv::Vec3d(_cad_centroids[matches[i]]) + t_cand;
            double e = cv::norm(pred - cv::Vec3d(obs_pts[i]));
            if (e <= inlier_thresh) {
                ++inliers;
                err_sum += e * e;
                mask[i] = 1;
            }
        }

        if (inliers > best_inliers || (inliers == best_inliers && err_sum < best_err_sum)) {
            best_inliers = inliers;
            best_err_sum = err_sum;
            best_mask = std::move(mask);
            best_pose.valid = true;
            best_pose.R = R_cand;
            best_pose.t = t_cand;
            if (best_inliers >= static_cast<int>(0.55 * N)) {
                break;
            }
        }
    }

    // 5. Final Least-Squares Kabsch Refit on ALL RANSAC inliers + recompute stats
    if (best_pose.valid && best_inliers >= 6) {
        cv::Vec3d p_mean(0.0, 0.0, 0.0), q_mean(0.0, 0.0, 0.0);
        int cnt = 0;
        for (size_t i = 0; i < N; ++i) {
            if (!best_mask[i]) continue;
            p_mean += cv::Vec3d(obs_pts[i]);
            q_mean += cv::Vec3d(_cad_centroids[matches[i]]);
            ++cnt;
        }
        if (cnt >= 6) {
            p_mean *= (1.0 / cnt);
            q_mean *= (1.0 / cnt);
            cv::Matx33d H = cv::Matx33d::zeros();
            for (size_t i = 0; i < N; ++i) {
                if (!best_mask[i]) continue;
                cv::Vec3d dp = cv::Vec3d(obs_pts[i]) - p_mean;
                cv::Vec3d dq = cv::Vec3d(_cad_centroids[matches[i]]) - q_mean;
                H += dp * dq.t();
            }
            cv::Matx33d U, Vt;
            cv::Vec3d W;
            cv::SVD::compute(H, W, U, Vt);
            if (W[0] > 1e-6 && W[1] > 1e-7) {
                cv::Matx33d R_refit = U * Vt;
                if (cv::determinant(R_refit) < 0.0) {
                    cv::Matx33d fix = cv::Matx33d::eye();
                    fix(2, 2) = -1.0;
                    R_refit = U * fix * Vt;
                }
                cv::Vec3d t_refit = p_mean - R_refit * q_mean;
                if (isCandidateRotationValid(R_refit) && isInTargetWorkspace(t_refit) &&
                    passesClusterContainment(R_refit, t_refit)) {
                    int refit_inliers = 0;
                    double refit_err_sum = 0.0;
                    std::vector<uint8_t> refit_mask(N, 0);
                    for (size_t i = 0; i < N; ++i) {
                        const cv::Vec3d pred = R_refit * cv::Vec3d(_cad_centroids[matches[i]]) + t_refit;
                        const double e = cv::norm(pred - cv::Vec3d(obs_pts[i]));
                        if (e <= inlier_thresh) {
                            ++refit_inliers;
                            refit_err_sum += e * e;
                            refit_mask[i] = 1;
                        }
                    }
                    const double cur_mean_sq = best_err_sum / std::max(1, best_inliers);
                    const double ref_mean_sq = refit_err_sum / std::max(1, refit_inliers);
                    const bool refit_better =
                        (refit_inliers > best_inliers) ||
                        (refit_inliers == best_inliers && refit_err_sum <= best_err_sum) ||
                        (refit_inliers >= std::max(6, best_inliers - 1) && ref_mean_sq <= cur_mean_sq);
                    if (refit_better) {
                        best_pose.R = R_refit;
                        best_pose.t = t_refit;
                        best_inliers = refit_inliers;
                        best_err_sum = refit_err_sum;
                        best_mask = std::move(refit_mask);
                    }
                }
            }
        }
    }

    const int min_valid_inliers = std::max(8, static_cast<int>((_is_floor_standing ? 0.025 : 0.015) * N));
    if (best_pose.valid && best_inliers < min_valid_inliers) {
        best_pose.valid = false;
    }

    // Fallback geometric PCA seed for FREE_6DOF if descriptor RANSAC had heavy domain shift / noise
    if (!best_pose.valid && !_is_floor_standing && obs_pts.size() >= 24 && isInTargetWorkspace(obs_center)) {
        cv::Matx33d cov = cv::Matx33d::zeros();
        for (size_t i = 0; i < N; ++i) {
            const cv::Vec3d d = cv::Vec3d(obs_pts[i]) - obs_center;
            cov += d * d.t();
        }
        cv::Mat eig_vals, eig_vecs;
        cv::eigen(cv::Mat(cov), eig_vals, eig_vecs);
        cv::Vec3d v0(eig_vecs.at<double>(0, 0), eig_vecs.at<double>(0, 1), eig_vecs.at<double>(0, 2));
        cv::Vec3d v1(eig_vecs.at<double>(1, 0), eig_vecs.at<double>(1, 1), eig_vecs.at<double>(1, 2));
        v0 *= (1.0 / std::max(1e-9, cv::norm(v0)));
        v1 -= v0 * v0.dot(v1);
        v1 *= (1.0 / std::max(1e-9, cv::norm(v1)));
        cv::Vec3d v2 = v0.cross(v1);
        cv::Matx33d R_obs_pca(v0[0], v1[0], v2[0],
                              v0[1], v1[1], v2[1],
                              v0[2], v1[2], v2[2]);

        cv::Vec3d cad_ext = _cad_max - _cad_min;
        int ax[3] = {0, 1, 2};
        std::sort(ax, ax + 3, [&](int a, int b) { return cad_ext[a] > cad_ext[b]; });
        cv::Matx33d R_cad_pca = cv::Matx33d::zeros();
        R_cad_pca(ax[0], 0) = 1.0;
        R_cad_pca(ax[1], 1) = 1.0;
        cv::Vec3d c0(R_cad_pca(0, 0), R_cad_pca(1, 0), R_cad_pca(2, 0));
        cv::Vec3d c1(R_cad_pca(0, 1), R_cad_pca(1, 1), R_cad_pca(2, 1));
        cv::Vec3d c2 = c0.cross(c1);
        R_cad_pca(0, 2) = c2[0]; R_cad_pca(1, 2) = c2[1]; R_cad_pca(2, 2) = c2[2];

        cv::Matx33d R_seed = R_obs_pca * R_cad_pca.t();
        cv::Vec3d t_seed = obs_center - R_seed * cad_mid;
        if (isInTargetWorkspace(t_seed)) {
            best_pose.valid = true;
            best_pose.R = R_seed;
            best_pose.t = t_seed;
            best_pose.t_glass = t_seed;
            best_pose.inliers_count = 0;
            best_pose.inlier_ratio = 0.0;
            best_pose.rmse_m = 0.05;
            best_pose.confidence = 0.12f;
            best_pose.cluster_points_count = static_cast<int>(obs_pts.size());
            cv::Vec3d euler = rotationMatrixToEulerDeg(best_pose.R, false);
            best_pose.roll_deg = euler[0];
            best_pose.pitch_deg = euler[1];
            best_pose.yaw_deg = euler[2];
            best_pose.method = "pca_fallback_seed";
            return best_pose;
        }
    }

    if (!best_pose.valid) {
        return best_pose;
    }

    // Giữ nguyên nghiệm 6DoF tự do từ RANSAC (Soft Floor Prior sẽ cạnh tranh ở bước refineMultiScaleMeshICP)

    if (best_pose.valid) {
        best_pose.inliers_count = best_inliers;
        best_pose.inlier_ratio = static_cast<double>(best_inliers) / static_cast<double>(std::max<size_t>(1, N));
        best_pose.rmse_m = std::sqrt(best_err_sum / std::max(1, best_inliers));
        best_pose.confidence = std::clamp(static_cast<float>(best_inliers) / static_cast<float>(N), 0.10f, 0.99f);
        best_pose.cluster_points_count = static_cast<int>(obs_pts.size());
        best_pose.t_glass = best_pose.t;
        const bool fold_c2 = (_is_floor_standing && _symmetry_code >= 1);
        cv::Vec3d euler = rotationMatrixToEulerDeg(best_pose.R, fold_c2);
        best_pose.roll_deg = euler[0];
        best_pose.pitch_deg = euler[1];
        best_pose.yaw_deg = euler[2];
        best_pose.method = "universal_ransac_kabsch";
    }
    return best_pose;
}

void UniversalPoseEstimator::runTranslationAndYawOnlyIcp(const std::vector<cv::Vec3f>& scene_pts,
                                                         ObjectPose& pose,
                                                         const cv::Vec4d& floor_plane,
                                                         int max_iters) const
{
    if (!pose.valid || _mesh_pts.empty() || _mesh_pts.size() != _mesh_normals.size() || scene_pts.size() < 16) {
        return;
    }

    cv::Vec3d u_axis(floor_plane[0], floor_plane[1], floor_plane[2]);
    const double u_norm = cv::norm(u_axis);
    if (u_norm < 1e-6) return;
    u_axis *= (1.0 / u_norm);
    if (u_axis[1] > 0.0) u_axis = -u_axis;

    const cv::Vec3d cad_center = 0.5 * (_cad_min + _cad_max);
    const double diag = std::max(0.05, _real_bounding_diag_m);

    const size_t obs_step  = std::max<size_t>(1, scene_pts.size() / 240);
    const size_t mesh_step = std::max<size_t>(1, _mesh_pts.size() / 600);

    const double coarse_r = std::clamp(0.055 * diag, 0.015, 0.075);
    const double fine_r   = std::clamp(0.025 * diag, 0.008, 0.035);
    const double huber_k  = std::clamp(0.015 * diag, 0.005, 0.020);

    std::vector<cv::Vec3d> vis_pts_cam;
    std::vector<cv::Vec3d> vis_norms_cam;
    vis_pts_cam.reserve(_mesh_pts.size() / mesh_step + 1);
    vis_norms_cam.reserve(_mesh_pts.size() / mesh_step + 1);

    for (int iter = 0; iter < max_iters; ++iter) {
        const double max_corr = (iter < max_iters / 2) ? coarse_r : fine_r;
        const double max_corr_sq = max_corr * max_corr;

        vis_pts_cam.clear();
        vis_norms_cam.clear();
        for (size_t j = 0; j < _mesh_pts.size(); j += mesh_step) {
            const cv::Vec3d q_cam = pose.R * cv::Vec3d(_mesh_pts[j]) + pose.t;
            const cv::Vec3d n_cam = pose.R * cv::Vec3d(_mesh_normals[j]);
            if (n_cam.dot(q_cam) >= -0.05 * cv::norm(q_cam)) continue;
            vis_pts_cam.push_back(q_cam);
            vis_norms_cam.push_back(n_cam);
        }
        if (vis_pts_cam.size() < 16) break;

        const cv::Vec3d world_center = pose.R * cad_center + pose.t;

        cv::Matx44d H = cv::Matx44d::zeros();
        cv::Vec4d b(0.0, 0.0, 0.0, 0.0);
        int inliers = 0;

        for (size_t i = 0; i < scene_pts.size(); i += obs_step) {
            const cv::Vec3d p_obs(scene_pts[i]);
            double best_d2 = max_corr_sq;
            int best_j = -1;

            for (size_t j = 0; j < vis_pts_cam.size(); ++j) {
                const cv::Vec3d diff = p_obs - vis_pts_cam[j];
                const double d2 = diff.dot(diff);
                if (d2 < best_d2) {
                    best_d2 = d2;
                    best_j = static_cast<int>(j);
                }
            }
            if (best_j < 0) continue;

            const cv::Vec3d& q = vis_pts_cam[best_j];
            const cv::Vec3d& n = vis_norms_cam[best_j];

            const double res = (p_obs - q).dot(n);
            const double abs_res = std::abs(res);
            const double w = (abs_res <= huber_k) ? 1.0 : (huber_k / std::max(1e-9, abs_res));

            const cv::Vec3d r_vec = q - world_center;
            const double j_yaw = (u_axis.cross(r_vec)).dot(n);
            const double J[4] = {j_yaw, n[0], n[1], n[2]};

            for (int r = 0; r < 4; ++r) {
                const double wJr = w * J[r];
                b[r] += wJr * res;
                for (int c = r; c < 4; ++c) {
                    H(r, c) += wJr * J[c];
                }
            }
            ++inliers;
        }

        if (inliers < 12) break;

        for (int r = 0; r < 4; ++r) {
            for (int c = 0; c < r; ++c) {
                H(r, c) = H(c, r);
            }
        }
        const double damp_rot = 0.05 * static_cast<double>(inliers) * (diag * diag);
        const double damp_tr  = 0.02 * static_cast<double>(inliers);
        H(0, 0) += std::max(1e-3, damp_rot);
        H(1, 1) += std::max(1e-3, damp_tr);
        H(2, 2) += std::max(1e-3, damp_tr);
        H(3, 3) += std::max(1e-3, damp_tr);

        cv::Vec4d dx(0.0, 0.0, 0.0, 0.0);
        if (!cv::solve(H, b, dx, cv::DECOMP_CHOLESKY)) {
            if (!cv::solve(H, b, dx, cv::DECOMP_SVD)) break;
        }

        const double d_yaw = std::clamp(dx[0], -0.22, 0.22);
        cv::Vec3d d_t(dx[1], dx[2], dx[3]);
        const double max_dt = std::clamp(0.08 * diag, 0.015, 0.080);
        const double dt_norm = cv::norm(d_t);
        if (dt_norm > max_dt) {
            d_t *= (max_dt / dt_norm);
        }

        const cv::Matx33d R_yaw = axisAngleToMat33(u_axis, d_yaw);
        pose.R = R_yaw * pose.R;
        pose.t = (world_center + d_t) - pose.R * cad_center;

        if (std::abs(d_yaw) < 1e-3 && dt_norm < 5e-4) {
            break;
        }
    }

    const bool fold_c2 = (_is_floor_standing && _symmetry_code >= 1);
    const cv::Vec3d euler = rotationMatrixToEulerDeg(pose.R, fold_c2);
    pose.roll_deg  = euler[0];
    pose.pitch_deg = euler[1];
    pose.yaw_deg   = euler[2];
}

void UniversalPoseEstimator::refineMultiScaleMeshICP(const std::vector<cv::Vec3f>& scene_pts,
                                                     ObjectPose& pose,
                                                     const CameraIntrinsics& intr,
                                                     const cv::Mat& depth_z16,
                                                     const cv::Vec4d* floor_plane,
                                                     bool has_floor) const
{
    if (!pose.valid || _mesh_pts.empty() || scene_pts.size() < 24) return;

    const double fx = (intr.fx > 100.0) ? intr.fx : 608.215;
    const double fy = (intr.fy > 100.0) ? intr.fy : 608.128;
    const double cx = (intr.ppx > 10.0) ? intr.ppx : ((intr.cx > 10.0) ? intr.cx : 320.0);
    const double cy = (intr.ppy > 10.0) ? intr.ppy : ((intr.cy > 10.0) ? intr.cy : 240.0);
    const int img_w = std::max(320, static_cast<int>(2.0 * cx + 0.5));
    const int img_h = std::max(240, static_cast<int>(2.0 * cy + 0.5));

    if (_is_floor_standing) {
        // FLOOR_STANDING branch preserved verbatim for TABLE-DEMO accuracy
        cv::Matx33d R_curr = pose.R;
        cv::Vec3d t_curr = pose.t;

        std::vector<cv::Vec3d> cad_vis_pts;
        std::vector<cv::Vec3d> cad_vis_norms;
        const size_t mesh_stride = (_mesh_pts.size() > 6000) ? 2 : 1;
        computeVisibleCadSubset(R_curr, t_curr, _mesh_pts, _mesh_normals,
                                fx, fy, cx, cy, img_w, img_h, mesh_stride,
                                cad_vis_pts, cad_vis_norms);
        if (cad_vis_pts.size() < 40) return;

        const double fg_thresh = std::clamp(_real_bounding_diag_m * 0.18, 0.04, 0.22);
        const double fg_thresh_sq = fg_thresh * fg_thresh;
        cv::Matx33d R_inv = R_curr.t();
        std::vector<cv::Vec3d> fg_pts;
        const size_t scene_step = std::max<size_t>(1, scene_pts.size() / 600);
        fg_pts.reserve(600);

        SpatialVoxelGrid3D fg_sel_grid;
        fg_sel_grid.build(cad_vis_pts, fg_thresh, 4, 24);
        for (size_t i = 0; i < scene_pts.size(); i += scene_step) {
            cv::Vec3d p_scene(scene_pts[i]);
            cv::Vec3d p_cad = R_inv * (p_scene - t_curr);
            double min_dsq = fg_thresh_sq + 1e-12;
            fg_sel_grid.forEachNeighbor(p_cad, [&](int ji) {
                const cv::Vec3d d = p_cad - cad_vis_pts[ji];
                const double dsq = d.dot(d);
                if (dsq < min_dsq) min_dsq = dsq;
            });
            if (min_dsq <= fg_thresh_sq) {
                fg_pts.push_back(p_scene);
            }
        }
        if (fg_pts.size() < 24) return;

        const double scale_k = std::clamp(_real_bounding_diag_m, 0.18, 1.40);
        const double dist_scales[4] = {0.032 * scale_k, 0.016 * scale_k, 0.007 * scale_k, 0.003 * scale_k};

        cv::Matx33d R_icp = R_inv;
        cv::Vec3d t_icp = -R_inv * t_curr;

        for (double max_corr : dist_scales) {
            max_corr = std::max(0.003, max_corr);
            double tukey_k = std::max(0.002, max_corr * 0.65);
            double max_corr_sq = max_corr * max_corr;
            double prev_residual = 1e10;

            SpatialVoxelGrid3D fl_grid;
            fl_grid.build(cad_vis_pts, max_corr, 2, 28);

            for (int iter = 0; iter < 15; ++iter) {
                cv::Matx66d JtJ = cv::Matx66d::zeros();
                cv::Matx61d Jtb = cv::Matx61d::zeros();
                int n_corr = 0;
                double sum_res = 0.0;

                for (const auto& p_sc : fg_pts) {
                    cv::Vec3d p_trans = R_icp * p_sc + t_icp;
                    double best_dsq = max_corr_sq + 1e-12;
                    int best_j = -1;
                    fl_grid.forEachNeighbor(p_trans, [&](int ji) {
                        const cv::Vec3d d = p_trans - cad_vis_pts[ji];
                        const double dsq = d.dot(d);
                        if (dsq < best_dsq) {
                            best_dsq = dsq;
                            best_j = ji;
                        }
                    });
                    if (best_dsq > max_corr_sq || best_j < 0) continue;

                    cv::Vec3d n = cad_vis_norms[best_j];
                    double n_norm = cv::norm(n);
                    if (n_norm < 1e-6) continue;
                    n *= (1.0 / n_norm);

                    cv::Vec3d res = p_trans - cad_vis_pts[best_j];
                    double r = n.dot(res);
                    double abs_r = std::abs(r);
                    double w = 0.0;
                    if (abs_r < tukey_k) {
                        double rk = r / tukey_k;
                        w = (1.0 - rk * rk);
                        w = w * w;
                    }
                    if (w < 1e-8) continue;

                    cv::Vec3d cross_np = p_trans.cross(n);
                    double J[6] = {cross_np[0], cross_np[1], cross_np[2], n[0], n[1], n[2]};
                    for (int a = 0; a < 6; ++a) {
                        for (int b = 0; b < 6; ++b) {
                            JtJ(a, b) += w * J[a] * J[b];
                        }
                        Jtb(a, 0) -= w * J[a] * r;
                    }
                    sum_res += w * r * r;
                    ++n_corr;
                }

                if (n_corr < 18) break;
                for (int d = 0; d < 6; ++d) JtJ(d, d) += 1e-5;

                cv::Matx61d delta;
                if (!cv::solve(JtJ, Jtb, delta, cv::DECOMP_CHOLESKY)) {
                    if (!cv::solve(JtJ, Jtb, delta, cv::DECOMP_SVD)) break;
                }

                cv::Vec3d d_w(delta(0, 0), delta(1, 0), delta(2, 0));
                cv::Vec3d d_t(delta(3, 0), delta(4, 0), delta(5, 0));
                double d_theta = cv::norm(d_w);

                cv::Matx33d d_R = cv::Matx33d::eye();
                if (d_theta > 1e-8) {
                    double clamp_th = std::min(d_theta, 0.25);
                    cv::Vec3d axis = d_w * (1.0 / d_theta);
                    cv::Matx33d K(
                         0.0,     -axis[2],  axis[1],
                         axis[2],  0.0,     -axis[0],
                        -axis[1],  axis[0],  0.0);
                    d_R = cv::Matx33d::eye() + std::sin(clamp_th) * K + (1.0 - std::cos(clamp_th)) * (K * K);
                }

                R_icp = d_R * R_icp;
                t_icp = d_R * t_icp + d_t;

                double rmse = std::sqrt(sum_res / n_corr);
                if (cv::norm(d_t) < 1e-5 && d_theta < 1e-5) break;
                if (std::abs(rmse - prev_residual) / (prev_residual + 1e-10) < 1e-5) break;
                prev_residual = rmse;
            }
        }

        cv::Matx33d R_final = R_icp.t();
        cv::Vec3d t_final = -R_final * t_icp;

        const double max_drift = std::clamp(_real_bounding_diag_m * 0.35, 0.08, 0.40);
        if (cv::norm(t_final - pose.t) > max_drift || !isInTargetWorkspace(t_final)) {
            return;
        }

        // Nhánh A: Nghiệm 6DoF tự do (Plane-Free) đã hội tụ từ Multi-Scale ICP
        ObjectPose pose_free = pose;
        pose_free.R = R_final;
        pose_free.t = t_final;
        pose_free.t_glass = t_final;
        pose_free.floor_locked = false;
        pose_free.method = "icp_free_6dof";

        // Đám mây điểm quan sát đầy đủ (chưa bị cắt bởi R_curr ban đầu) để chấm điểm công bằng giữa Nhánh A & Nhánh B
        std::vector<cv::Vec3d> scene_eval_pts;
        const size_t eval_step = std::max<size_t>(1, scene_pts.size() / 600);
        scene_eval_pts.reserve(scene_pts.size() / eval_step + 1);
        for (size_t i = 0; i < scene_pts.size(); i += eval_step) {
            scene_eval_pts.emplace_back(scene_pts[i]);
        }

        const double diag_fs = std::max(0.05, _real_bounding_diag_m);
        const double d_scale_fs = (intr.depth_scale > 0.0) ? intr.depth_scale : 0.001;
        const BidirectionalConsensus cons_free = evaluateBidirectionalConsensus(
            pose_free.R, pose_free.t, diag_fs, _mesh_pts, _mesh_normals,
            scene_eval_pts, fx, fy, cx, cy, img_w, img_h, false, nullptr, &depth_z16, d_scale_fs);

        // Nhánh B: Ứng viên Soft Floor Prior (cạnh tranh công bằng với Nhánh A trên CÙNG scene_eval_pts)
        const bool floor_normal_ok =
            has_floor &&
            (floor_plane != nullptr) &&
            (cv::norm(cv::Vec3d((*floor_plane)[0], (*floor_plane)[1], (*floor_plane)[2])) > 0.9);

        if (floor_normal_ok) {
            ObjectPose pose_floor = makeFloorAlignedCandidate(pose_free, *floor_plane, _cad_min, _cad_max);
            runTranslationAndYawOnlyIcp(scene_pts, pose_floor, *floor_plane, 6);
            BidirectionalConsensus cons_floor = evaluateBidirectionalConsensus(
                pose_floor.R, pose_floor.t, diag_fs, _mesh_pts, _mesh_normals,
                scene_eval_pts, fx, fy, cx, cy, img_w, img_h, false, nullptr, &depth_z16, d_scale_fs);

            // Cạnh tranh thêm hạt giống Floor-PCA (0°/180°) trên scene_eval_pts đầy đủ để cứu khi RANSAC tự do bị xoay lệch 90°
            if (scene_eval_pts.size() >= 24) {
                cv::Vec3d u_fl((*floor_plane)[0], (*floor_plane)[1], (*floor_plane)[2]);
                u_fl *= (1.0 / std::max(1e-6, cv::norm(u_fl)));
                if (u_fl[1] > 0.0) u_fl = -u_fl;

                cv::Vec3d mu(0.0, 0.0, 0.0);
                for (const auto& p : scene_eval_pts) mu += p;
                mu *= (1.0 / static_cast<double>(scene_eval_pts.size()));
                cv::Matx33d cov = cv::Matx33d::zeros();
                for (const auto& p : scene_eval_pts) {
                    cv::Vec3d d = p - mu;
                    d -= u_fl * d.dot(u_fl);
                    cov += d * d.t();
                }
                cv::Matx33d U_c, Vt_c;
                cv::Vec3d W_c;
                cv::SVD::compute(cov, W_c, U_c, Vt_c);
                cv::Vec3d y_pca(Vt_c(0, 0), Vt_c(0, 1), Vt_c(0, 2));
                y_pca -= u_fl * y_pca.dot(u_fl);
                if (cv::norm(y_pca) > 1e-6) {
                    y_pca *= (1.0 / cv::norm(y_pca));
                    const cv::Vec3d cad_mid = 0.5 * (_cad_min + _cad_max);
                    for (int flip = 0; flip < 2; ++flip) {
                        cv::Vec3d y_try = (flip == 0) ? y_pca : -y_pca;
                        cv::Vec3d x_try = y_try.cross(u_fl);
                        x_try *= (1.0 / std::max(1e-6, cv::norm(x_try)));
                        ObjectPose cand_pca = pose_free;
                        cand_pca.R = cv::Matx33d(
                            x_try[0], y_try[0], u_fl[0],
                            x_try[1], y_try[1], u_fl[1],
                            x_try[2], y_try[2], u_fl[2]);
                        cand_pca.t = mu - cand_pca.R * cad_mid;
                        runTranslationAndYawOnlyIcp(scene_pts, cand_pca, *floor_plane, 8);
                        const BidirectionalConsensus c_pca = evaluateBidirectionalConsensus(
                            cand_pca.R, cand_pca.t, diag_fs, _mesh_pts, _mesh_normals,
                            scene_eval_pts, fx, fy, cx, cy, img_w, img_h, false, nullptr, &depth_z16, d_scale_fs);
                        if (c_pca.score > cons_floor.score) {
                            pose_floor = std::move(cand_pca);
                            cons_floor = c_pca;
                        }
                    }
                }
            }

            const double kFloorPriorBonus = _tracker.isTrackingActive()
                ? (_tracker.currentPose().floor_locked ? 0.030 : 0.015)
                : 0.025;
            const bool rmse_not_degraded =
                (cons_floor.rmse_m <= cons_free.rmse_m * 1.15 + 0.002);

            if (isInTargetWorkspace(pose_floor.t) &&
                rmse_not_degraded &&
                (cons_floor.score + kFloorPriorBonus > cons_free.score)) {
                pose = std::move(pose_floor);
                pose.floor_locked = true;
                pose.method = "icp_soft_floor_prior";
            } else {
                pose = std::move(pose_free);
                pose.floor_locked = false;
                pose.method = "icp_free_6dof";
            }
        } else {
            pose = std::move(pose_free);
            pose.floor_locked = false;
            pose.method = "icp_free_6dof";
        }

        R_final = pose.R;
        t_final = pose.t;
        pose.t_glass = t_final;
        const bool fold_c2 = (_symmetry_code >= 1);
        cv::Vec3d euler = rotationMatrixToEulerDeg(pose.R, fold_c2);
        pose.roll_deg = euler[0];
        pose.pitch_deg = euler[1];
        pose.yaw_deg = euler[2];

        computeVisibleCadSubset(R_final, t_final, _mesh_pts, _mesh_normals,
                                fx, fy, cx, cy, img_w, img_h, mesh_stride,
                                cad_vis_pts, cad_vis_norms, _real_bounding_diag_m);
        const cv::Matx33d R_check_inv = R_final.t();
        const double fit_thresh = std::clamp(_real_bounding_diag_m * 0.025, 0.006, 0.025);
        const double fit_thresh_sq = fit_thresh * fit_thresh;
        const size_t vis_step = (cad_vis_pts.size() > 1500) ? 2 : 1;
        int surf_inliers = 0;
        double inlier_dsq_sum = 0.0;
        for (const auto& p_sc : scene_eval_pts) {
            const cv::Vec3d p_cad = R_check_inv * (p_sc - t_final);
            double min_dsq = 1e10;
            for (size_t j = 0; j < cad_vis_pts.size(); j += vis_step) {
                const cv::Vec3d d = p_cad - cad_vis_pts[j];
                const double dsq = d.dot(d);
                if (dsq < min_dsq) min_dsq = dsq;
            }
            if (min_dsq <= fit_thresh_sq) {
                ++surf_inliers;
                inlier_dsq_sum += min_dsq;
            }
        }
        if (surf_inliers >= 12) {
            const double icp_rmse = std::sqrt(inlier_dsq_sum / static_cast<double>(surf_inliers));
            const double icp_fitness = static_cast<double>(surf_inliers) / static_cast<double>(scene_eval_pts.size());
            const double sigma = std::clamp(_real_bounding_diag_m * 0.022, 0.008, 0.028);
            const double surf_qual = std::exp(-(icp_rmse * icp_rmse) / (2.0 * sigma * sigma));
            const double mesh_conf = 0.65 * icp_fitness + 0.35 * (icp_fitness * surf_qual);
            pose.rmse_m = icp_rmse;
            pose.inlier_ratio = icp_fitness;
            pose.inliers_count = std::max(pose.inliers_count, surf_inliers);
            pose.confidence = std::clamp(
                static_cast<float>(std::max(mesh_conf, 0.65 * icp_fitness + 0.35 * static_cast<double>(pose.confidence))),
                0.10f, 0.99f);
        }
        return;
    }

    // FREE_6DOF: Widened foreground recovery + Multi-Hypothesis Flip/PCA ICP + Bidirectional Consensus
    const double diag = std::max(0.05, _real_bounding_diag_m);
    const cv::Vec3d cad_mid = 0.5 * (_cad_min + _cad_max);

    std::vector<cv::Vec3d> scene_sub;
    const size_t scene_step = std::max<size_t>(1, scene_pts.size() / 600);
    scene_sub.reserve(scene_pts.size() / scene_step + 1);
    for (size_t i = 0; i < scene_pts.size(); i += scene_step) {
        scene_sub.emplace_back(scene_pts[i]);
    }
    if (scene_sub.size() < 24) return;

    // Extract foreground subset around coarse pose only if cluster is substantially oversized vs CAD;
    // never crop an object-sized cluster around a potentially noisy coarse RANSAC seed.
    std::vector<cv::Vec3d> fg_pts;
    bool cluster_is_object_sized = false;
    {
        std::vector<double> xs, ys, zs;
        xs.reserve(scene_sub.size());
        ys.reserve(scene_sub.size());
        zs.reserve(scene_sub.size());
        for (const auto& p : scene_sub) {
            xs.push_back(p[0]);
            ys.push_back(p[1]);
            zs.push_back(p[2]);
        }
        std::sort(xs.begin(), xs.end());
        std::sort(ys.begin(), ys.end());
        std::sort(zs.begin(), zs.end());
        const size_t nq = xs.size();
        const size_t lo = static_cast<size_t>(0.03 * nq);
        const size_t hi = std::min(nq - 1, static_cast<size_t>(0.97 * nq));
        const double q_diag = std::sqrt((xs[hi] - xs[lo]) * (xs[hi] - xs[lo]) +
                                        (ys[hi] - ys[lo]) * (ys[hi] - ys[lo]) +
                                        (zs[hi] - zs[lo]) * (zs[hi] - zs[lo]));
        cluster_is_object_sized = (q_diag <= 1.42 * diag);
    }

    if (cluster_is_object_sized) {
        fg_pts = scene_sub;
    } else {
        std::vector<cv::Vec3d> coarse_vis, coarse_norms;
        const size_t c_stride = std::max<size_t>(1, _mesh_pts.size() / 1200);
        computeVisibleCadSubset(pose.R, pose.t, _mesh_pts, _mesh_normals,
                                fx, fy, cx, cy, img_w, img_h, c_stride, coarse_vis, coarse_norms);
        if (coarse_vis.size() < 24) {
            for (size_t i = 0; i < _mesh_pts.size(); i += c_stride) coarse_vis.emplace_back(_mesh_pts[i]);
        }
        const double fg_thresh = std::clamp(diag * 0.16, 0.028, 0.060);
        const double fg_thresh_sq = fg_thresh * fg_thresh;
        const cv::Matx33d R_inv0 = pose.R.t();
        fg_pts.reserve(scene_sub.size());
        for (const auto& p_sc : scene_sub) {
            const cv::Vec3d p_cad = R_inv0 * (p_sc - pose.t);
            double min_dsq = 1e10;
            for (size_t j = 0; j < coarse_vis.size(); j += 2) {
                const cv::Vec3d d = p_cad - coarse_vis[j];
                const double dsq = d.dot(d);
                if (dsq < min_dsq) min_dsq = dsq;
            }
            if (min_dsq <= fg_thresh_sq) fg_pts.push_back(p_sc);
        }
        if (fg_pts.size() < 24 || fg_pts.size() < scene_sub.size() / 4) {
            fg_pts = scene_sub;
        }
    }

    cv::Vec3d c_fg(0.0, 0.0, 0.0);
    for (const auto& p : fg_pts) c_fg += p;
    c_fg *= (1.0 / static_cast<double>(fg_pts.size()));

    const std::vector<double> search_scales = {
        std::clamp(diag * 0.16, 0.028, 0.060),
        std::clamp(diag * 0.08, 0.014, 0.030),
        std::clamp(diag * 0.035, 0.007, 0.014)
    };
    const std::vector<double> polish_scales = {
        std::clamp(diag * 0.060, 0.012, 0.026),
        std::clamp(diag * 0.028, 0.006, 0.014),
        std::clamp(diag * 0.013, 0.0035, 0.007)
    };
    const size_t search_fg_stride = std::max<size_t>(1, fg_pts.size() / 220);
    const size_t search_mesh_stride = std::max<size_t>(1, _mesh_pts.size() / 1200);
    const size_t polish_fg_stride = 1;
    const size_t polish_mesh_stride = (_mesh_pts.size() > 6000) ? 2 : 1;

    const std::vector<cv::Vec3f> fg_normals = computeObsNormalsFromDepth(fg_pts, depth_z16, intr, 1);

    struct PoseSeed {
        cv::Matx33d R;
        cv::Vec3d t;
        double bonus;
    };
    std::vector<PoseSeed> seeds;

    // 1. Candidate 0: As-Is (run ICP first so flips pivot around the surface-settled axis!)
    cv::Matx33d R_cand0 = pose.R;
    cv::Vec3d t_cand0 = pose.t;
    const cv::Vec3d t_recentered0 = computeVisibleSurfaceOffset(pose.R, c_fg, cad_mid, _mesh_pts, _mesh_normals);
    if (cv::norm(t_recentered0 - pose.t) > 0.018) {
        // Test BOTH original pose.t and visible-centroid-aligned t_recentered0
        cv::Matx33d R_a, R_b;
        cv::Vec3d t_a, t_b;
        runPointToPlaneIcpGeneric(pose.R, pose.t, _mesh_pts, _mesh_normals, fg_pts,
                                  search_fg_stride, search_mesh_stride, search_scales, 8,
                                  fx, fy, cx, cy, img_w, img_h, R_a, t_a);
        runPointToPlaneIcpGeneric(pose.R, t_recentered0, _mesh_pts, _mesh_normals, fg_pts,
                                  search_fg_stride, search_mesh_stride, search_scales, 8,
                                  fx, fy, cx, cy, img_w, img_h, R_b, t_b);
        auto sa = evaluateBidirectionalConsensus(R_a, t_a, diag, _mesh_pts, _mesh_normals, fg_pts, fx, fy, cx, cy, img_w, img_h, true, &fg_normals);
        auto sb = evaluateBidirectionalConsensus(R_b, t_b, diag, _mesh_pts, _mesh_normals, fg_pts, fx, fy, cx, cy, img_w, img_h, true, &fg_normals);
        if (sb.score > sa.score) { R_cand0 = R_b; t_cand0 = t_b; }
        else { R_cand0 = R_a; t_cand0 = t_a; }
    } else {
        runPointToPlaneIcpGeneric(pose.R, pose.t, _mesh_pts, _mesh_normals, fg_pts,
                                  search_fg_stride, search_mesh_stride, search_scales, 8,
                                  fx, fy, cx, cy, img_w, img_h, R_cand0, t_cand0);
    }

    auto score_cand0 = evaluateBidirectionalConsensus(R_cand0, t_cand0, diag, _mesh_pts, _mesh_normals, fg_pts, fx, fy, cx, cy, img_w, img_h, true, &fg_normals);

    double best_total = -1e9;
    cv::Matx33d best_R = pose.R;
    cv::Vec3d best_t = pose.t;
    BidirectionalConsensus best_cons;

    const double max_center_drift = std::max(0.065, 0.45 * diag);
    const double fs_depth_scale = (intr.depth_scale > 0.0) ? intr.depth_scale : 0.001;
    const bool use_free_space = !_is_floor_standing && !depth_z16.empty() && depth_z16.type() == CV_16UC1;
    auto considerSolution = [&](const cv::Matx33d& R_sol, const cv::Vec3d& t_sol,
                                const BidirectionalConsensus& c_sol, double bonus) {
        if (!isInTargetWorkspace(t_sol)) return;
        const cv::Vec3d pred_mid = R_sol * cad_mid + t_sol;
        if (cv::norm(pred_mid - c_fg) > max_center_drift + 0.35 * diag) return;
        const double inv_z_pen = (_is_floor_standing && R_sol(1, 2) > 0.35) ? -0.025 : 0.0;
        // Free-Space Carving: phạt giả thuyết đặt vật chất CAD vào vùng camera đã nhìn xuyên qua (nền trống)
        const double fs_viol = use_free_space
            ? computeFreeSpaceViolation(R_sol, t_sol, _mesh_pts, depth_z16, fx, fy, cx, cy, fs_depth_scale, diag)
            : 0.0;
        const double adj = c_sol.score + bonus + inv_z_pen - kFreeSpaceWeight * fs_viol;
        if (adj > best_total) {
            best_total = adj;
            best_R = R_sol;
            best_t = t_sol;
            best_cons = c_sol;
        }
    };
    considerSolution(R_cand0, t_cand0, score_cand0, 0.0);

    // 2. Transverse 180-deg Flips (Rx180/Ry180 compete purely on geometry to fix upside-down neck/cap;
    //    Rz180 carries a mild -0.004 hysteresis so Z-axis C2 objects keep AI front/back preference on ties)
    const cv::Matx33d Rx180(1.0,  0.0,  0.0,  0.0, -1.0,  0.0,  0.0,  0.0, -1.0);
    const cv::Matx33d Ry180(-1.0, 0.0,  0.0,  0.0,  1.0,  0.0,  0.0,  0.0, -1.0);
    const cv::Matx33d Rz180(-1.0, 0.0,  0.0,  0.0, -1.0,  0.0,  0.0,  0.0,  1.0);
    seeds.push_back(PoseSeed{R_cand0 * Rx180, computeVisibleSurfaceOffset(R_cand0 * Rx180, c_fg, cad_mid, _mesh_pts, _mesh_normals), -0.001});
    seeds.push_back(PoseSeed{R_cand0 * Ry180, computeVisibleSurfaceOffset(R_cand0 * Ry180, c_fg, cad_mid, _mesh_pts, _mesh_normals), -0.001});
    seeds.push_back(PoseSeed{R_cand0 * Rz180, computeVisibleSurfaceOffset(R_cand0 * Rz180, c_fg, cad_mid, _mesh_pts, _mesh_normals), -0.004});

    // 3. Pure 3D Free-Space SO(3) Multi-Hypothesis Search (Zero Table/Floor Dependency!)
    // Hoạt động cho vật thể ở BẤT KỲ tư thế nào trong không gian 3D (cầm trên tay, treo, nghiêng, hoặc trên bàn)
    // bằng cách kiểm tra toàn bộ 24 phép quay nhóm khối SO(3) (6 mặt x 4 góc 90 độ) + 36 góc xoay quanh 3 trục của R_cand0.
    if (score_cand0.fwd_fit < 0.92 || score_cand0.bwd_kernel < 0.85 || pose.method == "pca_fallback_seed") {
        cv::Matx33d cov = cv::Matx33d::zeros();
        for (const auto& p : fg_pts) {
            const cv::Vec3d d = p - c_fg;
            cov += d * d.t();
        }
        cv::Mat eig_vals, eig_vecs;
        cv::eigen(cv::Mat(cov), eig_vals, eig_vecs);
        cv::Vec3d v0(eig_vecs.at<double>(0, 0), eig_vecs.at<double>(0, 1), eig_vecs.at<double>(0, 2));
        cv::Vec3d v1(eig_vecs.at<double>(1, 0), eig_vecs.at<double>(1, 1), eig_vecs.at<double>(1, 2));
        v0 *= (1.0 / std::max(1e-9, cv::norm(v0)));
        v1 -= v0 * v0.dot(v1);
        v1 *= (1.0 / std::max(1e-9, cv::norm(v1)));
        cv::Vec3d v2 = v0.cross(v1);

        const cv::Matx33d R_obs_pca(
            v0[0], v1[0], v2[0],
            v0[1], v1[1], v2[1],
            v0[2], v1[2], v2[2]);

        // Tạo 24 ma trận hoán vị có dấu thuộc nhóm quay SO(3) (det = +1)
        // Bao phủ mọi trường hợp hoán vị trục (v0 <-> v1 <-> v2) khi vật thể xoay làm đổi tỷ lệ khung nhìn 2.5D.
        std::vector<cv::Matx33d> so3_cube_group;
        so3_cube_group.reserve(24);
        const int perms[6][3] = {
            {0, 1, 2}, {0, 2, 1}, {1, 0, 2},
            {1, 2, 0}, {2, 0, 1}, {2, 1, 0}
        };
        for (int p = 0; p < 6; ++p) {
            for (int sx : {-1, 1}) {
                for (int sy : {-1, 1}) {
                    for (int sz : {-1, 1}) {
                        cv::Matx33d P = cv::Matx33d::zeros();
                        P(0, perms[p][0]) = sx;
                        P(1, perms[p][1]) = sy;
                        P(2, perms[p][2]) = sz;
                        if (cv::determinant(P) > 0.5) {
                            so3_cube_group.push_back(P);
                        }
                    }
                }
            }
        }

        struct RankedSeed { double pre; cv::Matx33d R; cv::Vec3d t; };
        std::vector<cv::Matx33d> raw_rotations;
        raw_rotations.reserve(60);
        for (const auto& G : so3_cube_group) {
            raw_rotations.push_back(R_obs_pca * G);
        }
        for (int deg = 30; deg < 360; deg += 30) {
            const double rad = static_cast<double>(deg) * kPi / 180.0;
            const double cs = std::cos(rad), sn = std::sin(rad);
            const cv::Matx33d Rz(cs, -sn, 0.0,  sn, cs, 0.0,  0.0, 0.0, 1.0);
            const cv::Matx33d Ry(cs, 0.0,  sn, 0.0, 1.0, 0.0, -sn, 0.0,  cs);
            const cv::Matx33d Rx(1.0, 0.0, 0.0, 0.0, cs, -sn, 0.0,  sn,  cs);
            for (const auto& R_step : {Rz, Ry, Rx}) {
                raw_rotations.push_back(R_cand0 * R_step);
            }
        }

        const double d_scale_icp = (intr.depth_scale > 0.0) ? intr.depth_scale : 0.001;
        std::vector<RankedSeed> cand_pool(raw_rotations.size());
        cv::parallel_for_(cv::Range(0, static_cast<int>(raw_rotations.size())), [&](const cv::Range& range) {
            for (int idx = range.start; idx < range.end; ++idx) {
                const cv::Matx33d& R_try = raw_rotations[idx];
                const cv::Vec3d t_try = computeVisibleSurfaceOffset(R_try, c_fg, cad_mid, _mesh_pts, _mesh_normals);
                auto sc = evaluateBidirectionalConsensus(
                    R_try, t_try, diag, _mesh_pts, _mesh_normals,
                    fg_pts, fx, fy, cx, cy, img_w, img_h, true, &fg_normals, &depth_z16, d_scale_icp);
                const double inv_z_pen = (_is_floor_standing && R_try(1, 2) > 0.35) ? -0.025 : 0.0;
                cand_pool[idx] = RankedSeed{sc.score + inv_z_pen, R_try, t_try};
            }
        });

        std::sort(cand_pool.begin(), cand_pool.end(),
                  [](const RankedSeed& a, const RankedSeed& b) { return a.pre > b.pre; });

        // Chạy nhanh 3 vòng Coarse ICP song song trên top 16 hạt giống
        const size_t n_coarse = std::min<size_t>(16, cand_pool.size());
        const std::vector<double> coarse_scales = { std::clamp(0.08 * diag, 0.015, 0.045) };
        std::vector<RankedSeed> coarse_refined(n_coarse);
        cv::parallel_for_(cv::Range(0, static_cast<int>(n_coarse)), [&](const cv::Range& range) {
            for (int k = range.start; k < range.end; ++k) {
                cv::Matx33d R_c = cand_pool[k].R;
                cv::Vec3d t_c = cand_pool[k].t;
                runPointToPlaneIcpGeneric(cand_pool[k].R, cand_pool[k].t, _mesh_pts, _mesh_normals, fg_pts,
                                          std::max<size_t>(1, search_fg_stride * 2),
                                          std::max<size_t>(1, search_mesh_stride * 2),
                                          coarse_scales, 3, fx, fy, cx, cy, img_w, img_h, R_c, t_c);
                auto sc = evaluateBidirectionalConsensus(
                    R_c, t_c, diag, _mesh_pts, _mesh_normals,
                    fg_pts, fx, fy, cx, cy, img_w, img_h, true, &fg_normals, &depth_z16, d_scale_icp);
                const double inv_z_pen = (_is_floor_standing && R_c(1, 2) > 0.35) ? -0.025 : 0.0;
                coarse_refined[k] = RankedSeed{sc.score + inv_z_pen, R_c, t_c};
            }
        });
        std::sort(coarse_refined.begin(), coarse_refined.end(),
                  [](const RankedSeed& a, const RankedSeed& b) { return a.pre > b.pre; });

        const size_t take_top = std::min<size_t>(8, coarse_refined.size());
        for (size_t k = 0; k < take_top; ++k) {
            seeds.push_back(PoseSeed{coarse_refined[k].R, coarse_refined[k].t, 0.0});
        }
    }

    const double d_scale_fine = (intr.depth_scale > 0.0) ? intr.depth_scale : 0.001;
    struct FineResult { cv::Matx33d R; cv::Vec3d t; BidirectionalConsensus sc; double bonus; };
    std::vector<FineResult> fine_results(seeds.size());
    cv::parallel_for_(cv::Range(0, static_cast<int>(seeds.size())), [&](const cv::Range& range) {
        for (int idx = range.start; idx < range.end; ++idx) {
            const auto& sd = seeds[idx];
            cv::Matx33d R_out;
            cv::Vec3d t_out;
            runPointToPlaneIcpGeneric(sd.R, sd.t, _mesh_pts, _mesh_normals, fg_pts,
                                      search_fg_stride, search_mesh_stride, search_scales, 8,
                                      fx, fy, cx, cy, img_w, img_h, R_out, t_out);
            auto sc = evaluateBidirectionalConsensus(R_out, t_out, diag, _mesh_pts, _mesh_normals, fg_pts, fx, fy, cx, cy, img_w, img_h, true, &fg_normals, &depth_z16, d_scale_fine);
            fine_results[idx] = FineResult{R_out, t_out, sc, sd.bonus};
        }
    });
    for (const auto& fr : fine_results) {
        considerSolution(fr.R, fr.t, fr.sc, fr.bonus);
    }

    if (best_total <= -1e8) return;

    // 4. Final dense polish on winning hypothesis
    cv::Matx33d R_final = best_R;
    cv::Vec3d t_final = best_t;
    BidirectionalConsensus final_cons = best_cons;
    IcpObservability6DoF last_icp_obs;
    {
        cv::Matx33d R_pol;
        cv::Vec3d t_pol;
        IcpObservability6DoF pol_obs;
        runPointToPlaneIcpGeneric(best_R, best_t, _mesh_pts, _mesh_normals, fg_pts,
                                  polish_fg_stride, polish_mesh_stride, polish_scales, 15,
                                  fx, fy, cx, cy, img_w, img_h, R_pol, t_pol,
                                  nullptr, 0.0, &pol_obs, &fg_normals, nullptr, nullptr, 0.0, diag);
        if (isInTargetWorkspace(t_pol) && cv::norm((R_pol * cad_mid + t_pol) - c_fg) <= max_center_drift + 0.35 * diag) {
            auto pol_cons = evaluateBidirectionalConsensus(R_pol, t_pol, diag, _mesh_pts, _mesh_normals, fg_pts, fx, fy, cx, cy, img_w, img_h, false, &fg_normals, &depth_z16, d_scale_fine);
            if (pol_obs.valid) {
                last_icp_obs = pol_obs;
            }
            if (pol_cons.score >= best_cons.score - 0.005) {
                R_final = R_pol;
                t_final = t_pol;
                final_cons = pol_cons;
            }
        }
    }

    const double max_drift = std::clamp(diag * 0.48, 0.085, 0.160);
    if ((cv::norm(t_final - pose.t) > max_drift && cv::norm((R_final * cad_mid + t_final) - c_fg) > max_center_drift) ||
        !isInTargetWorkspace(t_final)) {
        return;
    }

    // Chuẩn hóa góc tự xoay (Spin Stabilization) cho mọi vật thể đối xứng tròn xoay SO(2) (cốc giấy, lon, chai tròn)
    // bất kể chiều cao ngắn hay dài, giữ mặt hộp luôn hướng trực diện camera thay vì xoay chéo 45° phình ngang.
    applySo2SpinStabilization(R_final, t_final);

    pose.R = R_final;
    pose.t = t_final;
    pose.t_glass = t_final;
    cv::Vec3d euler = rotationMatrixToEulerDeg(pose.R, false);
    pose.roll_deg = euler[0];
    pose.pitch_deg = euler[1];
    pose.yaw_deg = euler[2];
    pose.method = "universal_mesh_icp";

    // Quét 360° quanh trục yếu tại pha SEARCHING (chỉ chạy khi vật có phần nhô bất đối xứng _protrusion_indices)
    if (!_is_so2_rot_symmetric && !_is_floor_standing && !_protrusion_indices.empty() && !depth_z16.empty()) {
        cv::Vec3d weak_ax = last_icp_obs.valid
            ? last_icp_obs.weak_axis_cam
            : cv::Vec3d(pose.R(0, 2), pose.R(1, 2), pose.R(2, 2));
        std::vector<cv::Vec3f> fg_pts_f;
        fg_pts_f.reserve(fg_pts.size());
        for (const auto& p : fg_pts) fg_pts_f.emplace_back(static_cast<float>(p[0]), static_cast<float>(p[1]), static_cast<float>(p[2]));
        double lobe_after = 0.0;
        if (refineWeakAxisFull360(pose, weak_ax, fg_pts_f, depth_z16, _last_fg_mask_2d, intr, /*is_tracking=*/false, &lobe_after)) {
            const cv::Matx33d R_keep = pose.R;
            const cv::Vec3d   t_keep = pose.t;
            cv::Matx33d R_stab = pose.R;
            cv::Vec3d   t_stab = pose.t;
            runPointToPlaneIcpGeneric(pose.R, pose.t, _mesh_pts, _mesh_normals, fg_pts,
                                      polish_fg_stride, polish_mesh_stride, {polish_scales.back()}, 2,
                                      fx, fy, cx, cy, img_w, img_h, R_stab, t_stab,
                                      &R_keep, 0.015 * diag * diag, &last_icp_obs, &fg_normals, nullptr, &t_keep, 0.008, diag);
            if (isInTargetWorkspace(t_stab)) {
                pose.R = R_stab;
                pose.t = t_stab;
                pose.t_glass = t_stab;
                const cv::Vec3d e2 = rotationMatrixToEulerDeg(pose.R, false);
                pose.roll_deg = e2[0];
                pose.pitch_deg = e2[1];
                pose.yaw_deg = e2[2];
                final_cons = evaluateBidirectionalConsensus(
                    pose.R, pose.t, diag, _mesh_pts, _mesh_normals, fg_pts,
                    fx, fy, cx, cy, img_w, img_h, false, &fg_normals, &depth_z16, d_scale_fine);
            }
        }
    }

    if (last_icp_obs.valid) {
        pose.observability_valid = true;
        pose.weak_rot_axis_count = last_icp_obs.weak_rot_count;
        pose.weak_trans_axis_count = last_icp_obs.weak_trans_count;
        pose.rot_cond_ratio = last_icp_obs.rot_cond_ratio;
        pose.trans_cond_ratio = last_icp_obs.trans_cond_ratio;
    }
    const int surf_inliers = static_cast<int>(std::round(final_cons.fwd_fit * static_cast<double>(fg_pts.size())));
    pose.rmse_m = final_cons.rmse_m;
    pose.inlier_ratio = final_cons.fwd_fit;
    pose.inliers_count = std::max(pose.inliers_count, surf_inliers);
    const double bidir_conf = std::clamp(final_cons.score + 0.05, 0.05, 0.99);
    pose.confidence = std::clamp(
        static_cast<float>(0.88 * bidir_conf + 0.12 * static_cast<double>(pose.confidence)),
        0.05f, 0.99f);
}

void UniversalPoseEstimator::refinePoseUniversalCrease2D3D(ObjectPose& pose,
                                                           const cv::Mat& rgb,
                                                           const CameraIntrinsics& intr) const
{
    if (!pose.valid || rgb.empty() || _cad_feature_edges.empty()) return;
    // Skip OBB-box fallback edges (<=16 edges) on smooth/curved FREE_6DOF parts
    // so RGB Canny clutter does not pull the 3D pose away from the fitted depth surface.
    if (!_is_floor_standing && _cad_feature_edges.size() <= 16) return;

    cv::Mat gray, edges, dt;
    if (rgb.channels() == 3) cv::cvtColor(rgb, gray, cv::COLOR_BGR2GRAY);
    else gray = rgb;

    cv::Canny(gray, edges, 40, 120);
    cv::Mat inv_edges = 255 - edges;
    cv::distanceTransform(inv_edges, dt, cv::DIST_L2, 3);

    const double fx = (intr.fx > 100.0) ? intr.fx : 608.215;
    const double fy = (intr.fy > 100.0) ? intr.fy : 608.128;
    const double cx = (intr.ppx > 10.0) ? intr.ppx : ((intr.cx > 10.0) ? intr.cx : (0.5 * rgb.cols));
    const double cy = (intr.ppy > 10.0) ? intr.ppy : ((intr.cy > 10.0) ? intr.cy : (0.5 * rgb.rows));

    auto evalChamfer = [&](const cv::Matx33d& R_try, const cv::Vec3d& t_try) -> double {
        double sum = 0.0;
        int valid = 0;
        for (const auto& e : _cad_feature_edges) {
            for (float a : {0.2f, 0.5f, 0.8f}) {
                cv::Vec3f p_local = e.p0 * (1.0f - a) + e.p1 * a;
                cv::Vec3d p_cam = R_try * cv::Vec3d(p_local) + t_try;
                if (p_cam[2] <= 0.15) continue;
                int u = static_cast<int>(std::round(fx * p_cam[0] / p_cam[2] + cx));
                int v = static_cast<int>(std::round(fy * p_cam[1] / p_cam[2] + cy));
                if (u >= 0 && u < dt.cols && v >= 0 && v < dt.rows) {
                    sum += std::min(25.0f, dt.at<float>(v, u));
                    ++valid;
                }
            }
        }
        return (valid > 6) ? (sum / valid) : 1e6;
    };

    const double scale_k = std::clamp(_real_bounding_diag_m, 0.15, 1.15);
    double best_cost = evalChamfer(pose.R, pose.t);
    for (double dz_u : {-0.014, -0.006, 0.0, 0.006, 0.014}) {
        for (double dx_u : {-0.010, 0.0, 0.010}) {
            cv::Vec3d t_try = pose.t + cv::Vec3d(dx_u * scale_k, 0.0, dz_u * scale_k);
            double c = evalChamfer(pose.R, t_try);
            if (c < best_cost) {
                best_cost = c;
                pose.t = t_try;
                pose.t_glass = t_try;
            }
        }
    }
}

    ObjectPose UniversalPoseEstimator::estimateSingleCluster(const std::vector<cv::Vec3f>& sampled_pts,
                                                         const std::vector<cv::Vec3f>& dense_pts,
                                                         const cv::Vec4d& floor_plane,
                                                         bool floor_detected,
                                                         double floor_pitch_deg,
                                                         const cv::Mat& rgb,
                                                         const CameraIntrinsics& intr,
                                                         int img_w,
                                                         int img_h,
                                                         double* out_ai_ms,
                                                         const cv::Mat& depth_z16) const
{
    ObjectPose pose;
    pose.model_name = _model_name;
    if (sampled_pts.size() < 16) return pose;

    // Chuẩn hóa đám mây điểm quan sát về tâm (0,0,0) và chia cho _real_bounding_diag_m (FREE_6DOF)
    // khớp 100% với: pts_cam_norm = (pts_cam - centroid) / self.cad_diag trong dataset_hierarchy.py,
    // đồng thời giữ nguyên tọa độ camera-space (sampled_pts) cho Kabsch / ICP.
    std::vector<cv::Vec3f> ai_input_pts = sampled_pts;
    if (!ai_input_pts.empty()) {
        double sx = 0.0, sy = 0.0, sz = 0.0;
        for (const auto& p : ai_input_pts) {
            sx += p[0];
            sy += p[1];
            sz += p[2];
        }
        const float inv_n = 1.0f / static_cast<float>(ai_input_pts.size());
        const float cx_pt = static_cast<float>(sx) * inv_n;
        const float cy_pt = static_cast<float>(sy) * inv_n;
        const float cz_pt = static_cast<float>(sz) * inv_n;
        const float inv_diag = 1.0f / std::max(0.05f, static_cast<float>(_real_bounding_diag_m));
        for (auto& p : ai_input_pts) {
            p[0] = (p[0] - cx_pt) * inv_diag;
            p[1] = (p[1] - cy_pt) * inv_diag;
            p[2] = (p[2] - cz_pt) * inv_diag;
        }
    }

    auto t_ai_0 = std::chrono::steady_clock::now();
    std::vector<float> obs_desc;
    if (!runInference(ai_input_pts, obs_desc)) {
        if (out_ai_ms) *out_ai_ms = 0.0;
        return pose;
    }
    auto t_ai_1 = std::chrono::steady_clock::now();
    if (out_ai_ms) {
        *out_ai_ms = std::chrono::duration<double, std::milli>(t_ai_1 - t_ai_0).count();
    }

    pose = solveRansacKabsch(sampled_pts, obs_desc, floor_plane, floor_detected);
    if (!pose.valid) return pose;

    const std::vector<cv::Vec3f>& icp_cloud = dense_pts.empty() ? sampled_pts : dense_pts;
    refineMultiScaleMeshICP(icp_cloud, pose, intr, depth_z16,
                            floor_detected ? &floor_plane : nullptr, floor_detected);

    // Kiểm tra đối xứng 180 độ (Azimuthal quanh trục đứng vert_ax & Polar đầu-đáy) bằng biên dạng cạnh 2D trên ảnh RGB
    if (!_is_floor_standing && !rgb.empty() && !_mesh_pts.empty()) {
        const cv::Vec3d cad_span = _cad_max - _cad_min;
        int vert_ax = 2;
        if (cad_span[0] >= cad_span[1] && cad_span[0] >= cad_span[2]) vert_ax = 0;
        else if (cad_span[1] >= cad_span[0] && cad_span[1] >= cad_span[2]) vert_ax = 1;
        for (int a = 0; a < 3; ++a) {
            if (std::abs(pose.R(1, a)) > 0.72) {
                vert_ax = a;
                break;
            }
        }
        const int s_ax1 = (vert_ax + 1) % 3;
        const int s_ax2 = (vert_ax + 2) % 3;
        {
            cv::Mat gray, edges, inv_edges, dt;
            if (rgb.channels() == 3) cv::cvtColor(rgb, gray, cv::COLOR_BGR2GRAY);
            else gray = rgb;
            cv::Canny(gray, edges, 40, 120);
            cv::bitwise_not(edges, inv_edges);
            cv::distanceTransform(inv_edges, dt, cv::DIST_L2, 3);

            const double fx = (intr.fx > 100.0) ? intr.fx : 600.0;
            const double fy = (intr.fy > 100.0) ? intr.fy : fx;
            const double cx = (intr.ppx > 10.0) ? intr.ppx : ((intr.cx > 10.0) ? intr.cx : 0.5 * img_w);
            const double cy = (intr.ppy > 10.0) ? intr.ppy : ((intr.cy > 10.0) ? intr.cy : 0.5 * img_h);

            // 1. Azimuthal 180-deg flip around vert_ax (giữ nguyên cực đứng vert_ax, đảo hướng ngang s_ax1/s_ax2)
            cv::Matx33d R_azim_local = cv::Matx33d::eye();
            R_azim_local(s_ax1, s_ax1) = -1.0;
            R_azim_local(s_ax2, s_ax2) = -1.0;

            // 2. Polar 180-deg flip (đảo cực vert_ax nếu đang bị lộn ngược)
            cv::Matx33d R_pole_local = cv::Matx33d::eye();
            R_pole_local(vert_ax, vert_ax) = -1.0;
            R_pole_local(s_ax2, s_ax2) = -1.0;

            const cv::Vec3d cad_mid = 0.5 * (_cad_min + _cad_max);
            const cv::Vec3d world_mid = pose.R * cad_mid + pose.t;

            auto eval2DEdgeDist = [&](const cv::Matx33d& R_test, const cv::Vec3d& t_test) -> double {
                std::vector<cv::Vec3d> vis_pts, vis_norms;
                const size_t vis_stride = std::max<size_t>(1, _mesh_pts.size() / 400);
                computeVisibleCadSubset(R_test, t_test, _mesh_pts, _mesh_normals,
                                        fx, fy, cx, cy, img_w, img_h, vis_stride, vis_pts, vis_norms);
                if (vis_pts.empty()) return 1e6;
                double sum_dt = 0.0;
                int cnt = 0;
                for (const auto& vp : vis_pts) {
                    const cv::Vec3d p_cam = R_test * vp + t_test;
                    if (p_cam[2] <= 0.05) continue;
                    const int u = static_cast<int>(std::round(p_cam[0] * fx / p_cam[2] + cx));
                    const int v = static_cast<int>(std::round(p_cam[1] * fy / p_cam[2] + cy));
                    if (u >= 0 && u < dt.cols && v >= 0 && v < dt.rows) {
                        sum_dt += std::min(12.0, static_cast<double>(dt.at<float>(v, u)));
                        ++cnt;
                    }
                }
                return (cnt >= 10) ? (sum_dt / cnt) : 1e6;
            };

            double best_err = eval2DEdgeDist(pose.R, pose.t);
            cv::Matx33d best_R_2d = pose.R;
            cv::Vec3d best_t_2d = pose.t;
            bool changed_2d = false;

            for (const cv::Matx33d& R_local : {R_azim_local, R_pole_local}) {
                const cv::Matx33d R_try = pose.R * R_local;
                for (const cv::Vec3d& t_try : {pose.t, world_mid - R_try * cad_mid}) {
                    const double err_try = eval2DEdgeDist(R_try, t_try);
                    if (err_try + 0.30 < best_err) {
                        best_err = err_try;
                        best_R_2d = R_try;
                        best_t_2d = t_try;
                        changed_2d = true;
                    }
                }
            }
            if (changed_2d && !icp_cloud.empty()) {
                std::vector<cv::Vec3d> fg_eval;
                const size_t step_e = std::max<size_t>(1, icp_cloud.size() / 250);
                fg_eval.reserve(icp_cloud.size() / step_e + 1);
                for (size_t i = 0; i < icp_cloud.size(); i += step_e) {
                    fg_eval.emplace_back(icp_cloud[i]);
                }
                const double diag_e = std::max(0.05, _real_bounding_diag_m);
                const auto cons_old = evaluateBidirectionalConsensus(
                    pose.R, pose.t, diag_e, _mesh_pts, _mesh_normals, fg_eval, fx, fy, cx, cy, img_w, img_h, false);
                const auto cons_2d = evaluateBidirectionalConsensus(
                    best_R_2d, best_t_2d, diag_e, _mesh_pts, _mesh_normals, fg_eval, fx, fy, cx, cy, img_w, img_h, false);
                if (cons_2d.score + 0.010 < cons_old.score) {
                    changed_2d = false;
                }
            }
            if (changed_2d) {
                pose.R = best_R_2d;
                pose.t = best_t_2d;
                applySo2SpinStabilization(pose.R, pose.t);
                pose.t_glass = pose.t;
                const cv::Vec3d euler = rotationMatrixToEulerDeg(pose.R, false);
                pose.roll_deg = euler[0];
                pose.pitch_deg = euler[1];
                pose.yaw_deg = euler[2];
            }
        }
    }

    if (_is_floor_standing || icp_cloud.size() < 250) {
        refinePoseUniversalCrease2D3D(pose, rgb, intr);
    }
    resolveColorSymmetryOrientation(pose, rgb, depth_z16, intr);
    pose.bbox_2d = projectCadBoundingBox(pose.R, pose.t, intr, img_w, img_h, &pose.corners_2d);

    pose.cluster_points_count = static_cast<int>(icp_cloud.size());
    pose.valid_depth_pts = static_cast<int>(icp_cloud.size());
    pose.floor_locked = (_is_floor_standing && floor_detected && pose.method == "icp_soft_floor_prior");
    pose.floor_pitch_deg = floor_pitch_deg;
    pose.sparse_depth_fallback = (pose.valid_depth_pts < 250);
    pose.segmented_points = icp_cloud;
    return pose;
}

bool UniversalPoseEstimator::rescorePoseUnclipped(ObjectPose& pose,
                                                  const std::vector<cv::Vec3f>& full_fg_pts,
                                                  const cv::Mat& depth_z16,
                                                  const CameraIntrinsics& intr,
                                                  int img_w,
                                                  int img_h,
                                                  bool strict_clutter_gate) const
{
    if (_is_floor_standing || !pose.valid || full_fg_pts.empty() || _mesh_pts.empty()) return true;

    const double diag = std::max(0.05, _real_bounding_diag_m);
    const double pad = std::clamp(0.068 * diag, 0.008, 0.018);
    const cv::Matx33d R_inv = pose.R.t();

    // Collect unclipped points inside the tight rotated CAD OBB so adjacent objects do not corrupt fit/RMSE
    std::vector<cv::Vec3d> local_raw;
    local_raw.reserve(1024);
    for (const auto& p : full_fg_pts) {
        const cv::Vec3d pc = R_inv * (cv::Vec3d(p) - pose.t);
        if (pc[0] >= _cad_min[0] - pad && pc[0] <= _cad_max[0] + pad &&
            pc[1] >= _cad_min[1] - pad && pc[1] <= _cad_max[1] + pad &&
            pc[2] >= _cad_min[2] - pad && pc[2] <= _cad_max[2] + pad) {
            local_raw.emplace_back(p);
        }
    }
    if (local_raw.size() < 8) {
        pose.confidence = 0.05f;
        pose.inliers_count = 0;
        return false;
    }

    std::vector<cv::Vec3d> unclipped;
    unclipped.reserve(std::min<size_t>(local_raw.size(), 600));
    const size_t step = std::max<size_t>(1, local_raw.size() / 600);
    for (size_t i = 0; i < local_raw.size(); i += step) {
        unclipped.push_back(local_raw[i]);
    }

    const double fx = (intr.fx > 100.0) ? intr.fx : 608.215;
    const double fy = (intr.fy > 100.0) ? intr.fy : 608.128;
    const double cx = (intr.ppx > 10.0) ? intr.ppx : ((intr.cx > 10.0) ? intr.cx : 0.5 * img_w);
    const double cy = (intr.ppy > 10.0) ? intr.ppy : ((intr.cy > 10.0) ? intr.cy : 0.5 * img_h);

    const double d_scale_res = (intr.depth_scale > 0.0) ? intr.depth_scale : 0.001;
    const std::vector<cv::Vec3f> unclipped_normals = computeObsNormalsFromDepth(unclipped, depth_z16, intr, 2);
    auto cons = evaluateBidirectionalConsensus(pose.R, pose.t, diag,
                                             _mesh_pts, _mesh_normals, unclipped,
                                             fx, fy, cx, cy, img_w, img_h, false,
                                             &unclipped_normals, &depth_z16, d_scale_res);

    if (cons.score > -100.0) {
        pose.confidence = std::clamp(static_cast<float>(cons.score + 0.05), 0.05f, 0.99f);
        pose.rmse_m = cons.rmse_m;
        pose.inlier_ratio = cons.fwd_fit;
        pose.inliers_count = std::max(pose.inliers_count, static_cast<int>(std::round(cons.fwd_fit * local_raw.size())));
    } else if (strict_clutter_gate) {
        pose.confidence = 0.05f;
        return false;
    }

    if (local_raw.size() < 36) {
        double empty_behind_frac = 0.0, ring_jump_frac = 1.0, wide_out_frac = 1.0, wide_convex_ratio = 1.0;
        int ring_tot = 0;
        computeSilhouetteAndEmptyBehind(pose.R, pose.t, _mesh_pts, depth_z16,
                                        fx, fy, cx, cy, diag,
                                        empty_behind_frac, ring_jump_frac,
                                        wide_out_frac, wide_convex_ratio, ring_tot);
        if (empty_behind_frac > 0.20) {
            pose.confidence = 0.05f;
            return false;
        }
        return !strict_clutter_gate;
    }

    // Lateral Depth Detachment: chặn mảng tường/bàn phẳng liên tục, nhưng KHÔNG loại oan vật thể 3D đang được tay cầm hai bên!
    const bool verified_active_track = (_tracker.isTrackingActive() &&
                                        (pose.method == "warm_start_icp" || pose.method == "weak_axis_recheck") &&
                                        cons.fwd_fit >= 0.85 &&
                                        cons.rmse_m <= std::max(0.0065, 0.045 * diag));
    if (!verified_active_track && !depth_z16.empty() && depth_z16.type() == CV_16UC1 && img_w > 0 && img_h > 0) {
        const cv::Rect2f pb = projectCadBoundingBox(pose.R, pose.t, intr, img_w, img_h);
        const int bw = static_cast<int>(std::round(pb.width));
        const int bh = static_cast<int>(std::round(pb.height));
        if (bw >= 12 && bh >= 16) {
            const int v0 = std::clamp(static_cast<int>(std::round(pb.y)) + bh / 5, 0, depth_z16.rows - 1);
            const int v1 = std::clamp(static_cast<int>(std::round(pb.y)) + 4 * bh / 5, 0, depth_z16.rows - 1);
            const int bx0 = static_cast<int>(std::round(pb.x));
            const int bx1 = bx0 + bw;
            const int pad_in = std::max(3, bw / 8);
            const int pad_out = std::max(10, bw / 4);
            const double d_scale = (intr.depth_scale > 0.0) ? intr.depth_scale : 0.001;
            const double coplanar_tol = std::max(0.035, 0.22 * diag);
            int coplanar_l = 0, valid_l = 0, coplanar_r = 0, valid_r = 0;
            double sum_zl = 0.0, sum_zr = 0.0, sum_zc = 0.0;
            int cnt_zc = 0;
            const int uc0 = std::clamp(bx0 + 3 * bw / 8, 0, depth_z16.cols - 1);
            const int uc1 = std::clamp(bx0 + 5 * bw / 8, 0, depth_z16.cols - 1);
            for (int v = v0; v <= v1; v += 2) {
                const uint16_t* d_row = depth_z16.ptr<uint16_t>(v);
                for (int u = std::max(0, bx0 - pad_out); u < std::max(0, bx0 - pad_in); ++u) {
                    if (d_row[u] == 0) continue;
                    const double zv = d_row[u] * d_scale;
                    ++valid_l;
                    sum_zl += zv;
                    if (std::abs(zv - pose.t[2]) < coplanar_tol) ++coplanar_l;
                }
                for (int u = std::min(depth_z16.cols - 1, bx1 + pad_in); u < std::min(depth_z16.cols - 1, bx1 + pad_out); ++u) {
                    if (d_row[u] == 0) continue;
                    const double zv = d_row[u] * d_scale;
                    ++valid_r;
                    sum_zr += zv;
                    if (std::abs(zv - pose.t[2]) < coplanar_tol) ++coplanar_r;
                }
                for (int u = uc0; u <= uc1; u += 2) {
                    if (d_row[u] > 0) {
                        sum_zc += d_row[u] * d_scale;
                        ++cnt_zc;
                    }
                }
            }
            // Kiểm tra độ lồi 3D thực sự: tường/mặt bàn phẳng có tâm đồng phẳng với 2 biên (protrusion ~ 0),
            // còn vật 3D cầm trong lòng bàn tay có tâm nhô gần camera hơn ngón tay 2 bên!
            bool has_3d_protrusion = false;
            if (cnt_zc >= 8 && (valid_l >= 6 || valid_r >= 6)) {
                const double z_center = sum_zc / cnt_zc;
                const double z_side = (valid_l >= 6 && valid_r >= 6)
                    ? 0.5 * (sum_zl / valid_l + sum_zr / valid_r)
                    : ((valid_l >= 6) ? (sum_zl / valid_l) : (sum_zr / valid_r));
                const double min_dim = std::max(0.02, std::min({_cad_max[0] - _cad_min[0],
                                                                _cad_max[1] - _cad_min[1],
                                                                _cad_max[2] - _cad_min[2]}));
                has_3d_protrusion = ((z_side - z_center) >= std::max(0.010, 0.16 * min_dim));
            }
            const bool both_coplanar = !has_3d_protrusion &&
                                       (valid_l >= 8 && valid_r >= 8 &&
                                        static_cast<double>(coplanar_l) / valid_l > 0.60 &&
                                        static_cast<double>(coplanar_r) / valid_r > 0.60);
            const int tot_v = valid_l + valid_r;
            const bool mostly_coplanar = !has_3d_protrusion &&
                                         (tot_v >= 20 &&
                                          static_cast<double>(coplanar_l + coplanar_r) / tot_v > 0.72);

            // One-Sided Flat Panel Gate (e.g. monitor edge): 1 side strongly coplanar + paper-thin box depth spread
            bool one_sided_flat_panel = false;
            const double frac_l = (valid_l >= 14) ? (static_cast<double>(coplanar_l) / valid_l) : 0.0;
            const double frac_r = (valid_r >= 14) ? (static_cast<double>(coplanar_r) / valid_r) : 0.0;
            if (std::max(frac_l, frac_r) > 0.75) {
                std::vector<double> box_zs;
                box_zs.reserve(64);
                const int u_in0 = std::max(0, bx0 + pad_in);
                const int u_in1 = std::min(depth_z16.cols - 1, bx1 - pad_in);
                for (int v = v0; v <= v1; v += 4) {
                    const uint16_t* d_row = depth_z16.ptr<uint16_t>(v);
                    for (int u = u_in0; u <= u_in1; u += 4) {
                        if (d_row[u] > 0) box_zs.push_back(d_row[u] * d_scale);
                    }
                }
                if (box_zs.size() >= 16) {
                    std::sort(box_zs.begin(), box_zs.end());
                    const double z_spread = box_zs[9 * box_zs.size() / 10] - box_zs[box_zs.size() / 10];
                    const double min_cad_dim = std::max(0.02, std::min({_cad_max[0] - _cad_min[0],
                                                                         _cad_max[1] - _cad_min[1],
                                                                         _cad_max[2] - _cad_min[2]}));
                    if (z_spread < 0.15 * min_cad_dim) {
                        one_sided_flat_panel = true;
                    }
                }
            }

            // Axial End Detachment for horizontally elongated structures (e.g. arm across keyboard)
            bool axial_end_attached = false;
            if (bw > 1.35 * bh) {
                const int v_full0 = std::clamp(static_cast<int>(std::round(pb.y)), 0, depth_z16.rows - 1);
                const int v_full1 = std::clamp(static_cast<int>(std::round(pb.y)) + bh, 0, depth_z16.rows - 1);
                int end_cop_l = 0, end_val_l = 0, end_cop_r = 0, end_val_r = 0;
                for (int v = v_full0; v <= v_full1; v += 2) {
                    const uint16_t* d_row = depth_z16.ptr<uint16_t>(v);
                    for (int u = std::max(0, bx0 - pad_out); u < std::max(0, bx0); ++u) {
                        if (d_row[u] == 0) continue;
                        ++end_val_l;
                        if (std::abs(d_row[u] * d_scale - pose.t[2]) < coplanar_tol) ++end_cop_l;
                    }
                    for (int u = std::min(depth_z16.cols - 1, bx1); u < std::min(depth_z16.cols - 1, bx1 + pad_out); ++u) {
                        if (d_row[u] == 0) continue;
                        ++end_val_r;
                        if (std::abs(d_row[u] * d_scale - pose.t[2]) < coplanar_tol) ++end_cop_r;
                    }
                }
                if ((end_val_l >= 14 && static_cast<double>(end_cop_l) / end_val_l > 0.65) ||
                    (end_val_r >= 14 && static_cast<double>(end_cop_r) / end_val_r > 0.65)) {
                    axial_end_attached = true;
                }
            }

            if (both_coplanar || mostly_coplanar || one_sided_flat_panel || axial_end_attached) {
                pose.valid = false;
                pose.confidence = std::min(pose.confidence, 0.30f);
                return false;
            }
        }
    }

    if (verified_active_track) {
        return true;
    }

    const bool is_cluttered = (full_fg_pts.size() > std::max<size_t>(400, local_raw.size() * 3 / 2));
    if (!is_cluttered) {
        return true;
    }

    // 0. In-frame visibility guard in cluttered scenes (rejects partially off-screen wall/armrest crops)
    if (strict_clutter_gate && img_w > 0 && img_h > 0) {
        int tot_proj = 0;
        int in_frame = 0;
        const size_t p_stride = std::max<size_t>(1, _mesh_pts.size() / 400);
        for (size_t i = 0; i < _mesh_pts.size(); i += p_stride) {
            const cv::Vec3d pc = pose.R * cv::Vec3d(_mesh_pts[i]) + pose.t;
            if (pc[2] <= 0.10) continue;
            const double u = fx * pc[0] / pc[2] + cx;
            const double v = fy * pc[1] / pc[2] + cy;
            ++tot_proj;
            if (u >= 6.0 && u < img_w - 6.0 && v >= 6.0 && v < img_h - 6.0) {
                ++in_frame;
            }
        }
        if (tot_proj >= 20 && static_cast<double>(in_frame) < 0.90 * static_cast<double>(tot_proj)) {
            pose.confidence = 0.05f;
            return false;
        }
    }

    // 1. Physical Non-Planarity Check vs predicted visible CAD PCA spread (rejects 1D strips & flat plane patches)
    const size_t vis_stride = std::max<size_t>(1, _mesh_pts.size() / 800);
    std::vector<cv::Vec3d> vis_pts, vis_norms;
    computeVisibleCadSubset(pose.R, pose.t, _mesh_pts, _mesh_normals,
                            fx, fy, cx, cy, img_w, img_h, vis_stride, vis_pts, vis_norms);
    if (vis_pts.size() >= 20 && unclipped.size() >= 20) {
        const cv::Vec3d vis_sig = computePcaSigmas(vis_pts);
        const cv::Vec3d obs_sig = computePcaSigmas(unclipped);
        if (vis_sig[2] >= 0.0040 && (obs_sig[2] < 0.28 * vis_sig[2] || obs_sig[1] < 0.40 * vis_sig[1])) {
            pose.confidence = std::max(0.05f, pose.confidence * 0.35f);
            if (strict_clutter_gate) return false;
        }
    }

    // 2. Z-Buffer Free-Space & Outer Boundary Convexity/Discontinuity Verification
    double empty_behind_frac = 0.0;
    double ring_jump_frac = 1.0;
    double wide_out_frac = 1.0;
    double wide_convex_ratio = 1.0;
    int ring_tot = 0;
    computeSilhouetteAndEmptyBehind(pose.R, pose.t, _mesh_pts, depth_z16,
                                    fx, fy, cx, cy, diag,
                                    empty_behind_frac, ring_jump_frac,
                                    wide_out_frac, wide_convex_ratio, ring_tot);
    const bool concave_crease = (ring_tot >= 40 && (wide_out_frac < 0.14 || wide_convex_ratio < 0.24));
    const int min_ring_tot = strict_clutter_gate ? 24 : 40;
    const double min_ring_jump = strict_clutter_gate ? 0.45 : 0.36;
    if (empty_behind_frac > 0.16 || (ring_tot >= min_ring_tot && ring_jump_frac < min_ring_jump) || concave_crease) {
        pose.confidence = std::max(0.05f, pose.confidence * 0.40f);
        if (strict_clutter_gate) return false;
    }

    const double sil_adj = 0.08 * std::clamp((ring_jump_frac - 0.40) / 0.35, -0.5, 1.0)
                         - 0.18 * empty_behind_frac;
    pose.confidence = std::clamp(static_cast<float>(static_cast<double>(pose.confidence) + sil_adj), 0.05f, 0.99f);

    if (strict_clutter_gate) {
        const double max_clutter_rmse = std::clamp(0.082 * diag, 0.012, 0.028);
        if (pose.rmse_m > max_clutter_rmse || pose.inlier_ratio < 0.48) {
            pose.confidence = std::min(pose.confidence, 0.35f);
            return false;
        }
    }
    return true;
}

std::vector<ObjectPose> UniversalPoseEstimator::proposeDepthHoleSeeds(
    const cv::Mat& rgb,
    const cv::Mat& depth_z16,
    const CameraIntrinsics& intr,
    const cv::Vec4d& floor_plane,
    bool has_floor,
    const cv::Rect& roi_hint) const
{
    std::vector<ObjectPose> seeds;
    if (rgb.empty() || depth_z16.empty() || _is_floor_standing || _mesh_pts.empty()) return seeds;

    const double fx = (intr.fx > 100.0) ? intr.fx : 608.215;
    const double fy = (intr.fy > 100.0) ? intr.fy : 608.128;
    const double cx = (intr.ppx > 10.0) ? intr.ppx : ((intr.cx > 10.0) ? intr.cx : 0.5 * rgb.cols);
    const double cy = (intr.ppy > 10.0) ? intr.ppy : ((intr.cy > 10.0) ? intr.cy : 0.5 * rgb.rows);
    const double max_ws_z = std::clamp(_real_bounding_diag_m * 4.2 + 0.35, 1.00, 2.50);

    const cv::Vec3d span = _cad_max - _cad_min;
    int long_ax = 2;
    if (span[0] >= span[1] && span[0] >= span[2]) long_ax = 0;
    else if (span[1] >= span[0] && span[1] >= span[2]) long_ax = 1;
    const int ax1 = (long_ax + 1) % 3;
    const int ax2 = (long_ax + 2) % 3;
    const double cad_long = std::max(0.02, span[long_ax]);
    const double cad_short = std::max(0.02, std::max(span[ax1], span[ax2]));
    const double stand_aspect = cad_long / cad_short;
    const double lie_aspect = cad_short / cad_long;
    const cv::Vec3d cad_mid = 0.5 * (_cad_min + _cad_max);

    // Luôn quét toàn khung nếu roi_hint đang bị kéo lệch sát mép trái (< 0.20 * W)
    cv::Rect search_rect(12, 12, std::max(1, rgb.cols - 24), std::max(1, rgb.rows - 24));
    if (roi_hint.width >= 32 && roi_hint.height >= 32 && roi_hint.x >= static_cast<int>(0.20 * rgb.cols)) {
        search_rect &= roi_hint;
    }
    if (search_rect.width < 32 || search_rect.height < 32) return seeds;

    // 1. Zero-HSV: Tạo cả mặt nạ hố khuyết Depth nguyên vẹn lẫn mặt nạ tách theo biên Canny
    // (để không bị gộp vào màn hình tối phía sau, và tự khôi phục chiều cao thật từ z_rim dưới đáy khi nhãn cắt đôi).
    cv::Mat gray, canny, edge_dil;
    if (rgb.channels() == 3) cv::cvtColor(rgb, gray, cv::COLOR_BGR2GRAY);
    else gray = rgb;
    cv::GaussianBlur(gray, gray, cv::Size(3, 3), 0.8);
    cv::Canny(gray, canny, 40, 120);
    cv::dilate(canny, edge_dil, cv::getStructuringElement(cv::MORPH_RECT, cv::Size(3, 3)));

    cv::Mat hole_raw = cv::Mat::zeros(depth_z16.size(), CV_8UC1);
    cv::Mat hole_split = cv::Mat::zeros(depth_z16.size(), CV_8UC1);
    for (int v = search_rect.y; v < search_rect.br().y; ++v) {
        const uint16_t* d_row = depth_z16.ptr<uint16_t>(v);
        const uint8_t* e_row = edge_dil.ptr<uint8_t>(v);
        uint8_t* r_row = hole_raw.ptr<uint8_t>(v);
        uint8_t* s_row = hole_split.ptr<uint8_t>(v);
        for (int u = search_rect.x; u < search_rect.br().x; ++u) {
            if (d_row[u] == 0) {
                r_row[u] = 255;
                if (e_row[u] == 0) s_row[u] = 255;
            }
        }
    }
    cv::morphologyEx(hole_raw, hole_raw, cv::MORPH_OPEN,
                     cv::getStructuringElement(cv::MORPH_RECT, cv::Size(5, 5)));
    cv::morphologyEx(hole_raw, hole_raw, cv::MORPH_CLOSE,
                     cv::getStructuringElement(cv::MORPH_RECT, cv::Size(9, 19)));
    cv::morphologyEx(hole_split, hole_split, cv::MORPH_OPEN,
                     cv::getStructuringElement(cv::MORPH_RECT, cv::Size(3, 3)));
    cv::morphologyEx(hole_split, hole_split, cv::MORPH_CLOSE,
                     cv::getStructuringElement(cv::MORPH_RECT, cv::Size(5, 11)));

    std::vector<std::vector<cv::Point>> contours, contours_split;
    cv::findContours(hole_raw, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
    cv::findContours(hole_split, contours_split, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
    contours.insert(contours.end(), contours_split.begin(), contours_split.end());

    struct ScoredSeed {
        double score{0.0};
        ObjectPose pose;
    };
    std::vector<ScoredSeed> cands;

    cv::Vec3d up_axis(0.0, -1.0, 0.0);
    if (has_floor && std::abs(floor_plane[1]) > 0.55) {
        up_axis = cv::Vec3d(floor_plane[0], floor_plane[1], floor_plane[2]);
        up_axis *= (1.0 / std::max(1e-9, cv::norm(up_axis)));
        if (up_axis[1] > 0.0) up_axis = -up_axis;
    }

    for (const auto& c : contours) {
        const cv::Rect box = cv::boundingRect(c);
        if (std::max(box.width, box.height) < 48 || std::min(box.width, box.height) < 18) continue;

        const double aspect = static_cast<double>(box.height) / std::max(1, box.width);
        const bool match_stand = (aspect >= 0.50 * stand_aspect && aspect <= 2.20 * stand_aspect);
        const bool match_lie = (aspect >= 0.45 * lie_aspect && aspect <= 2.00 * lie_aspect);
        if (!match_stand && !match_lie) continue;

        // Tỉ lệ depth == 0 bên trong hộp >= 0.30
        int zero_cnt = 0, tot_cnt = 0;
        const int v_in0 = box.y + box.height / 5;
        const int v_in1 = box.y + 4 * box.height / 5;
        const int u_in0 = box.x + box.width / 5;
        const int u_in1 = box.x + 4 * box.width / 5;
        for (int v = v_in0; v < v_in1; v += 2) {
            const uint16_t* d_row = depth_z16.ptr<uint16_t>(v);
            for (int u = u_in0; u < u_in1; u += 2) {
                ++tot_cnt;
                if (d_row[u] == 0) ++zero_cnt;
            }
        }
        const double zero_ratio = (tot_cnt > 0) ? (static_cast<double>(zero_cnt) / tot_cnt) : 0.0;
        if (zero_ratio < 0.30) continue;

        // Kiểm tra biên Canny bao quanh 2 phía đối xứng của hố
        int left_hits = 0, right_hits = 0, top_hits = 0, bot_hits = 0;
        for (int v = box.y; v < box.br().y; v += 3) {
            bool hl = false, hr = false;
            for (int du = -4; du <= 4; ++du) {
                const int ul = std::clamp(box.x + du, 0, canny.cols - 1);
                const int ur = std::clamp(box.br().x + du, 0, canny.cols - 1);
                if (canny.at<uint8_t>(v, ul) > 0) hl = true;
                if (canny.at<uint8_t>(v, ur) > 0) hr = true;
            }
            if (hl) ++left_hits;
            if (hr) ++right_hits;
        }
        for (int u = box.x; u < box.br().x; u += 3) {
            bool ht = false, hb = false;
            for (int dv = -4; dv <= 4; ++dv) {
                const int vt = std::clamp(box.y + dv, 0, canny.rows - 1);
                const int vb = std::clamp(box.br().y + dv, 0, canny.rows - 1);
                if (canny.at<uint8_t>(vt, u) > 0) ht = true;
                if (canny.at<uint8_t>(vb, u) > 0) hb = true;
            }
            if (ht) ++top_hits;
            if (hb) ++bot_hits;
        }
        const bool stand_edges = (left_hits >= 4 && right_hits >= 4);
        const bool lie_edges = (top_hits >= 4 && bot_hits >= 4);
        if (!stand_edges && !lie_edges) continue;

        const bool use_stand = match_stand && (stand_edges || !match_lie) && (box.height >= box.width);
        const double z_pinhole = use_stand
            ? (fy * cad_long) / static_cast<double>(box.height)
            : (fx * cad_long) / static_cast<double>(box.width);

        // Quét viền nắp/đế trong toàn dải tiền cảnh [0.15, max_ws_z] (không khóa theo z_pinhole bị cắt ngắn bởi nhãn)
        std::vector<double> rim_zs;
        const int band_u0 = std::max(0, box.x - 6);
        const int band_u1 = std::min(depth_z16.cols - 1, box.br().x + 6);
        const int bands[2][2] = {
            {std::max(0, box.y - 12), std::min(depth_z16.rows - 1, box.y + box.height / 4)},
            {std::max(0, box.y + 3 * box.height / 4), std::min(depth_z16.rows - 1, box.br().y + 18)}
        };
        for (int b = 0; b < 2; ++b) {
            for (int v = bands[b][0]; v <= bands[b][1]; v += 2) {
                const uint16_t* d_row = depth_z16.ptr<uint16_t>(v);
                for (int u = band_u0; u <= band_u1; u += 2) {
                    const double zm = static_cast<double>(d_row[u]) * 0.001;
                    if (zm >= 0.15 && zm <= max_ws_z) {
                        rim_zs.push_back(zm);
                    }
                }
            }
        }
        double z_seed = z_pinhole;
        double v_c = box.y + 0.5 * box.height;
        if (rim_zs.size() >= 6) {
            std::sort(rim_zs.begin(), rim_zs.end());
            const double z_rim = rim_zs[rim_zs.size() / 5];
            if (use_stand && z_rim < 0.72 * z_pinhole) {
                // Mảnh hố bị nhãn cắt ngang: lấy z_rim tại chân đế và dựng lại chiều cao Pinhole đầy đủ từ đáy hộp
                z_seed = z_rim;
                const double full_h = (fy * cad_long) / std::max(0.15, z_seed);
                v_c = static_cast<double>(box.br().y) - 0.5 * full_h;
            } else if (std::abs(z_rim - z_pinhole) <= 0.30 * z_pinhole) {
                z_seed = 0.50 * z_pinhole + 0.50 * z_rim;
            } else {
                z_seed = z_rim;
            }
        }
        if (z_seed < 0.15 || z_seed > max_ws_z) continue;

        cv::Vec3d axis_long = up_axis;
        if (!use_stand) {
            axis_long = cv::Vec3d(1.0, 0.0, 0.0);
        }
        const cv::Vec3d ref_x = (std::abs(axis_long[0]) < 0.85) ? cv::Vec3d(1.0, 0.0, 0.0) : cv::Vec3d(0.0, -1.0, 0.0);
        cv::Vec3d s1 = ref_x - axis_long * axis_long.dot(ref_x);
        s1 *= (1.0 / std::max(1e-9, cv::norm(s1)));
        cv::Vec3d s2 = axis_long.cross(s1);
        s2 *= (1.0 / std::max(1e-9, cv::norm(s2)));

        cv::Matx33d R_seed = cv::Matx33d::zeros();
        for (int r = 0; r < 3; ++r) {
            R_seed(r, long_ax) = -axis_long[r];
            R_seed(r, ax1) = s1[r];
            R_seed(r, ax2) = s2[r];
        }
        if (cv::determinant(R_seed) < 0.0) {
            for (int r = 0; r < 3; ++r) R_seed(r, ax2) = -R_seed(r, ax2);
        }

        const double u_c = box.x + 0.5 * box.width;
        const cv::Vec3d center_3d((u_c - cx) * z_seed / fx, (v_c - cy) * z_seed / fy, z_seed);
        const cv::Vec3d t_seed = center_3d - R_seed * cad_mid;
        if (!isInTargetWorkspace(t_seed)) continue;

        ObjectPose sp;
        sp.valid = true;
        sp.model_name = _model_name;
        sp.R = R_seed;
        sp.t = t_seed;
        sp.t_glass = t_seed;
        sp.method = "depth_hole_seed";
        const cv::Vec3d euler = rotationMatrixToEulerDeg(R_seed, false);
        sp.roll_deg = euler[0];
        sp.pitch_deg = euler[1];
        sp.yaw_deg = euler[2];
        sp.bbox_2d = projectCadBoundingBox(R_seed, t_seed, intr, rgb.cols, rgb.rows, &sp.corners_2d);

        const double target_asp = use_stand ? stand_aspect : lie_aspect;
        const double asp_sim = std::exp(-std::abs(aspect - target_asp) * 0.45);
        const double edge_score = use_stand ? std::min(left_hits, right_hits) : std::min(top_hits, bot_hits);
        const double sc = static_cast<double>(box.area()) * asp_sim * zero_ratio * std::min(12.0, edge_score);
        cands.push_back({sc, std::move(sp)});
    }

    std::sort(cands.begin(), cands.end(), [](const ScoredSeed& a, const ScoredSeed& b) {
        return a.score > b.score;
    });
    const size_t keep = std::min<size_t>(cands.size(), 3);
    seeds.reserve(keep);
    for (size_t i = 0; i < keep; ++i) {
        seeds.push_back(std::move(cands[i].pose));
    }
    return seeds;
}

void UniversalPoseEstimator::detectSo2RotationalSymmetry()
{
    _is_so2_rot_symmetric = false;
    _so2_sym_axis = 2;
    if (_is_floor_standing || _mesh_normals.size() < 32) return;

    const cv::Vec3d cad_span = _cad_max - _cad_min;
    int long_ax = 2;
    if (cad_span[0] >= cad_span[1] && cad_span[0] >= cad_span[2]) long_ax = 0;
    else if (cad_span[1] >= cad_span[0] && cad_span[1] >= cad_span[2]) long_ax = 1;

    // Ưu tiên kiểm tra trục dài nhất trước (trụ/cốc/chai), sau đó 2 trục còn lại (bát/nắp tròn thấp)
    // Duyệt toàn bộ _mesh_normals (chạy 1 lần duy nhất lúc load ONNX, ~0.1 ms) để tránh lệch aliasing theo bước stride.
    const int axis_order[3] = {long_ax, (long_ax + 1) % 3, (long_ax + 2) % 3};
    const size_t n_step = 1;

    for (int ax : axis_order) {
        const int s1 = (ax + 1) % 3;
        const int s2 = (ax + 2) % 3;
        const double sp1 = std::max(1e-6, cad_span[s1]);
        const double sp2 = std::max(1e-6, cad_span[s2]);
        const double cross_ratio = std::max(sp1, sp2) / std::min(sp1, sp2);
        if (cross_ratio > 1.12) continue;

        double c11 = 0.0, c12 = 0.0, c22 = 0.0;
        double sum_c3 = 0.0, sum_s3 = 0.0;
        double sum_c4 = 0.0, sum_s4 = 0.0;
        int cnt_lat = 0;
        for (size_t i = 0; i < _mesh_normals.size(); i += n_step) {
            const double n1 = static_cast<double>(_mesh_normals[i][s1]);
            const double n2 = static_cast<double>(_mesh_normals[i][s2]);
            c11 += n1 * n1;
            c12 += n1 * n2;
            c22 += n2 * n2;
            if (n1 * n1 + n2 * n2 > 0.09) {
                const double th = std::atan2(n2, n1);
                sum_c3 += std::cos(3.0 * th);
                sum_s3 += std::sin(3.0 * th);
                sum_c4 += std::cos(4.0 * th);
                sum_s4 += std::sin(4.0 * th);
                ++cnt_lat;
            }
        }
        if (cnt_lat < 24) continue;
        const double tr_n = c11 + c22;
        const double disc_n = std::sqrt(std::max(0.0, (c11 - c22) * (c11 - c22) + 4.0 * c12 * c12));
        const double lam1 = 0.5 * (tr_n + disc_n);
        const double lam2 = 0.5 * (tr_n - disc_n);
        const double aniso = (lam2 > 1e-6) ? (lam1 / lam2) : 10.0;
        const double h3_mag = std::hypot(sum_c3, sum_s3) / static_cast<double>(cnt_lat);
        const double h4_mag = std::hypot(sum_c4, sum_s4) / static_cast<double>(cnt_lat);

        // Vật tròn xoay trơn SO(2): thiết diện tròn (cross_ratio <= 1.12), bất đẳng hướng bậc 2 < 1.08,
        // và không có đỉnh đa giác bậc 3/4 (loại tuyệt đối khối vuông / engine_block có h4 >= 0.30).
        if (aniso < 1.08 && h3_mag < 0.12 && h4_mag < 0.12) {
            _is_so2_rot_symmetric = true;
            _so2_sym_axis = ax;
            return;
        }
    }
}

void UniversalPoseEstimator::applySo2SpinStabilization(cv::Matx33d& R, cv::Vec3d& t) const
{
    if (_is_floor_standing || !_is_so2_rot_symmetric || _has_surface_colors) return;
    // Preserve true physical spin angle when Point2Pose f2m Canonical Texture Anchor is locked onto label graphics!
    if (_tracker.hasTextureAnchorLock()) return;

    const int ax = _so2_sym_axis;
    const int s1 = (ax + 1) % 3;
    const int s2 = (ax + 2) % 3;

    cv::Vec3d axis_sym(R(0, ax), R(1, ax), R(2, ax));
    const double sym_n = cv::norm(axis_sym);
    if (sym_n < 1e-6) return;
    axis_sym *= (1.0 / sym_n);

    cv::Vec3d view_ref = (cv::norm(t) > 0.10) ? (-t * (1.0 / cv::norm(t))) : cv::Vec3d(0.0, 0.0, -1.0);
    if (std::abs(axis_sym.dot(view_ref)) > 0.92) view_ref = cv::Vec3d(1.0, 0.0, 0.0);

    cv::Vec3d axis_s1 = view_ref - axis_sym * axis_sym.dot(view_ref);
    const double s1_n = cv::norm(axis_s1);
    if (s1_n < 1e-6) return;
    axis_s1 *= (1.0 / s1_n);
    cv::Vec3d axis_s2 = axis_sym.cross(axis_s1);
    axis_s2 *= (1.0 / std::max(1e-9, cv::norm(axis_s2)));

    cv::Matx33d R_stab = cv::Matx33d::zeros();
    for (int r = 0; r < 3; ++r) {
        R_stab(r, ax) = axis_sym[r];
        R_stab(r, s1) = axis_s1[r];
        R_stab(r, s2) = axis_s2[r];
    }
    if (cv::determinant(R_stab) < 0.0) {
        for (int r = 0; r < 3; ++r) R_stab(r, s2) = -R_stab(r, s2);
    }

    const cv::Vec3d cad_mid = 0.5 * (_cad_min + _cad_max);
    const cv::Vec3d world_mid = R * cad_mid + t;
    R = R_stab;
    t = world_mid - R * cad_mid;
}

void UniversalPoseEstimator::resolveColorSymmetryOrientation(ObjectPose& pose,
                                                             const cv::Mat& rgb,
                                                             const cv::Mat& depth_z16,
                                                             const CameraIntrinsics& intr) const
{
    if (!pose.valid || !_has_surface_colors || rgb.empty() || rgb.type() != CV_8UC3 ||
        _mesh_colors_rgb.size() != _mesh_pts.size() || _mesh_normals.size() != _mesh_pts.size()) {
        return;
    }

    std::vector<cv::Matx33d> cand_syms;
    if (_is_so2_rot_symmetric && _so2_sym_axis >= 0 && _so2_sym_axis < 3) {
        cand_syms.reserve(36);
        cv::Vec3d sym_ax(0.0, 0.0, 0.0);
        sym_ax[_so2_sym_axis] = 1.0;
        for (int deg = 0; deg < 360; deg += 10) {
            cand_syms.push_back(axisAngleToMat33(sym_ax, static_cast<double>(deg) * kPi / 180.0));
        }
    } else if (_symmetry_matrices.size() > 1) {
        cand_syms = _symmetry_matrices;
    } else {
        return;
    }

    const int w = rgb.cols;
    const int h = rgb.rows;
    const double fx = (intr.fx > 100.0) ? intr.fx : 608.215;
    const double fy = (intr.fy > 100.0) ? intr.fy : 608.128;
    const double cx = (intr.ppx > 10.0) ? intr.ppx : ((intr.cx > 10.0) ? intr.cx : 0.5 * w);
    const double cy = (intr.ppy > 10.0) ? intr.ppy : ((intr.cy > 10.0) ? intr.cy : 0.5 * h);
    const bool has_depth = (!depth_z16.empty() && depth_z16.type() == CV_16UC1 &&
                            depth_z16.cols == w && depth_z16.rows == h);
    const double d_scale = (intr.depth_scale > 0.0) ? intr.depth_scale : 0.001;
    const double z_tol = std::max(0.014, 0.06 * std::max(0.05, _real_bounding_diag_m));

    const cv::Vec3d cad_mid = 0.5 * (_cad_min + _cad_max);
    const cv::Vec3d world_mid = pose.R * cad_mid + pose.t;
    const size_t step = std::max<size_t>(1, _mesh_pts.size() / 1200);

    auto evalSymColorErr = [&](const cv::Matx33d& R_c, const cv::Vec3d& t_c, int& out_cnt) -> double {
        double err_sum = 0.0;
        int cnt = 0;
        for (size_t i = 0; i < _mesh_pts.size(); i += step) {
            const auto& cad_col = _mesh_colors_rgb[i];
            if (cad_col[0] < 0.0f || cad_col[1] < 0.0f || cad_col[2] < 0.0f) continue;
            const cv::Vec3d p_cam = R_c * cv::Vec3d(_mesh_pts[i]) + t_c;
            const double p_norm = cv::norm(p_cam);
            if (p_cam[2] <= 0.10 || p_norm <= 1e-6) continue;
            const cv::Vec3d n_cam = R_c * cv::Vec3d(_mesh_normals[i]);
            if (n_cam.dot(p_cam) >= -0.15 * p_norm) continue;

            const int u = static_cast<int>(std::round(fx * p_cam[0] / p_cam[2] + cx));
            const int v = static_cast<int>(std::round(fy * p_cam[1] / p_cam[2] + cy));
            if (u < 0 || u >= w || v < 0 || v >= h) continue;
            if (has_depth) {
                const uint16_t raw_d = depth_z16.at<uint16_t>(v, u);
                if (raw_d > 0) {
                    const double z_obs = static_cast<double>(raw_d) * d_scale;
                    if (std::abs(z_obs - p_cam[2]) > z_tol) continue;
                }
            }

            const cv::Vec3b bgr = rgb.at<cv::Vec3b>(v, u);
            const float r_o = static_cast<float>(bgr[2]) * (1.0f / 255.0f);
            const float g_o = static_cast<float>(bgr[1]) * (1.0f / 255.0f);
            const float b_o = static_cast<float>(bgr[0]) * (1.0f / 255.0f);
            const float min_c = std::min({r_o, g_o, b_o});
            if (min_c > 0.98f) continue;

            const float s_obs = std::max(r_o + g_o + b_o, 0.12f);
            const float s_cad = std::max(cad_col[0] + cad_col[1] + cad_col[2], 0.12f);
            const double chrom_l1 =
                std::abs(r_o / s_obs - cad_col[0] / s_cad) +
                std::abs(g_o / s_obs - cad_col[1] / s_cad) +
                std::abs(b_o / s_obs - cad_col[2] / s_cad);
            const double rgb_l1 =
                std::abs(r_o - cad_col[0]) +
                std::abs(g_o - cad_col[1]) +
                std::abs(b_o - cad_col[2]);
            err_sum += 0.70 * chrom_l1 + 0.30 * rgb_l1;
            ++cnt;
        }
        out_cnt = cnt;
        return (cnt > 0) ? (err_sum / static_cast<double>(cnt)) : 1e9;
    };

    int base_cnt = 0;
    const double base_err = evalSymColorErr(pose.R, pose.t, base_cnt);
    double best_err = 1e9;
    int best_cnt = 0;
    cv::Matx33d best_R = pose.R;
    cv::Vec3d best_t = pose.t;

    for (const auto& S_k : cand_syms) {
        const cv::Matx33d R_c = pose.R * S_k;
        const cv::Vec3d t_c = world_mid - R_c * cad_mid;
        int cnt = 0;
        const double err = evalSymColorErr(R_c, t_c, cnt);
        if (cnt >= 12 && err < best_err) {
            best_err = err;
            best_cnt = cnt;
            best_R = R_c;
            best_t = t_c;
        }
    }

    if (best_cnt >= 12 && (base_cnt < 12 || best_err + 0.012 < base_err)) {
        pose.R = best_R;
        pose.t = best_t;
        pose.t_glass = best_t;
        const cv::Vec3d euler = rotationMatrixToEulerDeg(pose.R, false);
        pose.roll_deg = euler[0];
        pose.pitch_deg = euler[1];
        pose.yaw_deg = euler[2];
        pose.bbox_2d = projectCadBoundingBox(pose.R, pose.t, intr, w, h, &pose.corners_2d);
    }
}

PoseRefinerCallbacks UniversalPoseEstimator::makeTrackerCallbacks() const
{
    PoseRefinerCallbacks cb;
    cb.runLocalIcp = [this](const cv::Mat& rgb, const cv::Mat& depth_z16,
                            const std::vector<cv::Vec3f>& local_fg, ObjectPose& cand,
                            const CameraIntrinsics& intr, IcpObservability6DoF* out_obs) {
        if (out_obs) *out_obs = IcpObservability6DoF{};
        const size_t icp_step = std::max<size_t>(1, local_fg.size() / 600);
        std::vector<cv::Vec3d> fg_icp;
        fg_icp.reserve(local_fg.size() / icp_step + 1);
        for (size_t i = 0; i < local_fg.size(); i += icp_step) {
            fg_icp.emplace_back(local_fg[i][0], local_fg[i][1], local_fg[i][2]);
        }
        if (fg_icp.size() < 20) return;
        const double diag = std::max(0.05, _real_bounding_diag_m);
        const double fx = (intr.fx > 100.0) ? intr.fx : 608.215;
        const double fy = (intr.fy > 100.0) ? intr.fy : 608.128;
        const double cx = (intr.ppx > 10.0) ? intr.ppx : ((intr.cx > 10.0) ? intr.cx : 320.0);
        const double cy = (intr.ppy > 10.0) ? intr.ppy : ((intr.cy > 10.0) ? intr.cy : 240.0);
        const int w = (intr.width > 0) ? intr.width : 640;
        const int h = (intr.height > 0) ? intr.height : 480;

        // Pháp tuyến bề mặt thực + cờ vùng lõi (bỏ gờ sắc 90°) từ depth_z16
        std::vector<uint8_t> obs_is_core;
        const std::vector<cv::Vec3f> obs_normals =
            computeObsNormalsFromDepth(fg_icp, depth_z16, intr, 2, &obs_is_core);

        cv::Matx33d R_icp = cand.R;
        cv::Vec3d t_icp = cand.t;
        const std::vector<double> tr_scales = _is_floor_standing
            ? std::vector<double>{
                std::clamp(0.100 * diag, 0.030, 0.100),
                std::clamp(0.045 * diag, 0.015, 0.040),
                std::clamp(0.020 * diag, 0.008, 0.018)
              }
            : std::vector<double>{
                std::clamp(0.045 * diag, 0.007, 0.018),
                std::clamp(0.020 * diag, 0.004, 0.009)
              };
        // Neo Temporal Prior vào cand.R / cand.t (đã cập nhật bởi PyrLK+PnP hoặc dự đoán vận tốc có cổng quan sát),
        // chỉ ghì đúng các trục suy biến (mu_k < tau_obs), không làm trễ trục 3D mạnh.
        const cv::Matx33d R_prior = cand.R;
        const cv::Vec3d t_prior = cand.t;
        const double prior_rot_w = 0.015 * diag * diag;
        const double prior_trans_w = 0.008;
        IcpObservability6DoF obs_info;
        runPointToPlaneIcpGeneric(cand.R, cand.t, _mesh_pts, _mesh_normals, fg_icp,
                                  1, std::max<size_t>(1, _mesh_pts.size() / 1600),
                                  tr_scales, 10, fx, fy, cx, cy, w, h, R_icp, t_icp,
                                  &R_prior, prior_rot_w, &obs_info,
                                  &obs_normals, &obs_is_core, &t_prior, prior_trans_w, diag);
        if (_is_floor_standing && cand.floor_locked) {
            cv::Vec3d n_fl(cand.R(0, 2), cand.R(1, 2), cand.R(2, 2));
            const double n_norm = cv::norm(n_fl);
            if (n_norm > 1e-6) {
                n_fl *= (1.0 / n_norm);
                cv::Vec3d y_ax(R_icp(0, 1), R_icp(1, 1), R_icp(2, 1));
                y_ax -= n_fl * n_fl.dot(y_ax);
                if (cv::norm(y_ax) > 1e-6) {
                    y_ax *= (1.0 / cv::norm(y_ax));
                    cv::Vec3d x_ax = y_ax.cross(n_fl);
                    x_ax *= (1.0 / std::max(1e-6, cv::norm(x_ax)));
                    const cv::Vec3d cad_center(
                        0.5 * (_cad_min[0] + _cad_max[0]),
                        0.5 * (_cad_min[1] + _cad_max[1]),
                        0.5 * (_cad_min[2] + _cad_max[2]));
                    const cv::Vec3d world_center = R_icp * cad_center + t_icp;
                    R_icp = cv::Matx33d(
                        x_ax[0], y_ax[0], n_fl[0],
                        x_ax[1], y_ax[1], n_fl[1],
                        x_ax[2], y_ax[2], n_fl[2]);
                    t_icp = world_center - R_icp * cad_center;
                }
            }
        }
        if (isInTargetWorkspace(t_icp) && cv::norm(t_icp - cand.t) <= std::clamp(0.22 * diag, 0.045, 0.160)) {
            cand.R = R_icp;
            cand.t = t_icp;
        }

        // PHƯƠNG ÁN 3: Khi Hessian 3D tự phát hiện trục xoay yếu (has_weak_rot_axis / cond_ratio > 8),
        // quét toàn vòng 360° quanh _cad_body_pivot bằng Free-Space 12 quạt góc + 3D Forward Fit + Mask,
        // sau đó tinh chỉnh mịn viền RGB 2D (bỏ qua với vật tròn xoay SO(2) thuần).
        obs_info.weak_axis_snapped = false;
        if (!_is_floor_standing && !_is_so2_rot_symmetric && !_protrusion_indices.empty() && obs_info.valid &&
            (obs_info.has_weak_rot_axis || obs_info.rot_cond_ratio > 8.0) && !_mesh_pts.empty()) {
            // (3a) Full 360° Protrusion Free-Space + Mask + Unexplained Obs quanh _cad_body_pivot (< 0.8 ms)
            if (!depth_z16.empty() && depth_z16.type() == CV_16UC1) {
                double lobe_after = 0.0;
                const bool snapped = this->refineWeakAxisFull360(
                    cand, obs_info.weak_axis_cam, local_fg, depth_z16, _last_fg_mask_2d, intr, /*is_tracking=*/true, &lobe_after);
                obs_info.fs_lobe_violation = lobe_after;
                if (snapped) {
                    obs_info.weak_axis_snapped = true;
                    const cv::Matx33d R_snapped = cand.R;
                    const cv::Vec3d   t_snapped = cand.t;
                    cv::Matx33d R_stab = cand.R;
                    cv::Vec3d   t_stab = cand.t;
                    runPointToPlaneIcpGeneric(cand.R, cand.t, _mesh_pts, _mesh_normals, fg_icp,
                                              1, std::max<size_t>(1, _mesh_pts.size() / 1600),
                                              {tr_scales.back()}, 2, fx, fy, cx, cy, w, h, R_stab, t_stab,
                                              &R_snapped, prior_rot_w, nullptr,
                                              &obs_normals, &obs_is_core, &t_snapped, prior_trans_w, diag);
                    if (isInTargetWorkspace(t_stab)) {
                        cand.R = R_stab;
                        cand.t = t_stab;
                    }
                }
            }
        }
        if (out_obs) *out_obs = obs_info;
        if (obs_info.valid) {
            cand.observability_valid = true;
            cand.weak_rot_axis_count = obs_info.weak_rot_count;
            cand.weak_trans_axis_count = obs_info.weak_trans_count;
            cand.rot_cond_ratio = obs_info.rot_cond_ratio;
            cand.trans_cond_ratio = obs_info.trans_cond_ratio;
        }

        if (!_is_floor_standing && !_is_so2_rot_symmetric && obs_info.has_weak_rot_axis && !rgb.empty() && !_mesh_pts.empty()) {
            const int rw = rgb.cols;
            const int rh = rgb.rows;
            const double scale = (intr.depth_scale > 0.0) ? intr.depth_scale : 0.001;
            cv::Mat proj_mask = cv::Mat::zeros(rh, rw, CV_8UC1);
            const size_t p_step = std::max<size_t>(1, _mesh_pts.size() / 900);
            int min_pu = rw, max_pu = 0, min_pv = rh, max_pv = 0;
            for (size_t i = 0; i < _mesh_pts.size(); i += p_step) {
                const cv::Vec3d pc = cand.R * cv::Vec3d(_mesh_pts[i]) + cand.t;
                if (pc[2] < 0.08) continue;
                const int pu = static_cast<int>(std::round(fx * pc[0] / pc[2] + cx));
                const int pv = static_cast<int>(std::round(fy * pc[1] / pc[2] + cy));
                if (pu >= 0 && pu < rw && pv >= 0 && pv < rh) {
                    proj_mask.at<uint8_t>(pv, pu) = 255;
                    if (pu < min_pu) min_pu = pu;
                    if (pu > max_pu) max_pu = pu;
                    if (pv < min_pv) min_pv = pv;
                    if (pv > max_pv) max_pv = pv;
                }
            }
            const float bbox_diag_px = (max_pu > min_pu && max_pv > min_pv)
                ? std::hypot(static_cast<float>(max_pu - min_pu), static_cast<float>(max_pv - min_pv))
                : std::hypot(cand.bbox_2d.width, cand.bbox_2d.height);
            const int ksize = std::clamp(static_cast<int>(std::round(bbox_diag_px * 0.14f)) | 1, 11, 35);
            cv::dilate(proj_mask, proj_mask, cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(ksize, ksize)));

            // Xóa sạch nền sâu phía sau (depth > t[2] + 0.5 * diag, vd chữ trắng trên màn hình) khỏi ảnh RGB trước Canny
            cv::Mat rgb_gated = rgb;
            if (!depth_z16.empty() && depth_z16.size() == rgb.size() && depth_z16.type() == CV_16UC1) {
                const double z_bg_m = cand.t[2] + 0.50 * diag;
                const uint16_t z_bg_raw = static_cast<uint16_t>(std::min(65534.0, std::round(z_bg_m / std::max(1e-6, scale))));
                cv::Mat bg_mask = (depth_z16 > z_bg_raw);
                if (cv::countNonZero(bg_mask) > 0) {
                    rgb_gated = rgb.clone();
                    rgb_gated.setTo(cv::Scalar(0, 0, 0), bg_mask);
                }
            }
            const RgbEdgeMaps edge_maps = buildRgbCannyDistanceTransform(
                rgb_gated, proj_mask, false, depth_z16, scale, cand.t[2], diag);
            if (!edge_maps.empty()) {
                refineWeakAxisWithRgbContour(
                    cand.R, cand.t, obs_info.weak_axis_cam, _cad_min, _cad_max,
                    _mesh_pts, _mesh_normals, edge_maps, fx, fy, cx, cy);
            }
        }

        // 12-GÓC WEAK-AXIS 360° RE-CHECK (~10 ms, thay cho 1000 ms Full Global Detection):
        // Chỉ kích hoạt khi có trục xoay yếu + RMSE trôi tương đối > 1.35 * baseline_rmse (và > 0.045 * diag)
        // trong 3 frame liên tiếp, kèm cooldown 15 frame chống thrashing.
        if (!_is_floor_standing && !_is_so2_rot_symmetric) {
            if (_weak_recheck_cooldown > 0) --_weak_recheck_cooldown;
            const double prev_rmse = _tracker.isTrackingActive() ? _tracker.currentPose().rmse_m : cand.rmse_m;
            if (prev_rmse > 1e-5) {
                if (_baseline_rmse_m <= 1e-5) {
                    _baseline_rmse_m = std::clamp(prev_rmse, 0.0025, 0.020);
                } else if (prev_rmse < _baseline_rmse_m) {
                    _baseline_rmse_m = 0.85 * _baseline_rmse_m + 0.15 * prev_rmse;
                }
            }
            const bool drifted = obs_info.has_weak_rot_axis &&
                                 (_baseline_rmse_m > 1e-5) &&
                                 (prev_rmse > 0.045 * diag) &&
                                 (prev_rmse > 1.35 * _baseline_rmse_m);
            _rmse_drift_streak = drifted ? (_rmse_drift_streak + 1) : 0;

            if (_rmse_drift_streak >= 3 && _weak_recheck_cooldown == 0) {
                _rmse_drift_streak = 0;
                _weak_recheck_cooldown = 15;
                const BidirectionalConsensus cur_cons = evaluateBidirectionalConsensus(
                    cand.R, cand.t, diag, _mesh_pts, _mesh_normals, fg_icp, fx, fy, cx, cy, w, h, false);
                cv::Vec3d mesh_center(0.0, 0.0, 0.0);
                const size_t mc_step = std::max<size_t>(1, _mesh_pts.size() / 500);
                int mc_cnt = 0;
                for (size_t i = 0; i < _mesh_pts.size(); i += mc_step) {
                    mesh_center += cv::Vec3d(_mesh_pts[i]);
                    ++mc_cnt;
                }
                if (mc_cnt > 0) mesh_center *= (1.0 / static_cast<double>(mc_cnt));
                else mesh_center = 0.5 * (_cad_min + _cad_max);
                const cv::Vec3d world_center = cand.R * mesh_center + cand.t;

                cv::Matx33d best_R = cand.R;
                cv::Vec3d best_t = cand.t;
                BidirectionalConsensus best_cons = cur_cons;
                bool improved = false;

                for (int k = 1; k < 12; ++k) {
                    const double rad = (30.0 * k) * kPi / 180.0;
                    const cv::Matx33d R_try = axisAngleToMat33(obs_info.weak_axis_cam, rad) * cand.R;
                    const cv::Vec3d t_try = world_center - R_try * mesh_center;
                    if (!isInTargetWorkspace(t_try)) continue;
                    const BidirectionalConsensus c_try = evaluateBidirectionalConsensus(
                        R_try, t_try, diag, _mesh_pts, _mesh_normals, fg_icp, fx, fy, cx, cy, w, h, false);
                    if (c_try.score > best_cons.score) {
                        best_cons = c_try;
                        best_R = R_try;
                        best_t = t_try;
                        improved = true;
                    }
                }

                if (improved) {
                    cv::Matx33d R_ref = best_R;
                    cv::Vec3d t_ref = best_t;
                    runPointToPlaneIcpGeneric(best_R, best_t, _mesh_pts, _mesh_normals, fg_icp,
                                              1, std::max<size_t>(1, _mesh_pts.size() / 1600),
                                              tr_scales, 6, fx, fy, cx, cy, w, h, R_ref, t_ref);
                    const BidirectionalConsensus ref_cons = evaluateBidirectionalConsensus(
                        R_ref, t_ref, diag, _mesh_pts, _mesh_normals, fg_icp, fx, fy, cx, cy, w, h, false);
                    if (isInTargetWorkspace(t_ref) &&
                        (ref_cons.rmse_m < 0.85 * cur_cons.rmse_m || ref_cons.score > cur_cons.score + 0.03)) {
                        cand.R = R_ref;
                        cand.t = t_ref;
                        cand.method = "weak_axis_recheck";
                        _baseline_rmse_m = std::clamp(ref_cons.rmse_m, 0.0025, 0.020);
                    }
                }
            }
        }
    };

    cb.runLocalSilhouette = [this](const cv::Mat& rgb, const cv::Mat& depth_z16,
                                   const cv::Vec4d& floor_plane, bool has_floor,
                                   ObjectPose& cand, const CameraIntrinsics& intr) -> double {
        const double diag = std::max(0.05, _real_bounding_diag_m);
        const double fx = (intr.fx > 100.0) ? intr.fx : 608.215;
        const double fy = (intr.fy > 100.0) ? intr.fy : 608.128;
        const double cx = (intr.ppx > 10.0) ? intr.ppx : ((intr.cx > 10.0) ? intr.cx : 0.5 * rgb.cols);
        const double cy = (intr.ppy > 10.0) ? intr.ppy : ((intr.cy > 10.0) ? intr.cy : 0.5 * rgb.rows);
        const double scale = (intr.depth_scale > 0.0) ? intr.depth_scale : 0.001;
        const double max_ws_z = _is_floor_standing ? 2.95 : std::clamp(diag * 4.2 + 0.35, 1.00, 2.50);
        const cv::Vec3d cad_mid = 0.5 * (_cad_min + _cad_max);

        cv::Mat proj_mask = cv::Mat::zeros(rgb.rows, rgb.cols, CV_8UC1);
        const size_t m_step = std::max<size_t>(1, _mesh_pts.size() / 1200);
        int min_pu = rgb.cols, max_pu = -1, min_pv = rgb.rows, max_pv = -1;
        for (size_t i = 0; i < _mesh_pts.size(); i += m_step) {
            const cv::Vec3d pc = cand.R * cv::Vec3d(_mesh_pts[i]) + cand.t;
            if (pc[2] <= 0.10) continue;
            const int u = static_cast<int>(std::round(fx * pc[0] / pc[2] + cx));
            const int v = static_cast<int>(std::round(fy * pc[1] / pc[2] + cy));
            if (u >= 0 && u < rgb.cols && v >= 0 && v < rgb.rows) {
                proj_mask.at<uint8_t>(v, u) = 255;
                min_pu = std::min(min_pu, u);
                max_pu = std::max(max_pu, u);
                min_pv = std::min(min_pv, v);
                max_pv = std::max(max_pv, v);
            }
        }
        const float bbox_diag_px = (max_pu > min_pu && max_pv > min_pv)
            ? std::hypot(static_cast<float>(max_pu - min_pu), static_cast<float>(max_pv - min_pv))
            : std::hypot(cand.bbox_2d.width, cand.bbox_2d.height);
        const int ksize = std::clamp(static_cast<int>(std::round(bbox_diag_px * 0.10f)) | 1, 9, 35);
        cv::dilate(proj_mask, proj_mask, cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(ksize, ksize)));
        const RgbEdgeMaps dt_canny = buildRgbCannyDistanceTransform(
            rgb, proj_mask, false, depth_z16, scale, cand.t[2], diag);
        if (dt_canny.empty()) return 0.0;
        return refineTranslationOnRgbSilhouette(
            cand.R, cand.t, cand.R * cad_mid + cand.t, _cad_min, _cad_max,
            floor_plane, has_floor,
            _mesh_pts, _mesh_normals, dt_canny, depth_z16, fx, fy, cx, cy, max_ws_z, true);
    };

    cb.computeDepthCoverage = [this](const cv::Mat& depth_z16, const ObjectPose& cand, const CameraIntrinsics& intr) -> double {
        if (_is_floor_standing) return 1.0;
        const double fx = (intr.fx > 100.0) ? intr.fx : 608.215;
        const double fy = (intr.fy > 100.0) ? intr.fy : 608.128;
        const double cx = (intr.ppx > 10.0) ? intr.ppx : ((intr.cx > 10.0) ? intr.cx : 0.5 * depth_z16.cols);
        const double cy = (intr.ppy > 10.0) ? intr.ppy : ((intr.cy > 10.0) ? intr.cy : 0.5 * depth_z16.rows);
        const double scale = (intr.depth_scale > 0.0) ? intr.depth_scale : 0.001;
        return computeProjectedDepthCoverage(cand.R, cand.t, _mesh_pts, _mesh_normals, depth_z16,
                                             fx, fy, cx, cy, scale, _real_bounding_diag_m);
    };

    cb.getVisibleCadPoints = [this](const ObjectPose& pose, const CameraIntrinsics& intr,
                                    int w, int h, std::vector<cv::Vec3d>& out_pts) {
        const double fx = (intr.fx > 100.0) ? intr.fx : 608.215;
        const double fy = (intr.fy > 100.0) ? intr.fy : 608.128;
        const double cx = (intr.ppx > 10.0) ? intr.ppx : ((intr.cx > 10.0) ? intr.cx : 0.5 * w);
        const double cy = (intr.ppy > 10.0) ? intr.ppy : ((intr.cy > 10.0) ? intr.cy : 0.5 * h);
        std::vector<cv::Vec3d> dummy_norms;
        const size_t stride = std::max<size_t>(1, _mesh_pts.size() / 2400);
        computeVisibleCadSubset(pose.R, pose.t, _mesh_pts, _mesh_normals,
                                fx, fy, cx, cy, w, h, stride, out_pts, dummy_norms, _real_bounding_diag_m);
    };

    cb.finalizeGeometry = [this](ObjectPose& cand, const CameraIntrinsics& intr, int w, int h) {
        applySo2SpinStabilization(cand.R, cand.t);
        cand.t_glass = cand.t;
        const cv::Vec3d euler = rotationMatrixToEulerDeg(cand.R, _is_floor_standing && _symmetry_code >= 1);
        cand.roll_deg = euler[0];
        cand.pitch_deg = euler[1];
        cand.yaw_deg = euler[2];
        cand.bbox_2d = projectCadBoundingBox(cand.R, cand.t, intr, w, h, &cand.corners_2d);
    };
    cb.cad_surface_pts = &_mesh_pts;

    cb.evaluatePose = [this](const std::vector<cv::Vec3f>& local_fg, const cv::Mat& depth_z16,
                             double sil_cost, ObjectPose& cand, const CameraIntrinsics& intr) -> bool {
        if (!isInTargetWorkspace(cand.t)) return false;
        const int w = depth_z16.cols;
        const int h = depth_z16.rows;
        const double fx = (intr.fx > 100.0) ? intr.fx : 608.215;
        const double fy = (intr.fy > 100.0) ? intr.fy : 608.128;
        const double cx = (intr.ppx > 10.0) ? intr.ppx : ((intr.cx > 10.0) ? intr.cx : 0.5 * w);
        const double cy = (intr.ppy > 10.0) ? intr.ppy : ((intr.cy > 10.0) ? intr.cy : 0.5 * h);

        if (_is_floor_standing && !local_fg.empty() && !_mesh_pts.empty()) {
            std::vector<cv::Vec3d> vis_pts, vis_norms;
            const size_t m_stride = std::max<size_t>(1, _mesh_pts.size() / 1600);
            computeVisibleCadSubset(cand.R, cand.t, _mesh_pts, _mesh_normals,
                                    fx, fy, cx, cy, w, h, m_stride, vis_pts, vis_norms, _real_bounding_diag_m);
            if (vis_pts.size() >= 20) {
                const cv::Matx33d R_inv = cand.R.t();
                const double fit_thresh = std::clamp(_real_bounding_diag_m * 0.025, 0.006, 0.025);
                const double fit_thresh_sq = fit_thresh * fit_thresh;
                const size_t fg_step = std::max<size_t>(1, local_fg.size() / 300);
                int inl = 0, tot = 0;
                double dsq_sum = 0.0;
                SpatialVoxelGrid3D eval_grid;
                eval_grid.build(vis_pts, fit_thresh, 2, 24);
                for (size_t i = 0; i < local_fg.size(); i += fg_step) {
                    const cv::Vec3d p_cad = R_inv * (cv::Vec3d(local_fg[i]) - cand.t);
                    double min_dsq = fit_thresh_sq + 1e-12;
                    eval_grid.forEachNeighbor(p_cad, [&](int ji) {
                        const cv::Vec3d d = p_cad - vis_pts[ji];
                        const double dsq = d.dot(d);
                        if (dsq < min_dsq) min_dsq = dsq;
                    });
                    ++tot;
                    if (min_dsq <= fit_thresh_sq) {
                        ++inl;
                        dsq_sum += min_dsq;
                    }
                }
                if (tot >= 16 && inl >= 8) {
                    const double rmse = std::sqrt(dsq_sum / static_cast<double>(inl));
                    const double fit = static_cast<double>(inl) / static_cast<double>(tot);
                    const double sigma = std::clamp(_real_bounding_diag_m * 0.022, 0.008, 0.028);
                    const double qual = std::exp(-(rmse * rmse) / (2.0 * sigma * sigma));
                    cand.rmse_m = rmse;
                    cand.inlier_ratio = fit;
                    cand.inliers_count = inl;
                    cand.confidence = std::clamp(static_cast<float>(0.65 * fit + 0.35 * (fit * qual)), 0.05f, 0.99f);
                } else {
                    cand.confidence = 0.15f;
                }
            }
        }
        const bool strict_ok = rescorePoseUnclipped(cand, local_fg, depth_z16, intr, w, h, true);
        if (!strict_ok && !_is_floor_standing && sil_cost <= 8.0) {
            const double z_hole = computeProjectedZeroDepthFraction(
                cand.R, cand.t, _cad_min, _cad_max, depth_z16, fx, fy, cx, cy);
            if (z_hole >= 0.25 || cand.inliers_count >= 25) {
                rescorePoseUnclipped(cand, local_fg, depth_z16, intr, w, h, false);
                if (sil_cost <= 6.2 && z_hole >= 0.25) {
                    cand.rgb_sil_strong = true;
                    cand.confidence = std::clamp(cand.confidence + 0.18f, 0.05f, 0.99f);
                }
            }
        }
        return DetectionAcceptancePolicy::isAccepted(cand, _real_bounding_diag_m, _is_floor_standing, _tracker.isTrackingActive());
    };
    cb.computeFreeSpaceViolation = [this](const cv::Mat& depth_z16,
                                          const ObjectPose& pose,
                                          const CameraIntrinsics& intr) -> double {
        return this->computePoseFreeSpaceViolation(depth_z16, pose, intr);
    };
    return cb;
}

double UniversalPoseEstimator::computePoseFreeSpaceViolation(const cv::Mat& depth_z16,
                                                             const ObjectPose& pose,
                                                             const CameraIntrinsics& intr) const
{
    if (!pose.valid || _mesh_pts.empty() || depth_z16.empty() || depth_z16.type() != CV_16UC1) {
        return 0.0;
    }
    const int w = depth_z16.cols;
    const int h = depth_z16.rows;
    const double fx = (intr.fx > 100.0) ? intr.fx : 608.215;
    const double fy = (intr.fy > 100.0) ? intr.fy : 608.128;
    const double cx = (intr.ppx > 10.0) ? intr.ppx : ((intr.cx > 10.0) ? intr.cx : 0.5 * w);
    const double cy = (intr.ppy > 10.0) ? intr.ppy : ((intr.cy > 10.0) ? intr.cy : 0.5 * h);
    const double scale = (intr.depth_scale > 0.0) ? intr.depth_scale : 0.001;
    const size_t vis_stride = std::max<size_t>(1, _mesh_pts.size() / 1600);

    std::vector<cv::Vec3d> vis_pts_cad;
    std::vector<cv::Vec3d> vis_norms_cad;
    computeVisibleCadSubset(pose.R, pose.t, _mesh_pts, _mesh_normals,
                            fx, fy, cx, cy, w, h, vis_stride,
                            vis_pts_cad, vis_norms_cad, _real_bounding_diag_m);
    if (vis_pts_cad.empty()) return 0.0;

    return computeFreeSpaceViolationFromCadPts(
        vis_pts_cad, pose.R, pose.t, depth_z16, fx, fy, cx, cy, scale, _real_bounding_diag_m, 180);
}

bool UniversalPoseEstimator::refineWeakAxisFull360(
    ObjectPose& pose,
    const cv::Vec3d& weak_axis_cam,
    const std::vector<cv::Vec3f>& scene_pts,
    const cv::Mat& depth_z16,
    const cv::Mat& fg_mask_2d,
    const CameraIntrinsics& intr,
    bool is_tracking,
    double* out_lobe_after) const
{
    // Tự động tắt hoàn toàn với vật đối xứng trục (paper_cup_9oz, CHINSU có _protrusion_indices rỗng)
    if (!pose.valid || _is_so2_rot_symmetric || _is_floor_standing ||
        _protrusion_indices.empty() || _mesh_pts.empty() ||
        depth_z16.empty() || depth_z16.type() != CV_16UC1) {
        return false;
    }

    const double axis_len = cv::norm(weak_axis_cam);
    if (axis_len < 1e-6) return false;
    const cv::Vec3d u_axis = weak_axis_cam * (1.0 / axis_len);

    const int img_w = depth_z16.cols;
    const int img_h = depth_z16.rows;
    const double fx = (intr.fx > 100.0) ? intr.fx : 608.215;
    const double fy = (intr.fy > 100.0) ? intr.fy : 608.128;
    const double cx = (intr.ppx > 10.0) ? intr.ppx : ((intr.cx > 10.0) ? intr.cx : 0.5 * img_w);
    const double cy = (intr.ppy > 10.0) ? intr.ppy : ((intr.cy > 10.0) ? intr.cy : 0.5 * img_h);
    const double scale = (intr.depth_scale > 0.0) ? intr.depth_scale : 0.001;

    const bool has_mask = (!fg_mask_2d.empty() &&
                           fg_mask_2d.cols == img_w &&
                           fg_mask_2d.rows == img_h);

    const double diag = std::max(0.05, _real_bounding_diag_m);
    const double tol_3d = std::clamp(0.08 * diag, 0.010, 0.025);
    const double unexp_thr_sq = std::pow(std::clamp(0.08 * diag, 0.012, 0.020), 2);
    // Biên riêng cho tập đỉnh nhô (10-16 mm) để bắt ngay cả quai giả chĩa thẳng về phía camera
    const double margin_protrusion = std::clamp(0.08 * diag, 0.010, 0.016);

    // Xoay quanh tâm thân khối (_cad_body_pivot) để thân trụ đứng im tuyệt đối, chỉ phần nhô (quai) xoay quanh trục
    const cv::Vec3d world_pivot = pose.R * _cad_body_pivot + pose.t;
    const cv::Vec3d prot_rel_cad = _cad_protrusion_center - _cad_body_pivot;
    const double body_r_px = fx * _cad_body_radius_m / std::max(0.12, world_pivot[2]);
    const double u_piv = fx * world_pivot[0] / std::max(0.12, world_pivot[2]) + cx;
    const double v_piv = fy * world_pivot[1] / std::max(0.12, world_pivot[2]) + cy;

    // Tập con đỉnh phần nhô (100% quai, 0% thân trụ -> không bị pha loãng!)
    const size_t prot_step = std::max<size_t>(1, _protrusion_indices.size() / 96);
    std::vector<cv::Vec3d> prot_sub;
    prot_sub.reserve(_protrusion_indices.size() / prot_step + 1);
    for (size_t i = 0; i < _protrusion_indices.size(); i += prot_step) {
        const auto& mp = _mesh_pts[_protrusion_indices[i]];
        prot_sub.emplace_back(mp[0], mp[1], mp[2]);
    }

    const size_t mesh_step = std::max<size_t>(1, _mesh_pts.size() / 320);
    const size_t obs_step  = std::max<size_t>(1, scene_pts.size() / 100);
    std::vector<cv::Vec3d> mesh_sub;
    mesh_sub.reserve(_mesh_pts.size() / mesh_step + 1);
    for (size_t i = 0; i < _mesh_pts.size(); i += mesh_step) {
        mesh_sub.emplace_back(_mesh_pts[i][0], _mesh_pts[i][1], _mesh_pts[i][2]);
    }
    std::vector<cv::Vec3d> obs_sub;
    obs_sub.reserve(scene_pts.size() / obs_step + 1);
    for (size_t i = 0; i < scene_pts.size(); i += obs_step) {
        obs_sub.emplace_back(scene_pts[i][0], scene_pts[i][1], scene_pts[i][2]);
    }

    struct ProtrusionEval {
        double mask_spill{0.0};
        double fs_viol{0.0};
        double obs_unexplained{0.0};
        double obs_fit_cost{0.0};
        double geom_cost{0.0};
        double prot_z_dir{0.0}; // (R_try * prot_rel_cad).z — dương lớn nhất khi quai giấu thẳng sau lưng (+Z_cam)
    };

    auto evaluateAngle = [&](double deg) -> ProtrusionEval {
        ProtrusionEval ev;
        const double rad = deg * kPi / 180.0;
        const cv::Matx33d R_try = so3Exp(u_axis * rad) * pose.R;
        const cv::Vec3d   t_try = world_pivot - R_try * _cad_body_pivot;
        const cv::Vec3d   prot_dir_cam = R_try * prot_rel_cad;
        ev.prot_z_dir = prot_dir_cam[2];

        int unocc_cnt = 0;
        int spill_cnt = 0;
        int fs_valid = 0;
        int fs_viol_cnt = 0;

        for (const auto& p_cad : prot_sub) {
            const cv::Vec3d pc = R_try * p_cad + t_try;
            if (pc[2] <= 0.10) continue;

            const double uf = fx * pc[0] / pc[2] + cx;
            const double vf = fy * pc[1] / pc[2] + cy;
            const int u = static_cast<int>(std::round(uf));
            const int v = static_cast<int>(std::round(vf));

            // Bỏ qua đỉnh quai đang bị chính thân cốc tự che khuất phía sau
            const double d_piv_px = std::hypot(uf - u_piv, vf - v_piv);
            const bool self_occluded = (pc[2] > world_pivot[2] + 0.10 * _cad_body_radius_m) &&
                                       (d_piv_px < 0.92 * body_r_px);
            if (self_occluded) continue;

            ++unocc_cnt;
            if (has_mask) {
                if (u < 0 || u >= img_w || v < 0 || v >= img_h || fg_mask_2d.at<uint8_t>(v, u) == 0) {
                    ++spill_cnt;
                }
            }

            if (u >= 1 && u < img_w - 1 && v >= 1 && v < img_h - 1) {
                uint16_t min_raw = 0;
                for (int dv = -1; dv <= 1; ++dv) {
                    const uint16_t* row = depth_z16.ptr<uint16_t>(v + dv);
                    for (int du = -1; du <= 1; ++du) {
                        const uint16_t d = row[u + du];
                        if (d > 0 && (min_raw == 0 || d < min_raw)) min_raw = d;
                    }
                }
                if (min_raw > 0) {
                    ++fs_valid;
                    const double z_obs = static_cast<double>(min_raw) * scale;
                    if (z_obs > pc[2] + margin_protrusion) {
                        ++fs_viol_cnt;
                    }
                }
            }
        }

        if (unocc_cnt >= 6) {
            ev.mask_spill = has_mask ? (static_cast<double>(spill_cnt) / static_cast<double>(unocc_cnt)) : 0.0;
        }
        if (fs_valid >= 6) {
            ev.fs_viol = static_cast<double>(fs_viol_cnt) / static_cast<double>(fs_valid);
        }

        // Chiều ngược (obs -> CAD): bắt ngay khi quai thật ĐANG lộ nhưng CAD giấu sai ra sau
        if (!obs_sub.empty()) {
            const cv::Matx33d Rt = R_try.t();
            double sum_norm_d = 0.0;
            int unexp_cnt = 0;
            for (const auto& p_obs : obs_sub) {
                const cv::Vec3d p_local = Rt * (p_obs - t_try);
                double min_d2 = 1e9;
                for (const auto& q_cad : mesh_sub) {
                    const cv::Vec3d diff = p_local - q_cad;
                    const double d2 = diff.dot(diff);
                    if (d2 < min_d2) min_d2 = d2;
                }
                if (min_d2 > unexp_thr_sq) ++unexp_cnt;
                sum_norm_d += std::min(1.0, std::sqrt(min_d2) / tol_3d);
            }
            ev.obs_unexplained = static_cast<double>(unexp_cnt) / static_cast<double>(obs_sub.size());
            ev.obs_fit_cost = sum_norm_d / static_cast<double>(obs_sub.size());
        }

        ev.geom_cost = 2.6 * ev.fs_viol +
                       2.2 * ev.mask_spill +
                       3.2 * ev.obs_unexplained +
                       1.8 * ev.obs_fit_cost;
        return ev;
    };

    const ProtrusionEval base_ev = evaluateAngle(0.0);
    if (out_lobe_after) *out_lobe_after = std::max(base_ev.fs_viol, base_ev.mask_spill);

    // Kích hoạt ngay ở Frame 1 khi bất kỳ chiều nào (mask_spill / fs_viol / obs_unexplained) vượt ngưỡng
    const bool need_snap = (base_ev.mask_spill >= 0.25) ||
                           (base_ev.fs_viol >= 0.30) ||
                           (base_ev.obs_unexplained >= 0.08);
    if (!need_snap) {
        return false;
    }

    auto totalCost = [&](double deg, const ProtrusionEval& ev) -> double {
        // TRACKING: phạt góc ngắn nhất (0.015) để xoay vừa đủ giấu quai và giữ im tuyệt đối không rung
        return ev.geom_cost + (is_tracking ? (0.015 * std::abs(deg) / 180.0) : 0.0);
    };

    // Vòng 1 (Coarse): Quét 18 góc quanh 360°, bước 20°
    std::vector<std::pair<double, ProtrusionEval>> coarse_cands;
    coarse_cands.reserve(18);
    coarse_cands.push_back({0.0, base_ev});

    double min_total = totalCost(0.0, base_ev);
    double best_deg = 0.0;
    ProtrusionEval best_ev = base_ev;

    for (int deg = -160; deg <= 180; deg += 20) {
        if (deg == 0) continue;
        const ProtrusionEval ev = evaluateAngle(static_cast<double>(deg));
        coarse_cands.push_back({static_cast<double>(deg), ev});
        const double c = totalCost(static_cast<double>(deg), ev);
        if (c < min_total) {
            min_total = c;
            best_deg = static_cast<double>(deg);
            best_ev = ev;
        }
    }

    // Tie-breaker cho pha SEARCHING: trong các góc cùng đạt đáy tối ưu (cách min_geom < 0.02),
    // ưu tiên hướng quai thẳng ra sau lưng (+Z_cam) để hộp 3D cân đối ngay lúc đưa cốc vào.
    if (!is_tracking) {
        double min_geom = best_ev.geom_cost;
        for (const auto& kv : coarse_cands) {
            if (kv.second.geom_cost < min_geom) min_geom = kv.second.geom_cost;
        }
        double best_z_dir = -1e9;
        for (const auto& kv : coarse_cands) {
            if (kv.second.geom_cost <= min_geom + 0.02) {
                if (kv.second.prot_z_dir > best_z_dir) {
                    best_z_dir = kv.second.prot_z_dir;
                    best_deg = kv.first;
                    best_ev = kv.second;
                }
            }
        }
    }

    // Vòng 2 (Fine): Tinh chỉnh ±15° bước 3° quanh góc tốt nhất
    const double coarse_deg = best_deg;
    double best_fine_total = totalCost(best_deg, best_ev);
    for (int delta = -15; delta <= 15; delta += 3) {
        if (delta == 0) continue;
        const double try_deg = coarse_deg + static_cast<double>(delta);
        const ProtrusionEval ev = evaluateAngle(try_deg);
        const double c = totalCost(try_deg, ev);
        if (is_tracking) {
            if (c < best_fine_total) {
                best_fine_total = c;
                best_deg = try_deg;
                best_ev = ev;
            }
        } else {
            if (ev.geom_cost + 0.01 < best_ev.geom_cost ||
                (std::abs(ev.geom_cost - best_ev.geom_cost) <= 0.015 && ev.prot_z_dir > best_ev.prot_z_dir)) {
                best_deg = try_deg;
                best_ev = ev;
            }
        }
    }

    const bool meaningful_drop =
        (base_ev.mask_spill - best_ev.mask_spill >= 0.15) ||
        (base_ev.fs_viol - best_ev.fs_viol >= 0.15) ||
        (base_ev.obs_unexplained - best_ev.obs_unexplained >= 0.04);

    if (meaningful_drop && (best_ev.geom_cost + 0.08 < base_ev.geom_cost) && std::abs(best_deg) >= 5.0) {
        const double rad = best_deg * kPi / 180.0;
        pose.R = so3Exp(u_axis * rad) * pose.R;
        pose.t = world_pivot - pose.R * _cad_body_pivot;

        const cv::Vec3d euler = rotationMatrixToEulerDeg(pose.R, false);
        pose.roll_deg  = euler[0];
        pose.pitch_deg = euler[1];
        pose.yaw_deg   = euler[2];
        if (out_lobe_after) *out_lobe_after = std::max(best_ev.fs_viol, best_ev.mask_spill);
        return true;
    }
    return false;
}

ObjectPose UniversalPoseEstimator::estimate(const cv::Mat& rgb,
                                            const cv::Mat& depth_z16,
                                            const CameraIntrinsics& intr,
                                            const cv::Rect& roi_hint)
{
    auto t_start = std::chrono::steady_clock::now();
    ObjectPose pose;
    pose.model_name = _model_name;
    _last_valid_depth_pts = 0;
    _last_floor_locked = false;
    _last_floor_pitch_deg = 0.0;
    _last_sparse_depth_fallback = false;
    _last_ai_latency_ms = 0.0;
    _last_solve_latency_ms = 0.0;
    _last_total_latency_ms = 0.0;
    _last_segmented_points.clear();
    _last_fg_mask_2d.release();

    if (!_initialized || depth_z16.empty()) return pose;

    // Fast-path Hybrid 2D-3D Warm-Start Tracking khi đã khóa 2 frame liên tiếp và không bật ROI thủ công
    const PoseRefinerCallbacks tracker_cb = makeTrackerCallbacks();
    bool has_tracked_fallback = false;
    ObjectPose tracked_fallback;
    if (_tracker.isEnabled() && !_multi_instance_enabled && roi_hint.empty() && _tracker.isTrackingActive()) {
        ObjectPose tracked;
        std::vector<cv::Vec3f> local_fg;
        if (_tracker.trackFrame(rgb, depth_z16, intr, tracker_cb, tracked, local_fg)) {
            _global_search_cooldown = 0;
            _last_valid_depth_pts = static_cast<int>(local_fg.size());
            _last_sparse_depth_fallback = (local_fg.size() < 250);
            _last_segmented_points = std::move(local_fg);
            if (tracked.confidence >= 0.60f || (tracked.confidence >= 0.56f && tracked.rmse_m <= 0.0042)) {
                auto t_end = std::chrono::steady_clock::now();
                _last_ai_latency_ms = 0.0;
                _last_total_latency_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();
                _last_solve_latency_ms = _last_total_latency_ms;
                return tracked;
            }
            // Adaptive Re-check: chỉ chạy Global nếu chất lượng track suy giảm (< 0.62)
            has_tracked_fallback = true;
            tracked_fallback = tracked;
            pose = std::move(tracked);
        }
    } else if (_tracker.isEnabled() && !_multi_instance_enabled && roi_hint.empty() && _tracker.hasOccludedMemory()) {
        // Point2Pose Long-Range Occlusion Re-ID (< 2.5 ms, ZERO FastSAM/DINOv2/ONNX!)
        ObjectPose reloc;
        std::vector<cv::Vec3f> reloc_fg;
        if (_tracker.tryRelocalizeFromMemory(rgb, depth_z16, intr, tracker_cb, reloc, reloc_fg)) {
            _global_search_cooldown = 0;
            _last_valid_depth_pts = static_cast<int>(reloc_fg.size());
            _last_sparse_depth_fallback = (reloc_fg.size() < 250);
            _last_segmented_points = std::move(reloc_fg);
            auto t_end = std::chrono::steady_clock::now();
            _last_ai_latency_ms = 0.0;
            _last_total_latency_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();
            _last_solve_latency_ms = _last_total_latency_ms;
            return reloc;
        }
    }

    // Throttle heavy FastSAM + DINOv2 global backbone during consecutive empty/occluded streaming frames
    const bool allow_heavy_mask_search = (!_tracker.isEnabled() || !roi_hint.empty() || _global_search_cooldown <= 0);
    if (_global_search_cooldown > 0) --_global_search_cooldown;

    cv::Mat fg_mask_2d;
    std::vector<MatchedMaskCandidate> mask_cands;
    if (allow_heavy_mask_search && _mask_matcher.isReady() && !rgb.empty() && roi_hint.empty() && !_is_floor_standing) {
        mask_cands = _mask_matcher.match(rgb, depth_z16, intr, _real_bounding_diag_m, 2);
        if (!mask_cands.empty() && mask_cands[0].score >= 0.42f) {
            fg_mask_2d = mask_cands[0].mask_u8.clone();
            expandMaskWithColorConnectedness(fg_mask_2d, rgb);
            _last_fg_mask_2d = fg_mask_2d.clone();
            _global_m3t.updateAppearanceModel(rgb, fg_mask_2d);
        }
    }

    SegmentationResult seg_res = _scene_segmenter.segment(depth_z16, intr, roi_hint, _num_obs_points, fg_mask_2d);
    if (!fg_mask_2d.empty() && !seg_res.valid) {
        fg_mask_2d.release();
        seg_res = _scene_segmenter.segment(depth_z16, intr, roi_hint, _num_obs_points);
    }
    _last_valid_depth_pts = static_cast<int>(seg_res.dense_object_points.size());
    _last_floor_locked = (_is_floor_standing && seg_res.floor_detected);
    _last_floor_pitch_deg = seg_res.floor_pitch_deg;
    _last_sparse_depth_fallback = (_last_valid_depth_pts >= 20 && _last_valid_depth_pts < 250);
    _last_segmented_points = seg_res.dense_object_points;

    if (!seg_res.valid) {
        auto t_end = std::chrono::steady_clock::now();
        _last_total_latency_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();
        _last_solve_latency_ms = _last_total_latency_ms;
        return pose;
    }

    double ai_ms = 0.0;
    double z_fg_est = -1.0;
    if (seg_res.dense_object_points.size() >= 40) {
        std::vector<double> zs_fg;
        zs_fg.reserve(seg_res.dense_object_points.size());
        for (const auto& p : seg_res.dense_object_points) {
            if (p[2] > 0.05f) zs_fg.push_back(p[2]);
        }
        if (zs_fg.size() >= 20) {
            std::nth_element(zs_fg.begin(), zs_fg.begin() + zs_fg.size() / 2, zs_fg.end());
            z_fg_est = zs_fg[zs_fg.size() / 2];
        }
    }
    const double d_scale_est = (intr.depth_scale > 0.0) ? intr.depth_scale : 0.001;
    const RgbEdgeMaps dt_canny = (!_is_floor_standing && !rgb.empty())
        ? buildRgbCannyDistanceTransform(rgb, fg_mask_2d, true, depth_z16, d_scale_est, z_fg_est, _real_bounding_diag_m)
        : RgbEdgeMaps{};
    const double sil_fx = (intr.fx > 100.0) ? intr.fx : 600.0;
    const double sil_fy = (intr.fy > 100.0) ? intr.fy : sil_fx;
    const double sil_cx = (intr.ppx > 10.0) ? intr.ppx : ((intr.cx > 10.0) ? intr.cx : 0.5 * depth_z16.cols);
    const double sil_cy = (intr.ppy > 10.0) ? intr.ppy : ((intr.cy > 10.0) ? intr.cy : 0.5 * depth_z16.rows);

    if (!_is_floor_standing && seg_res.multi_clusters.size() > 1) {
        double best_strict_rank = -1e9;
        double best_fb_rank = -1e9;
        ObjectPose best_fb_pose;
        const size_t max_single_cands = fg_mask_2d.empty() ? 12 : 8;
        const size_t n_try = std::min<size_t>(seg_res.multi_clusters.size(), max_single_cands);
        for (size_t i = 0; i < n_try; ++i) {
            const auto& cl = seg_res.multi_clusters[i];
            if (cl.points.size() < 20) continue;
            const std::vector<cv::Vec3f>& dense_cl = cl.dense_points.empty() ? cl.points : cl.dense_points;
            double c_ai = 0.0;
            ObjectPose cand = estimateSingleCluster(cl.points, dense_cl, seg_res.floor_plane, seg_res.floor_detected,
                                                    seg_res.floor_pitch_deg, rgb, intr, depth_z16.cols, depth_z16.rows, &c_ai, depth_z16);
            ai_ms += c_ai;
            if (!cand.valid) continue;

            // Adaptive Depth-Quality Gate: eta_depth >= 0.65 => Depth sạch (khóa nhánh Canny 2D RGB)
            const double eta_depth = computeProjectedDepthCoverage(
                cand.R, cand.t, _mesh_pts, _mesh_normals, depth_z16,
                sil_fx, sil_fy, sil_cx, sil_cy, d_scale_est, _real_bounding_diag_m);
            const bool clean_depth_mode = (eta_depth >= 0.65);

            double sil_cost = 0.0;
            double z_hole_frac = 0.0;
            if (!clean_depth_mode && !_mesh_pts.empty() && _global_m3t.hasAppearanceModel() && !rgb.empty()) {
                cv::Matx33d R_m3t = cand.R;
                cv::Vec3d t_m3t = cand.t;
                if (_global_m3t.refinePoseContourOnly(rgb, _mesh_pts, R_m3t, t_m3t, intr, 4) >= 12 &&
                    isInTargetWorkspace(t_m3t)) {
                    cand.R = R_m3t;
                    cand.t = t_m3t;
                }
            }
            if (!clean_depth_mode && !dt_canny.empty()) {
                const double max_ws_z = std::clamp(_real_bounding_diag_m * 4.2 + 0.35, 1.00, 2.50);
                sil_cost = refineTranslationOnRgbSilhouette(
                    cand.R, cand.t, cv::Vec3d(cl.centroid), _cad_min, _cad_max, seg_res.floor_plane, seg_res.floor_detected,
                    _mesh_pts, _mesh_normals, dt_canny, depth_z16, sil_fx, sil_fy, sil_cx, sil_cy, max_ws_z);
                cand.t_glass = cand.t;
                const cv::Vec3d euler = rotationMatrixToEulerDeg(cand.R, false);
                cand.roll_deg = euler[0];
                cand.pitch_deg = euler[1];
                cand.yaw_deg = euler[2];
                cand.bbox_2d = projectCadBoundingBox(cand.R, cand.t, intr, depth_z16.cols, depth_z16.rows, &cand.corners_2d);
                if (!isInTargetWorkspace(cand.t)) continue;
                z_hole_frac = computeProjectedZeroDepthFraction(
                    cand.R, cand.t, _cad_min, _cad_max, depth_z16, sil_fx, sil_fy, sil_cx, sil_cy);
            }

            ObjectPose strict_cand = cand;
            const bool strong_rgb_sil = (!clean_depth_mode && !dt_canny.empty() && sil_cost <= 5.5 && z_hole_frac >= 0.35 &&
                                         cand.inliers_count >= 12 && cand.rmse_m <= 0.016);
            const bool acceptable_rgb_sil = (clean_depth_mode || dt_canny.empty() || sil_cost <= 9.5);
            const bool passed_unclipped = acceptable_rgb_sil &&
                rescorePoseUnclipped(strict_cand, seg_res.foreground_points, depth_z16, intr, depth_z16.cols, depth_z16.rows, true);
            if (passed_unclipped || strong_rgb_sil) {
                if (passed_unclipped && !clean_depth_mode && !dt_canny.empty() && sil_cost <= 6.2) {
                    strict_cand.confidence = std::clamp(strict_cand.confidence + 0.12f, 0.05f, 0.99f);
                } else if (!passed_unclipped && strong_rgb_sil) {
                    strict_cand = cand;
                    strict_cand.rgb_sil_strong = true;
                    if (strict_cand.method == "pca_fallback_seed") {
                        strict_cand.method = "rgb_sil_refined";
                    }
                    strict_cand.confidence = std::clamp(strict_cand.confidence + 0.18f, 0.05f, 0.99f);
                }
                double rank = static_cast<double>(strict_cand.confidence)
                            - 2.0 * std::max(0.0, strict_cand.rmse_m - 0.015)
                            - (clean_depth_mode ? 0.0 : (0.04 * sil_cost))
                            - 0.22 * strict_cand.t[2];
                if (rank > best_strict_rank) {
                    best_strict_rank = rank;
                    pose = std::move(strict_cand);
                }
                if (pose.valid && passed_unclipped && pose.confidence >= 0.80f && pose.rmse_m <= 0.0045) {
                    break; // Chỉ dừng sớm khi đã khóa thực sự chắc chắn để tránh dừng nhầm ở cụm tay/cụm nhiễu
                }
            } else if (clean_depth_mode || dt_canny.empty() || sil_cost <= 6.5) {
                if (rescorePoseUnclipped(cand, seg_res.foreground_points, depth_z16, intr, depth_z16.cols, depth_z16.rows, false)) {
                    double rank = static_cast<double>(cand.confidence) - 2.0 * std::max(0.0, cand.rmse_m - 0.015) - (clean_depth_mode ? 0.0 : (0.06 * sil_cost));
                    if (rank > best_fb_rank) {
                        best_fb_rank = rank;
                        best_fb_pose = std::move(cand);
                    }
                }
            }
        }
        if (!pose.valid && best_fb_pose.valid &&
            DetectionAcceptancePolicy::isAccepted(best_fb_pose, _real_bounding_diag_m, _is_floor_standing)) {
            pose = std::move(best_fb_pose);
        }
        if (pose.valid) {
            _last_valid_depth_pts = pose.valid_depth_pts;
            _last_sparse_depth_fallback = pose.sparse_depth_fallback;
            _last_segmented_points = pose.segmented_points;
        }
    } else {
        pose = estimateSingleCluster(seg_res.object_points,
                                     seg_res.dense_object_points,
                                     seg_res.floor_plane,
                                     seg_res.floor_detected,
                                     seg_res.floor_pitch_deg,
                                     rgb, intr, depth_z16.cols, depth_z16.rows, &ai_ms, depth_z16);
        const bool allow_hold_accept = (_tracker.isTrackingActive() || has_tracked_fallback);
        bool orig_accepted = pose.valid && DetectionAcceptancePolicy::isAccepted(
            pose, _real_bounding_diag_m, _is_floor_standing, allow_hold_accept);
        const double eta_single = (pose.valid && !_is_floor_standing)
            ? computeProjectedDepthCoverage(pose.R, pose.t, _mesh_pts, _mesh_normals, depth_z16,
                                            sil_fx, sil_fy, sil_cx, sil_cy, d_scale_est, _real_bounding_diag_m)
            : 0.0;
        if (pose.valid && !_is_floor_standing && !dt_canny.empty() && eta_single < 0.65) {
            const double sil_before = computeRgbSilhouetteChamferCost(
                pose.R, pose.t, _mesh_pts, _mesh_normals, dt_canny, sil_fx, sil_fy, sil_cx, sil_cy, true);
            if (!dt_canny.fg_sample_pts.empty()) {
                cv::Vec3d c_fg(0.0, 0.0, 0.0);
                const auto& pts_ref = seg_res.dense_object_points.empty() ? seg_res.object_points : seg_res.dense_object_points;
                if (!pts_ref.empty()) {
                    for (const auto& p : pts_ref) c_fg += cv::Vec3d(p);
                    c_fg *= (1.0 / static_cast<double>(pts_ref.size()));
                }
                ObjectPose sil_cand = pose;
                const double max_ws_z = std::clamp(_real_bounding_diag_m * 4.2 + 0.35, 1.00, 2.50);
                refineTranslationOnRgbSilhouette(
                    sil_cand.R, sil_cand.t, c_fg, _cad_min, _cad_max, seg_res.floor_plane, seg_res.floor_detected,
                    _mesh_pts, _mesh_normals, dt_canny, depth_z16, sil_fx, sil_fy, sil_cx, sil_cy, max_ws_z);
                const double sil_after = computeRgbSilhouetteChamferCost(
                    sil_cand.R, sil_cand.t, _mesh_pts, _mesh_normals, dt_canny, sil_fx, sil_fy, sil_cx, sil_cy, true);
                if (isInTargetWorkspace(sil_cand.t) && sil_after + 0.20 < sil_before) {
                    if (pts_ref.size() >= 24) {
                        const size_t step_p = std::max<size_t>(1, pts_ref.size() / 600);
                        std::vector<cv::Vec3d> fg_p;
                        fg_p.reserve(pts_ref.size() / step_p + 1);
                        for (size_t i = 0; i < pts_ref.size(); i += step_p) fg_p.emplace_back(pts_ref[i]);
                        cv::Matx33d R_icp = sil_cand.R;
                        cv::Vec3d t_icp = sil_cand.t;
                        const std::vector<double> p_scales = {
                            std::clamp(0.045 * _real_bounding_diag_m, 0.008, 0.032),
                            std::clamp(0.020 * _real_bounding_diag_m, 0.004, 0.015)
                        };
                        runPointToPlaneIcpGeneric(sil_cand.R, sil_cand.t, _mesh_pts, _mesh_normals, fg_p,
                                                  1, std::max<size_t>(1, _mesh_pts.size() / 1600),
                                                  p_scales, 10, sil_fx, sil_fy, sil_cx, sil_cy,
                                                  depth_z16.cols, depth_z16.rows, R_icp, t_icp);
                        if (isInTargetWorkspace(t_icp) && cv::norm(t_icp - sil_cand.t) <= 0.035) {
                            const double sil_after_icp = computeRgbSilhouetteChamferCost(
                                R_icp, t_icp, _mesh_pts, _mesh_normals, dt_canny, sil_fx, sil_fy, sil_cx, sil_cy, true);
                            if (sil_after_icp <= sil_after + 0.15) {
                                sil_cand.R = R_icp;
                                sil_cand.t = t_icp;
                            }
                        }
                    }
                    const double sil_icp = computeRgbSilhouetteChamferCost(
                        sil_cand.R, sil_cand.t, _mesh_pts, _mesh_normals, dt_canny, sil_fx, sil_fy, sil_cx, sil_cy, true);
                    if (sil_icp + 0.15 < sil_before) {
                        sil_cand.t_glass = sil_cand.t;
                        const cv::Vec3d eu = rotationMatrixToEulerDeg(sil_cand.R, false);
                        sil_cand.roll_deg = eu[0];
                        sil_cand.pitch_deg = eu[1];
                        sil_cand.yaw_deg = eu[2];
                        sil_cand.bbox_2d = projectCadBoundingBox(sil_cand.R, sil_cand.t, intr, depth_z16.cols, depth_z16.rows, &sil_cand.corners_2d);
                        if (rescorePoseUnclipped(sil_cand, seg_res.foreground_points, depth_z16, intr, depth_z16.cols, depth_z16.rows, false) &&
                            sil_cand.rmse_m <= std::max(0.015, pose.rmse_m + 0.004)) {
                            const bool sil_accepted = DetectionAcceptancePolicy::isAccepted(
                                sil_cand, _real_bounding_diag_m, _is_floor_standing, allow_hold_accept);
                            if (!orig_accepted ||
                                (sil_accepted && sil_cand.confidence >= pose.confidence - 0.02f &&
                                 sil_cand.rmse_m <= pose.rmse_m + 0.003)) {
                                pose = std::move(sil_cand);
                                orig_accepted = orig_accepted || sil_accepted;
                            }
                        }
                    }
                }
            }
        }
        if (pose.valid && !_is_floor_standing &&
            seg_res.foreground_points.size() > static_cast<size_t>(pose.valid_depth_pts * 1.18)) {
            ObjectPose rescored = pose;
            if (rescorePoseUnclipped(rescored, seg_res.foreground_points, depth_z16, intr, depth_z16.cols, depth_z16.rows, false)) {
                if (!orig_accepted ||
                    (DetectionAcceptancePolicy::isAccepted(rescored, _real_bounding_diag_m, _is_floor_standing, allow_hold_accept) &&
                     rescored.confidence + 0.03f >= pose.confidence)) {
                    pose = std::move(rescored);
                }
            }
        }
    }

    if (pose.valid && !DetectionAcceptancePolicy::isAccepted(pose, _real_bounding_diag_m, _is_floor_standing, _tracker.isTrackingActive() || has_tracked_fallback)) {
        pose.valid = false;
    }

    if (!pose.valid && !_is_floor_standing && !dt_canny.empty()) {
        const double max_ws_z = std::clamp(_real_bounding_diag_m * 4.2 + 0.35, 1.00, 2.50);
        auto hole_seeds = proposeDepthHoleSeeds(rgb, depth_z16, intr, seg_res.floor_plane, seg_res.floor_detected, roi_hint);
        double best_hole_rank = -1e9;
        for (auto& seed : hole_seeds) {
            // 1. Thử giải cụm 3D cục bộ (Nắp + Đế) trong khung ROI mở rộng quanh hố khuyết Depth
            if (seed.bbox_2d.width > 12.0f && seed.bbox_2d.height > 12.0f) {
                const int pad_x = std::max(24, static_cast<int>(std::round(0.30f * seed.bbox_2d.width)));
                const int pad_y = std::max(28, static_cast<int>(std::round(0.28f * seed.bbox_2d.height)));
                const int rx0 = std::max(0, static_cast<int>(std::floor(seed.bbox_2d.x)) - pad_x);
                const int ry0 = std::max(0, static_cast<int>(std::floor(seed.bbox_2d.y)) - pad_y);
                const int rx1 = std::min(depth_z16.cols, static_cast<int>(std::ceil(seed.bbox_2d.x + seed.bbox_2d.width)) + pad_x);
                const int ry1 = std::min(depth_z16.rows, static_cast<int>(std::ceil(seed.bbox_2d.y + seed.bbox_2d.height)) + pad_y);
                const cv::Rect hole_roi(rx0, ry0, std::max(1, rx1 - rx0), std::max(1, ry1 - ry0));

                SegmentationResult hole_seg = _scene_segmenter.segment(depth_z16, intr, hole_roi, _num_obs_points);
                if (hole_seg.valid && hole_seg.object_points.size() >= 20) {
                    double c_ai = 0.0;
                    ObjectPose roi_cand = estimateSingleCluster(
                        hole_seg.object_points, hole_seg.dense_object_points,
                        seg_res.floor_plane, false, seg_res.floor_pitch_deg,
                        rgb, intr, depth_z16.cols, depth_z16.rows, &c_ai);
                    ai_ms += c_ai;
                    if (roi_cand.valid) {
                        const double roi_sil = refineTranslationOnRgbSilhouette(
                            roi_cand.R, roi_cand.t, seed.t, _cad_min, _cad_max, seg_res.floor_plane, seg_res.floor_detected,
                            _mesh_pts, _mesh_normals, dt_canny, depth_z16, sil_fx, sil_fy, sil_cx, sil_cy, max_ws_z);
                        if (isInTargetWorkspace(roi_cand.t) && roi_sil <= 6.2) {
                            roi_cand.t_glass = roi_cand.t;
                            const cv::Vec3d eu = rotationMatrixToEulerDeg(roi_cand.R, false);
                            roi_cand.roll_deg = eu[0];
                            roi_cand.pitch_deg = eu[1];
                            roi_cand.yaw_deg = eu[2];
                            roi_cand.bbox_2d = projectCadBoundingBox(roi_cand.R, roi_cand.t, intr, depth_z16.cols, depth_z16.rows, &roi_cand.corners_2d);
                            rescorePoseUnclipped(roi_cand, seg_res.foreground_points, depth_z16, intr, depth_z16.cols, depth_z16.rows, false);
                            if (roi_sil <= 4.8) {
                                roi_cand.rgb_sil_strong = true;
                                roi_cand.confidence = std::clamp(roi_cand.confidence + 0.20f, 0.05f, 0.99f);
                            }
                            if (DetectionAcceptancePolicy::isAccepted(roi_cand, _real_bounding_diag_m, _is_floor_standing)) {
                                const double rnk = static_cast<double>(roi_cand.confidence) - 0.04 * roi_sil;
                                if (rnk > best_hole_rank) {
                                    best_hole_rank = rnk;
                                    pose = std::move(roi_cand);
                                }
                            }
                        }
                    }
                }
            }

            // 2. Nhánh tinh chỉnh trực tiếp hạt giống Pinhole + Rim Depth
            const double sil_cost = refineTranslationOnRgbSilhouette(
                seed.R, seed.t, seed.t, _cad_min, _cad_max, seg_res.floor_plane, seg_res.floor_detected,
                _mesh_pts, _mesh_normals, dt_canny, depth_z16, sil_fx, sil_fy, sil_cx, sil_cy, max_ws_z);
            if (!isInTargetWorkspace(seed.t)) continue;

            seed.t_glass = seed.t;
            const cv::Vec3d euler = rotationMatrixToEulerDeg(seed.R, false);
            seed.roll_deg = euler[0];
            seed.pitch_deg = euler[1];
            seed.yaw_deg = euler[2];
            seed.bbox_2d = projectCadBoundingBox(seed.R, seed.t, intr, depth_z16.cols, depth_z16.rows, &seed.corners_2d);

            double empty_behind_frac = 0.0, ring_jump_frac = 1.0, wide_out_frac = 1.0, wide_convex_ratio = 1.0;
            int ring_tot = 0;
            computeSilhouetteAndEmptyBehind(seed.R, seed.t, _mesh_pts, depth_z16,
                                            sil_fx, sil_fy, sil_cx, sil_cy, _real_bounding_diag_m,
                                            empty_behind_frac, ring_jump_frac,
                                            wide_out_frac, wide_convex_ratio, ring_tot);
            if (empty_behind_frac > 0.22 || (ring_tot >= 24 && ring_jump_frac < 0.30)) continue;

            rescorePoseUnclipped(seed, seg_res.foreground_points, depth_z16, intr, depth_z16.cols, depth_z16.rows, false);
            if (sil_cost <= 5.2) {
                seed.rgb_sil_strong = true;
                seed.method = "depth_hole_rgb_refined";
                seed.confidence = std::max(seed.confidence,
                                           static_cast<float>(std::clamp(0.92 - 0.05 * sil_cost, 0.66, 0.92)));
            }
            if (!DetectionAcceptancePolicy::isAccepted(seed, _real_bounding_diag_m, _is_floor_standing)) continue;

            const double rank = static_cast<double>(seed.confidence) - 0.04 * sil_cost - 0.25 * empty_behind_frac;
            if (rank > best_hole_rank) {
                best_hole_rank = rank;
                pose = std::move(seed);
            }
        }
    }

    // Ưu tiên 2: Nếu cụm tiền cảnh trong fg_mask_2d thiếu điểm Depth (< 100 điểm) hoặc chưa có pose hợp lệ,
    // dùng R_cw_prior + bù góc xoay liên tục 2D PCA quanh tia nhìn (dtheta và dtheta + pi) + Visible-Surface Centroid.
    if (!pose.valid && !_is_floor_standing && !mask_cands.empty() && mask_cands[0].score >= 0.42f &&
        !dt_canny.empty() && !seg_res.dense_object_points.empty() && seg_res.dense_object_points.size() < 100) {
        cv::Vec3d c_fg(0.0, 0.0, 0.0);
        for (const auto& p : seg_res.dense_object_points) c_fg += cv::Vec3d(p);
        c_fg *= (1.0 / static_cast<double>(seg_res.dense_object_points.size()));
        const cv::Vec3d v_ray = (cv::norm(c_fg) > 0.10) ? (c_fg * (1.0 / cv::norm(c_fg))) : cv::Vec3d(0.0, 0.0, 1.0);
        const cv::Vec3d cad_mid = 0.5 * (_cad_min + _cad_max);
        const double max_ws_z = std::clamp(_real_bounding_diag_m * 4.2 + 0.35, 1.00, 2.50);

        std::vector<double> dthetas = {mask_cands[0].dtheta_pca_rad};
        if (mask_cands[0].pca_elongated) dthetas.push_back(mask_cands[0].dtheta_pca_rad + kPi);
        double best_pr_rank = -1e9;
        for (double dth : dthetas) {
            cv::Mat rvec_mat = (cv::Mat_<double>(3, 1) << v_ray[0] * dth, v_ray[1] * dth, v_ray[2] * dth);
            cv::Mat R_roll_mat;
            cv::Rodrigues(rvec_mat, R_roll_mat);
            cv::Matx33d R_roll;
            for (int r = 0; r < 3; ++r)
                for (int c = 0; c < 3; ++c)
                    R_roll(r, c) = R_roll_mat.at<double>(r, c);

            ObjectPose pr;
            pr.valid = true;
            pr.model_name = _model_name;
            pr.method = "mask_pca_prior";
            pr.R = R_roll * mask_cands[0].R_cw_prior;
            const cv::Vec3d c_vis = computeVisibleSurfaceCentroid(pr.R, v_ray, _mesh_pts, _mesh_normals, cad_mid);
            pr.t = c_fg - pr.R * c_vis;
            const double sil_c = refineTranslationOnRgbSilhouette(
                pr.R, pr.t, c_fg, _cad_min, _cad_max, seg_res.floor_plane, seg_res.floor_detected,
                _mesh_pts, _mesh_normals, dt_canny, depth_z16, sil_fx, sil_fy, sil_cx, sil_cy, max_ws_z);
            if (!isInTargetWorkspace(pr.t)) continue;
            if (seg_res.dense_object_points.size() >= 32) {
                refineMultiScaleMeshICP(seg_res.dense_object_points, pr, intr);
            }
            pr.t_glass = pr.t;
            const cv::Vec3d eu = rotationMatrixToEulerDeg(pr.R, false);
            pr.roll_deg = eu[0];
            pr.pitch_deg = eu[1];
            pr.yaw_deg = eu[2];
            pr.bbox_2d = projectCadBoundingBox(pr.R, pr.t, intr, depth_z16.cols, depth_z16.rows, &pr.corners_2d);
            rescorePoseUnclipped(pr, seg_res.foreground_points, depth_z16, intr, depth_z16.cols, depth_z16.rows, false);
            if (sil_c <= 5.5) {
                pr.rgb_sil_strong = true;
                pr.confidence = std::clamp(pr.confidence + 0.16f, 0.05f, 0.99f);
            }
            if (DetectionAcceptancePolicy::isAccepted(pr, _real_bounding_diag_m, _is_floor_standing)) {
                const double rnk = static_cast<double>(pr.confidence) - 0.04 * sil_c;
                if (rnk > best_pr_rank) {
                    best_pr_rank = rnk;
                    pose = std::move(pr);
                }
            }
        }
    }

    // Chống nhảy cụm sai & lật góc đối xứng khi Global Detection chạy lại trong lúc đang track
    const ObjectPose& prev_track = _tracker.currentPose();
    if (_tracker.isEnabled() && !_multi_instance_enabled && roi_hint.empty() &&
        pose.valid && prev_track.valid && _tracker.isTrackingActive()) {
        const double g_jump = cv::norm(pose.t - prev_track.t);
        if (has_tracked_fallback) {
            const bool bad_jump = (g_jump > std::max(0.055, 0.24 * _real_bounding_diag_m)) &&
                                  (pose.confidence < tracked_fallback.confidence + 0.10f);
            const bool worse_jump = (g_jump > 0.030 && pose.rmse_m > prev_track.rmse_m + 0.0045 &&
                                     pose.confidence < tracked_fallback.confidence + 0.08f);
            if (bad_jump || worse_jump) {
                pose = std::move(tracked_fallback);
            }
        } else if (_tracker.state() == TrackState::TRACKING) {
            // Khi trackFrame đã mất dấu nhưng chưa vào HOLD, chỉ chặn Global nhảy xa nếu kết quả Global yếu
            const bool weak_distant_jump = (g_jump > std::max(0.10, 0.45 * _real_bounding_diag_m)) &&
                                           (pose.confidence < 0.72f || pose.rmse_m > prev_track.rmse_m + 0.008);
            if (weak_distant_jump) {
                pose = ObjectPose{};
            }
        }
    }
    if (_tracker.isEnabled() && !_multi_instance_enabled && roi_hint.empty() &&
        pose.valid && prev_track.valid && !_is_floor_standing) {
        const cv::Vec3d span = _cad_max - _cad_min;
        int long_ax = 2;
        if (span[0] >= span[1] && span[0] >= span[2]) long_ax = 0;
        else if (span[1] >= span[0] && span[1] >= span[2]) long_ax = 1;
        for (int a = 0; a < 3; ++a) {
            if (std::abs(prev_track.R(1, a)) > 0.72) {
                long_ax = a;
                break;
            }
        }
        const int ax1 = (long_ax + 1) % 3;
        const int ax2 = (long_ax + 2) % 3;
        const cv::Vec3d z_cur(pose.R(0, long_ax), pose.R(1, long_ax), pose.R(2, long_ax));
        const cv::Vec3d z_prv(prev_track.R(0, long_ax), prev_track.R(1, long_ax), prev_track.R(2, long_ax));
        const cv::Vec3d x_cur(pose.R(0, ax1), pose.R(1, ax1), pose.R(2, ax1));
        const cv::Vec3d x_prv(prev_track.R(0, ax1), prev_track.R(1, ax1), prev_track.R(2, ax1));
        if (z_cur.dot(z_prv) > 0.70 && x_cur.dot(x_prv) < -0.50) {
            const cv::Vec3d cad_mid = 0.5 * (_cad_min + _cad_max);
            const cv::Vec3d win_c = pose.R * cad_mid + pose.t;
            cv::Matx33d R_flip = pose.R;
            for (int r = 0; r < 3; ++r) {
                R_flip(r, ax1) = -pose.R(r, ax1);
                R_flip(r, ax2) = -pose.R(r, ax2);
            }
            ObjectPose unflipped = pose;
            unflipped.R = R_flip;
            unflipped.t = win_c - R_flip * cad_mid;
            unflipped.t_glass = unflipped.t;
            if (rescorePoseUnclipped(unflipped, seg_res.foreground_points, depth_z16, intr, depth_z16.cols, depth_z16.rows, false) &&
                DetectionAcceptancePolicy::isAccepted(unflipped, _real_bounding_diag_m, _is_floor_standing) &&
                unflipped.confidence >= pose.confidence - 0.06f) {
                const cv::Vec3d eu = rotationMatrixToEulerDeg(unflipped.R, false);
                unflipped.roll_deg = eu[0];
                unflipped.pitch_deg = eu[1];
                unflipped.yaw_deg = eu[2];
                unflipped.bbox_2d = projectCadBoundingBox(unflipped.R, unflipped.t, intr, depth_z16.cols, depth_z16.rows, &unflipped.corners_2d);
                pose = std::move(unflipped);
            } else {
                ObjectPose cont = pose;
                cont.R = prev_track.R;
                cont.t = win_c - cont.R * cad_mid;
                cont.t_glass = cont.t;
                if (rescorePoseUnclipped(cont, seg_res.foreground_points, depth_z16, intr, depth_z16.cols, depth_z16.rows, false) &&
                    DetectionAcceptancePolicy::isAccepted(cont, _real_bounding_diag_m, _is_floor_standing) &&
                    cont.confidence >= pose.confidence - 0.12f) {
                    const cv::Vec3d eu = rotationMatrixToEulerDeg(cont.R, false);
                    cont.roll_deg = eu[0];
                    cont.pitch_deg = eu[1];
                    cont.yaw_deg = eu[2];
                    cont.bbox_2d = projectCadBoundingBox(cont.R, cont.t, intr, depth_z16.cols, depth_z16.rows, &cont.corners_2d);
                    pose = std::move(cont);
                }
            }
        } else if (z_cur.dot(z_prv) > 0.85 && x_cur.dot(x_prv) < 0.94) {
            const cv::Vec3d cad_mid = 0.5 * (_cad_min + _cad_max);
            const cv::Vec3d win_c = pose.R * cad_mid + pose.t;
            ObjectPose cont = pose;
            cont.R = prev_track.R;
            cont.t = win_c - cont.R * cad_mid;
            cont.t_glass = cont.t;
            if (rescorePoseUnclipped(cont, seg_res.foreground_points, depth_z16, intr, depth_z16.cols, depth_z16.rows, false) &&
                DetectionAcceptancePolicy::isAccepted(cont, _real_bounding_diag_m, _is_floor_standing) &&
                cont.confidence >= pose.confidence - 0.12f) {
                const cv::Vec3d eu = rotationMatrixToEulerDeg(cont.R, false);
                cont.roll_deg = eu[0];
                cont.pitch_deg = eu[1];
                cont.yaw_deg = eu[2];
                cont.bbox_2d = projectCadBoundingBox(cont.R, cont.t, intr, depth_z16.cols, depth_z16.rows, &cont.corners_2d);
                pose = std::move(cont);
            }
        }
    }

    // Cập nhật State Machine SEARCHING <-> TRACKING <-> HOLD <-> LOST qua TemporalPoseTracker
    if (_tracker.isEnabled() && !_multi_instance_enabled && roi_hint.empty()) {
        _tracker.updateFromGlobal(pose, rgb, seg_res.floor_plane, seg_res.floor_detected, intr, tracker_cb, fg_mask_2d, depth_z16);
        if (!pose.valid && allow_heavy_mask_search) {
            _global_search_cooldown = _tracker.hasOccludedMemory() ? 4 : 2;
        } else if (pose.valid) {
            _global_search_cooldown = 0;
        }
    }

    auto t_end = std::chrono::steady_clock::now();
    _last_ai_latency_ms = ai_ms;
    _last_total_latency_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();
    _last_solve_latency_ms = std::max(0.0, _last_total_latency_ms - _last_ai_latency_ms);
    return pose;
}

std::vector<ObjectPose> UniversalPoseEstimator::estimateMultiObjects(const cv::Mat& rgb,
                                                                     const cv::Mat& depth_z16,
                                                                     const CameraIntrinsics& intr,
                                                                     const cv::Rect& roi_hint)
{
    auto t_start = std::chrono::steady_clock::now();
    std::vector<ObjectPose> results;
    _last_valid_depth_pts = 0;
    _last_floor_locked = false;
    _last_floor_pitch_deg = 0.0;
    _last_sparse_depth_fallback = false;
    _last_ai_latency_ms = 0.0;
    _last_solve_latency_ms = 0.0;
    _last_total_latency_ms = 0.0;
    _last_segmented_points.clear();

    if (!_initialized || depth_z16.empty()) return results;

    if (!_multi_instance_enabled) {
        ObjectPose single = estimate(rgb, depth_z16, intr, roi_hint);
        const bool allow_hold = _tracker.isTrackingActive() ||
                                (single.method == "TRACKED/HOLD") ||
                                (single.method == "warm_start_icp");
        if (single.valid &&
            DetectionAcceptancePolicy::isAccepted(single, _real_bounding_diag_m, _is_floor_standing, allow_hold)) {
            results.push_back(std::move(single));
        }
        return results;
    }

    const double d_scale_est = (intr.depth_scale > 0.0) ? intr.depth_scale : 0.001;
    const double sil_fx = (intr.fx > 100.0) ? intr.fx : 600.0;
    const double sil_fy = (intr.fy > 100.0) ? intr.fy : sil_fx;
    const double sil_cx = (intr.ppx > 10.0) ? intr.ppx : ((intr.cx > 10.0) ? intr.cx : 0.5 * depth_z16.cols);
    const double sil_cy = (intr.ppy > 10.0) ? intr.ppy : ((intr.cy > 10.0) ? intr.cy : 0.5 * depth_z16.rows);

    double total_ai_ms = 0.0;
    bool ran_mask_multi = false;

    const bool use_multi_tracking = _tracker.isEnabled() && roi_hint.empty() && !_is_floor_standing;
    const PoseRefinerCallbacks tracker_cb = use_multi_tracking ? makeTrackerCallbacks() : PoseRefinerCallbacks{};

    struct TrackedInstance {
        int slot_id{0};
        ObjectPose pose;
    };
    std::vector<TrackedInstance> tracked_instances;
    bool any_slot_lost = false;

    // 0. Fast-Path Multi-Instance Temporal Tracking + Long-Range Point2Pose Occlusion Re-ID (~8 ms/slot)
    if (use_multi_tracking && !_multi_trackers.empty()) {
        tracked_instances.reserve(_multi_trackers.size());
        for (auto& slot : _multi_trackers) {
            if (!slot.tracker.isTrackingActive()) {
                // Attempt < 2.5 ms Point2Pose Re-ID before giving up on slot_id!
                ObjectPose reloc;
                std::vector<cv::Vec3f> reloc_fg;
                if (slot.tracker.hasOccludedMemory() &&
                    slot.tracker.tryRelocalizeFromMemory(rgb, depth_z16, intr, tracker_cb, reloc, reloc_fg)) {
                    slot.miss_frames = 0;
                    reloc.segmented_points = std::move(reloc_fg);
                    tracked_instances.push_back(TrackedInstance{slot.slot_id, std::move(reloc)});
                    continue;
                }
                ++slot.miss_frames;
                any_slot_lost = true;
                continue;
            }
            ObjectPose tracked;
            std::vector<cv::Vec3f> local_fg;
            const bool ok = slot.tracker.trackFrame(rgb, depth_z16, intr, tracker_cb, tracked, local_fg);
            if (ok && DetectionAcceptancePolicy::isAccepted(tracked, _real_bounding_diag_m, _is_floor_standing, true)) {
                slot.miss_frames = 0;
                tracked.segmented_points = std::move(local_fg);
                tracked_instances.push_back(TrackedInstance{slot.slot_id, std::move(tracked)});
            } else {
                ++slot.miss_frames;
                any_slot_lost = true;
            }
        }

        // Preserve slots with frozen Occlusion Re-ID memory up to 180 frames (~6s) to keep slot_id stable!
        _multi_trackers.erase(
            std::remove_if(_multi_trackers.begin(), _multi_trackers.end(),
                           [](const MultiTrackSlot& s) {
                               if (s.tracker.isTrackingActive()) return s.miss_frames > 2;
                               if (s.tracker.hasOccludedMemory()) return s.miss_frames > 180;
                               return true;
                           }),
            _multi_trackers.end());

        // 3D NMS giữa các slot đang track để tránh 2 tracker hội tụ vào cùng 1 vật vật lý
        if (tracked_instances.size() > 1) {
            std::sort(tracked_instances.begin(), tracked_instances.end(),
                      [](const TrackedInstance& a, const TrackedInstance& b) {
                          const double ra = static_cast<double>(a.pose.confidence) - 2.0 * std::max(0.0, a.pose.rmse_m - 0.015);
                          const double rb = static_cast<double>(b.pose.confidence) - 2.0 * std::max(0.0, b.pose.rmse_m - 0.015);
                          return ra > rb;
                      });
            const double track_nms_sep = std::max(0.045, 0.40 * _real_bounding_diag_m);
            std::vector<TrackedInstance> kept_tracks;
            std::vector<int> dropped_slot_ids;
            for (auto& ti : tracked_instances) {
                bool dup = false;
                for (const auto& kt : kept_tracks) {
                    if (cv::norm(ti.pose.t - kt.pose.t) < track_nms_sep) {
                        dup = true;
                        break;
                    }
                }
                if (!dup) {
                    kept_tracks.push_back(std::move(ti));
                } else {
                    dropped_slot_ids.push_back(ti.slot_id);
                }
            }
            tracked_instances = std::move(kept_tracks);
            if (!dropped_slot_ids.empty()) {
                _multi_trackers.erase(
                    std::remove_if(_multi_trackers.begin(), _multi_trackers.end(),
                                   [&](const MultiTrackSlot& s) {
                                       return std::find(dropped_slot_ids.begin(), dropped_slot_ids.end(), s.slot_id) != dropped_slot_ids.end();
                                   }),
                    _multi_trackers.end());
            }
        }

        // Fast return nếu tất cả slot đều ổn định và chưa tới chu kỳ Discovery định kỳ (% 24 frame)
        if (!tracked_instances.empty() && !any_slot_lost) {
            ++_multi_discovery_counter;
            if ((_multi_discovery_counter % 24) != 0) {
                size_t total_cl_pts = 0;
                std::vector<cv::Vec3f> combined_seg_pts;
                results.reserve(tracked_instances.size());
                for (size_t k = 0; k < tracked_instances.size(); ++k) {
                    ObjectPose p = std::move(tracked_instances[k].pose);
                    p.model_name = _model_name + " #" + std::to_string(k + 1);
                    total_cl_pts += p.segmented_points.size();
                    combined_seg_pts.insert(combined_seg_pts.end(),
                                            p.segmented_points.begin(),
                                            p.segmented_points.end());
                    results.push_back(std::move(p));
                }
                if (total_cl_pts > 0) {
                    _last_valid_depth_pts = static_cast<int>(total_cl_pts);
                    _last_sparse_depth_fallback = (_last_valid_depth_pts >= 20 && _last_valid_depth_pts < 250);
                    _last_segmented_points = std::move(combined_seg_pts);
                }
                auto t_end = std::chrono::steady_clock::now();
                _last_ai_latency_ms = 0.0;
                _last_total_latency_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();
                _last_solve_latency_ms = _last_total_latency_ms;
                return results;
            }
        }
    }

    struct DiscoveredInstance {
        ObjectPose pose;
        cv::Vec4d floor_plane{0.0, 0.0, 0.0, 0.0};
        bool floor_detected{false};
        cv::Mat fg_mask;
    };
    std::vector<DiscoveredInstance> discovered_instances;

    // Hàm kiểm tra kích thước 3D quantile (p05..p95) bất biến màu sắc
    auto passes3DQuantileSpanGate = [&](const std::vector<cv::Vec3f>& pts) -> bool {
        if (pts.size() < 25) return true; // Quá thưa -> để ICP & rescore kiểm tra
        std::vector<float> xs, ys, zs;
        xs.reserve(pts.size()); ys.reserve(pts.size()); zs.reserve(pts.size());
        for (const auto& p : pts) {
            if (std::isfinite(p[0]) && std::isfinite(p[1]) && std::isfinite(p[2]) && p[2] > 0.05f) {
                xs.push_back(p[0]); ys.push_back(p[1]); zs.push_back(p[2]);
            }
        }
        if (xs.size() < 25) return true;
        const size_t n = xs.size();
        const size_t i05 = static_cast<size_t>(0.05 * static_cast<double>(n - 1));
        const size_t i95 = static_cast<size_t>(0.95 * static_cast<double>(n - 1));
        auto qspan = [&](std::vector<float>& v) -> double {
            std::nth_element(v.begin(), v.begin() + i05, v.end());
            const float lo = v[i05];
            std::nth_element(v.begin() + i05, v.begin() + i95, v.end());
            const float hi = v[i95];
            return std::max(0.0, static_cast<double>(hi - lo));
        };
        const double sx = qspan(xs);
        const double sy = qspan(ys);
        const double sz = qspan(zs);
        const double obs_diag = std::sqrt(sx * sx + sy * sy + sz * sz);
        return (obs_diag >= 0.55 * _real_bounding_diag_m && obs_diag <= 1.40 * _real_bounding_diag_m);
    };

    // 1. Mask-Guided Multi-Instance Discovery (FastSAM + DINOv2 CAD-Template + Geometry-First Same-CAD Verification)
    // Không còn lọc cứng cùng màu CIE-Lab -> hỗ trợ nhận nhiều vật cùng CAD nhưng khác màu sắc!
    if (_mask_matcher.isReady() && !rgb.empty() && roi_hint.empty() && !_is_floor_standing) {
        const int req_k = std::max(_max_instances + 4, 6);
        auto mask_cands = _mask_matcher.match(rgb, depth_z16, intr, _real_bounding_diag_m, req_k);
        if (!mask_cands.empty() && mask_cands[0].score >= 0.46f) {
            ran_mask_multi = true;
            const float top_score = mask_cands[0].score;
            const float min_inst_score = std::max(0.46f, top_score - 0.20f);

            std::vector<cv::Mat> used_masks;
            used_masks.reserve(static_cast<size_t>(_max_instances + 2));

            for (size_t mi = 0; mi < mask_cands.size(); ++mi) {
                const auto& mc = mask_cands[mi];
                const float min_dino_sim = (mi == 0) ? 0.28f : 0.32f;
                if (mc.score < min_inst_score || mc.dino_sim < min_dino_sim) continue;
                const int mc_area = cv::countNonZero(mc.mask_u8);
                if (mc_area < 200) continue;

                // Nếu đang ở chu kỳ Periodic Discovery, bỏ qua mask đã nằm gọn trên 1 slot đang track ổn định
                if (!tracked_instances.empty()) {
                    const cv::Rect mc_rect = cv::boundingRect(mc.mask_u8);
                    bool covered_by_track = false;
                    for (const auto& ti : tracked_instances) {
                        const cv::Rect tr(
                            static_cast<int>(std::floor(ti.pose.bbox_2d.x)),
                            static_cast<int>(std::floor(ti.pose.bbox_2d.y)),
                            static_cast<int>(std::ceil(ti.pose.bbox_2d.width)),
                            static_cast<int>(std::ceil(ti.pose.bbox_2d.height)));
                        if (tr.area() <= 0) continue;
                        const cv::Rect inter_r = mc_rect & tr;
                        const float overlap_min = static_cast<float>(inter_r.area()) /
                                                  static_cast<float>(std::max(1, std::min(mc_rect.area(), tr.area())));
                        if (overlap_min > 0.65f) {
                            covered_by_track = true;
                            break;
                        }
                    }
                    if (covered_by_track) continue;
                }

                // Bỏ qua mask chồng lấn mạnh (v.d. mask gộp vật + đồ cạnh bên) lên 1 vật đã xét
                bool overlaps_used = false;
                for (const auto& um : used_masks) {
                    cv::Mat inter;
                    cv::bitwise_and(mc.mask_u8, um, inter);
                    const int inter_area = cv::countNonZero(inter);
                    const int min_area = std::max(1, std::min(mc_area, cv::countNonZero(um)));
                    if (static_cast<float>(inter_area) / static_cast<float>(min_area) > 0.60f) {
                        overlaps_used = true;
                        break;
                    }
                }
                if (overlaps_used) continue;
                used_masks.push_back(mc.mask_u8);

                cv::Mat inst_mask = mc.mask_u8.clone();
                expandMaskWithColorConnectedness(inst_mask, rgb);
                SegmentationResult inst_seg = _scene_segmenter.segment(depth_z16, intr, roi_hint, _num_obs_points, inst_mask);
                if (!inst_seg.valid) continue;

                // Tầng 2 Geometry-First: 3D Quantile Span Gate (loại vật sai kích thước trước khi chạy ONNX+RANSAC)
                if (mi > 0 && !passes3DQuantileSpanGate(inst_seg.dense_object_points)) continue;

                double ai_ms = 0.0;
                ObjectPose inst_pose = estimateSingleCluster(inst_seg.object_points,
                                                             inst_seg.dense_object_points,
                                                             inst_seg.floor_plane,
                                                             inst_seg.floor_detected,
                                                             inst_seg.floor_pitch_deg,
                                                             rgb, intr, depth_z16.cols, depth_z16.rows, &ai_ms, depth_z16);
                total_ai_ms += ai_ms;
                if (!inst_pose.valid) continue;

                const double eta_depth = computeProjectedDepthCoverage(
                    inst_pose.R, inst_pose.t, _mesh_pts, _mesh_normals, depth_z16,
                    sil_fx, sil_fy, sil_cx, sil_cy, d_scale_est, _real_bounding_diag_m);
                const bool clean_depth_mode = (eta_depth >= 0.65);

                ObjectPose strict_pose = inst_pose;
                bool passed_unclipped = rescorePoseUnclipped(
                    strict_pose, inst_seg.foreground_points, depth_z16, intr, depth_z16.cols, depth_z16.rows, true);

                if (!clean_depth_mode && !rgb.empty()) {
                    double z_fg_est = -1.0;
                    if (inst_seg.dense_object_points.size() >= 20) {
                        std::vector<double> zs_fg;
                        zs_fg.reserve(inst_seg.dense_object_points.size());
                        for (const auto& p : inst_seg.dense_object_points) {
                            if (p[2] > 0.05f) zs_fg.push_back(p[2]);
                        }
                        if (zs_fg.size() >= 20) {
                            std::nth_element(zs_fg.begin(), zs_fg.begin() + zs_fg.size() / 2, zs_fg.end());
                            z_fg_est = zs_fg[zs_fg.size() / 2];
                        }
                    }
                    const RgbEdgeMaps inst_dt = buildRgbCannyDistanceTransform(
                        rgb, inst_mask, true, depth_z16, d_scale_est, z_fg_est, _real_bounding_diag_m);
                    if (!inst_dt.empty()) {
                        const double sil_before = computeRgbSilhouetteChamferCost(
                            inst_pose.R, inst_pose.t, _mesh_pts, _mesh_normals, inst_dt, sil_fx, sil_fy, sil_cx, sil_cy, true);
                        ObjectPose sil_cand = inst_pose;
                        cv::Vec3d c_fg(0.0, 0.0, 0.0);
                        for (const auto& p : inst_seg.dense_object_points) c_fg += cv::Vec3d(p);
                        if (!inst_seg.dense_object_points.empty()) {
                            c_fg *= (1.0 / static_cast<double>(inst_seg.dense_object_points.size()));
                        }
                        const double max_ws_z = std::clamp(_real_bounding_diag_m * 4.2 + 0.35, 1.00, 2.50);
                        const double sil_after = refineTranslationOnRgbSilhouette(
                            sil_cand.R, sil_cand.t, c_fg, _cad_min, _cad_max, inst_seg.floor_plane, inst_seg.floor_detected,
                            _mesh_pts, _mesh_normals, inst_dt, depth_z16, sil_fx, sil_fy, sil_cx, sil_cy, max_ws_z);
                        if (isInTargetWorkspace(sil_cand.t) && sil_after + 0.15 < sil_before) {
                            sil_cand.t_glass = sil_cand.t;
                            const cv::Vec3d eu = rotationMatrixToEulerDeg(sil_cand.R, false);
                            sil_cand.roll_deg = eu[0];
                            sil_cand.pitch_deg = eu[1];
                            sil_cand.yaw_deg = eu[2];
                            sil_cand.bbox_2d = projectCadBoundingBox(sil_cand.R, sil_cand.t, intr, depth_z16.cols, depth_z16.rows, &sil_cand.corners_2d);
                            ObjectPose strict_sil = sil_cand;
                            const bool sil_ok = rescorePoseUnclipped(
                                strict_sil, inst_seg.foreground_points, depth_z16, intr, depth_z16.cols, depth_z16.rows, true);
                            if (sil_ok && (!passed_unclipped ||
                                (strict_sil.rmse_m <= std::max(0.015, strict_pose.rmse_m + 0.004) &&
                                 strict_sil.confidence >= strict_pose.confidence - 0.02f))) {
                                strict_pose = std::move(strict_sil);
                                passed_unclipped = true;
                            }
                        }
                    }
                }

                // Tầng 3 Geometry-First: Kiểm định khớp hình học 3D chặt + Free-Space Gate
                const double max_multi_rmse = std::max(0.010, 0.055 * _real_bounding_diag_m);
                const bool geom_verified = (mi == 0) ||
                    (strict_pose.rmse_m <= max_multi_rmse &&
                     computePoseFreeSpaceViolation(depth_z16, strict_pose, intr) <= 0.18);

                if (passed_unclipped && geom_verified &&
                    DetectionAcceptancePolicy::isAccepted(strict_pose, _real_bounding_diag_m, _is_floor_standing)) {
                    discovered_instances.push_back(DiscoveredInstance{
                        std::move(strict_pose), inst_seg.floor_plane, inst_seg.floor_detected, inst_mask});
                }
                if (static_cast<int>(used_masks.size()) >= std::max(_max_instances + 2, 6)) break;
            }
        }
    }

    // 2. Fallback phân đoạn 3D toàn cảnh khi không có FastSAM/DINOv2 hoặc không tìm thấy vật nào (kể cả đang track)
    if ((!ran_mask_multi || discovered_instances.empty()) && tracked_instances.empty()) {
        SegmentationResult seg_res = _scene_segmenter.segment(depth_z16, intr, roi_hint, _num_obs_points);
        _last_valid_depth_pts = static_cast<int>(seg_res.dense_object_points.size());
        _last_floor_locked = (_is_floor_standing && seg_res.floor_detected);
        _last_floor_pitch_deg = seg_res.floor_pitch_deg;
        _last_sparse_depth_fallback = (_last_valid_depth_pts >= 20 && _last_valid_depth_pts < 250);
        _last_segmented_points = seg_res.dense_object_points;

        if (!seg_res.valid) {
            auto t_end = std::chrono::steady_clock::now();
            _last_total_latency_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();
            _last_solve_latency_ms = _last_total_latency_ms;
            return results;
        }

        if (_is_floor_standing || seg_res.multi_clusters.size() <= 1) {
            ObjectPose single = estimateSingleCluster(seg_res.object_points,
                                                      seg_res.dense_object_points,
                                                      seg_res.floor_plane,
                                                      seg_res.floor_detected,
                                                      seg_res.floor_pitch_deg,
                                                      rgb, intr, depth_z16.cols, depth_z16.rows, &total_ai_ms, depth_z16);
            if (single.valid) {
                if (!_is_floor_standing &&
                    seg_res.foreground_points.size() > static_cast<size_t>(single.valid_depth_pts * 1.18)) {
                    rescorePoseUnclipped(single, seg_res.foreground_points, depth_z16, intr, depth_z16.cols, depth_z16.rows, false);
                }
                if (DetectionAcceptancePolicy::isAccepted(single, _real_bounding_diag_m, _is_floor_standing)) {
                    discovered_instances.push_back(DiscoveredInstance{
                        std::move(single), seg_res.floor_plane, seg_res.floor_detected, cv::Mat()});
                }
            }
        } else {
            const RgbEdgeMaps dt_canny = (!_is_floor_standing && !rgb.empty()) ? buildRgbCannyDistanceTransform(rgb) : RgbEdgeMaps{};
            const size_t n_try = std::min<size_t>(seg_res.multi_clusters.size(), 12);
            for (size_t i = 0; i < n_try; ++i) {
                const auto& cl = seg_res.multi_clusters[i];
                if (cl.points.size() < 20) continue;
                const std::vector<cv::Vec3f>& dense_cl = cl.dense_points.empty() ? cl.points : cl.dense_points;

                double ai_ms = 0.0;
                ObjectPose inst_pose = estimateSingleCluster(cl.points,
                                                             dense_cl,
                                                             seg_res.floor_plane,
                                                             false,
                                                             seg_res.floor_pitch_deg,
                                                             rgb, intr, depth_z16.cols, depth_z16.rows, &ai_ms, depth_z16);
                total_ai_ms += ai_ms;
                if (!inst_pose.valid) continue;

                const double eta_depth = computeProjectedDepthCoverage(
                    inst_pose.R, inst_pose.t, _mesh_pts, _mesh_normals, depth_z16,
                    sil_fx, sil_fy, sil_cx, sil_cy, d_scale_est, _real_bounding_diag_m);
                const bool clean_depth_mode = (eta_depth >= 0.65);

                ObjectPose strict_pose = inst_pose;
                bool passed_unclipped = rescorePoseUnclipped(
                    strict_pose, seg_res.foreground_points, depth_z16, intr, depth_z16.cols, depth_z16.rows, true);

                double sil_cost = 0.0;
                double z_hole_frac = 0.0;
                ObjectPose sil_cand = inst_pose;
                if (!clean_depth_mode && !dt_canny.empty()) {
                    const double sil_before = computeRgbSilhouetteChamferCost(
                        inst_pose.R, inst_pose.t, _mesh_pts, _mesh_normals, dt_canny, sil_fx, sil_fy, sil_cx, sil_cy, true);
                    const double max_ws_z = std::clamp(_real_bounding_diag_m * 4.2 + 0.35, 1.00, 2.50);
                    sil_cost = refineTranslationOnRgbSilhouette(
                        sil_cand.R, sil_cand.t, cv::Vec3d(cl.centroid), _cad_min, _cad_max, seg_res.floor_plane, seg_res.floor_detected,
                        _mesh_pts, _mesh_normals, dt_canny, depth_z16, sil_fx, sil_fy, sil_cx, sil_cy, max_ws_z);
                    if (isInTargetWorkspace(sil_cand.t)) {
                        sil_cand.t_glass = sil_cand.t;
                        const cv::Vec3d euler = rotationMatrixToEulerDeg(sil_cand.R, false);
                        sil_cand.roll_deg = euler[0];
                        sil_cand.pitch_deg = euler[1];
                        sil_cand.yaw_deg = euler[2];
                        sil_cand.bbox_2d = projectCadBoundingBox(sil_cand.R, sil_cand.t, intr, depth_z16.cols, depth_z16.rows, &sil_cand.corners_2d);
                        z_hole_frac = computeProjectedZeroDepthFraction(
                            sil_cand.R, sil_cand.t, _cad_min, _cad_max, depth_z16, sil_fx, sil_fy, sil_cx, sil_cy);
                        if (sil_cost < sil_before) {
                            ObjectPose strict_sil = sil_cand;
                            const bool sil_ok = (sil_cost <= 9.5) &&
                                rescorePoseUnclipped(strict_sil, seg_res.foreground_points, depth_z16, intr, depth_z16.cols, depth_z16.rows, true);
                            if (sil_ok && (!passed_unclipped ||
                                (strict_sil.rmse_m <= std::max(0.015, strict_pose.rmse_m + 0.004) &&
                                 strict_sil.confidence >= strict_pose.confidence - 0.02f))) {
                                strict_pose = std::move(strict_sil);
                                passed_unclipped = true;
                            }
                        }
                    }
                }

                const double sil_shift = cv::norm(sil_cand.t - inst_pose.t);
                const bool strong_rgb_sil = (!passed_unclipped && !clean_depth_mode && !dt_canny.empty() &&
                                             sil_cost <= 5.5 && z_hole_frac >= 0.35 &&
                                             sil_shift <= std::max(0.035, 0.45 * _real_bounding_diag_m) &&
                                             inst_pose.inliers_count >= 12 && inst_pose.rmse_m <= 0.016);
                if (passed_unclipped || strong_rgb_sil) {
                    if (passed_unclipped && !clean_depth_mode && !dt_canny.empty() && sil_cost <= 6.2) {
                        strict_pose.confidence = std::clamp(strict_pose.confidence + 0.12f, 0.05f, 0.99f);
                    } else if (!passed_unclipped && strong_rgb_sil) {
                        strict_pose = sil_cand;
                        strict_pose.rgb_sil_strong = true;
                        if (strict_pose.method == "pca_fallback_seed") {
                            strict_pose.method = "rgb_sil_refined";
                        }
                        strict_pose.confidence = std::clamp(strict_pose.confidence + 0.18f, 0.05f, 0.99f);
                    }
                    if (DetectionAcceptancePolicy::isAccepted(strict_pose, _real_bounding_diag_m, _is_floor_standing)) {
                        discovered_instances.push_back(DiscoveredInstance{
                            std::move(strict_pose), seg_res.floor_plane, seg_res.floor_detected, cv::Mat()});
                    }
                }
            }
        }
    }

    // 3. Đăng ký / cập nhật _multi_trackers từ các vật vừa Discovery và hợp nhất với các vật đang Track
    if (use_multi_tracking && !discovered_instances.empty()) {
        const double assoc_dist = std::max(0.06, 0.55 * _real_bounding_diag_m);
        for (auto& d : discovered_instances) {
            int best_idx = -1;
            double best_dist = assoc_dist;
            for (size_t si = 0; si < _multi_trackers.size(); ++si) {
                if (!_multi_trackers[si].tracker.currentPose().valid) continue;
                const double dist = cv::norm(d.pose.t - _multi_trackers[si].tracker.currentPose().t);
                if (dist < best_dist) {
                    best_dist = dist;
                    best_idx = static_cast<int>(si);
                }
            }
            if (best_idx >= 0) {
                auto& slot = _multi_trackers[best_idx];
                slot.tracker.updateFromGlobal(d.pose, rgb, d.floor_plane, d.floor_detected, intr, tracker_cb, d.fg_mask, depth_z16);
                slot.miss_frames = 0;
            } else if (static_cast<int>(_multi_trackers.size()) < _max_instances) {
                MultiTrackSlot ns;
                ns.slot_id = _next_multi_slot_id++;
                ns.tracker.configure(_real_bounding_diag_m, _cad_min, _cad_max, _is_floor_standing, _tracker_symmetry_matrices);
                ns.tracker.setEnabled(true);
                ns.tracker.updateFromGlobal(d.pose, rgb, d.floor_plane, d.floor_detected, intr, tracker_cb, d.fg_mask, depth_z16);
                // Khóa nhanh sau 1 frame Discovery chất lượng cao (>= 0.62) để frame tiếp theo chạy ngay Fast-Path (< 10ms)
                if (d.pose.confidence >= 0.62f && !ns.tracker.isTrackingActive()) {
                    ns.tracker.updateFromGlobal(d.pose, rgb, d.floor_plane, d.floor_detected, intr, tracker_cb, d.fg_mask, depth_z16);
                }
                _multi_trackers.push_back(std::move(ns));
            }
        }
    }

    results.reserve(tracked_instances.size() + discovered_instances.size());
    for (auto& ti : tracked_instances) {
        results.push_back(std::move(ti.pose));
    }
    for (auto& d : discovered_instances) {
        results.push_back(std::move(d.pose));
    }

    if (!results.empty()) {
        std::sort(results.begin(), results.end(), [](const ObjectPose& a, const ObjectPose& b) {
            const double ra = static_cast<double>(a.confidence) - 2.0 * std::max(0.0, a.rmse_m - 0.015);
            const double rb = static_cast<double>(b.confidence) - 2.0 * std::max(0.0, b.rmse_m - 0.015);
            return ra > rb;
        });

        // 3D NMS to merge duplicate proposals on the same physical object instance
        const double nms_min_sep = std::max(0.045, 0.38 * _real_bounding_diag_m);
        std::vector<ObjectPose> nms_kept;
        nms_kept.reserve(results.size());
        for (auto& cand : results) {
            bool dup = false;
            for (const auto& kept : nms_kept) {
                if (cv::norm(cand.t - kept.t) < nms_min_sep) {
                    dup = true;
                    break;
                }
            }
            if (!dup) {
                nms_kept.push_back(std::move(cand));
            }
        }
        results = std::move(nms_kept);

        const float best_conf = results.front().confidence;
        if (best_conf >= 0.45f) {
            const float min_keep_conf = std::max(0.35f, 0.78f * best_conf);
            results.erase(std::remove_if(results.begin() + 1, results.end(),
                                         [min_keep_conf](const ObjectPose& p) { return p.confidence < min_keep_conf; }),
                          results.end());
        }
        if (static_cast<int>(results.size()) > _max_instances) {
            results.resize(static_cast<size_t>(_max_instances));
        }
        size_t total_cl_pts = 0;
        std::vector<cv::Vec3f> combined_seg_pts;
        for (size_t k = 0; k < results.size(); ++k) {
            results[k].model_name = _model_name + " #" + std::to_string(k + 1);
            total_cl_pts += results[k].segmented_points.size();
            combined_seg_pts.insert(combined_seg_pts.end(),
                                    results[k].segmented_points.begin(),
                                    results[k].segmented_points.end());
        }
        if (total_cl_pts > 0) {
            _last_valid_depth_pts = static_cast<int>(total_cl_pts);
            _last_sparse_depth_fallback = (_last_valid_depth_pts >= 20 && _last_valid_depth_pts < 250);
            _last_segmented_points = std::move(combined_seg_pts);
        }
    }

    auto t_end = std::chrono::steady_clock::now();
    _last_ai_latency_ms = total_ai_ms;
    _last_total_latency_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();
    _last_solve_latency_ms = std::max(0.0, _last_total_latency_ms - _last_ai_latency_ms);
    return results;
}

float UniversalPoseEstimator::computeMaskSilhouetteIoU(const ObjectPose& pose,
                                                       const cv::Mat& fg_mask_2d,
                                                       const CameraIntrinsics& intr) const
{
    if (!pose.valid || fg_mask_2d.empty() || fg_mask_2d.type() != CV_8UC1 || _mesh_pts.empty()) {
        return -1.0f;
    }
    const int w = fg_mask_2d.cols;
    const int h = fg_mask_2d.rows;
    const double fx = (intr.fx > 100.0) ? intr.fx : 608.215;
    const double fy = (intr.fy > 100.0) ? intr.fy : 608.128;
    const double cx = (intr.ppx > 10.0) ? intr.ppx : ((intr.cx > 10.0) ? intr.cx : 0.5 * w);
    const double cy = (intr.ppy > 10.0) ? intr.ppy : ((intr.cy > 10.0) ? intr.cy : 0.5 * h);

    cv::Mat pred_mask = cv::Mat::zeros(h, w, CV_8UC1);
    const size_t step = std::max<size_t>(1, _mesh_pts.size() / 4000);
    for (size_t i = 0; i < _mesh_pts.size(); i += step) {
        const cv::Vec3d p = pose.R * cv::Vec3d(_mesh_pts[i]) + pose.t;
        if (p[2] <= 0.10) continue;
        const int u = static_cast<int>(std::round(fx * p[0] / p[2] + cx));
        const int v = static_cast<int>(std::round(fy * p[1] / p[2] + cy));
        if (u >= 0 && u < w && v >= 0 && v < h) {
            cv::circle(pred_mask, cv::Point(u, v), 2, cv::Scalar(255), -1);
        }
    }
    cv::morphologyEx(pred_mask, pred_mask, cv::MORPH_CLOSE,
                     cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(7, 7)));

    cv::Mat inter, uni;
    cv::bitwise_and(pred_mask, fg_mask_2d, inter);
    cv::bitwise_or(pred_mask, fg_mask_2d, uni);
    const int n_inter = cv::countNonZero(inter);
    const int n_uni = cv::countNonZero(uni);
    return (n_uni > 0) ? (static_cast<float>(n_inter) / static_cast<float>(n_uni)) : 0.0f;
}

cv::Rect2f UniversalPoseEstimator::projectCadBoundingBox(const cv::Matx33d& R,
                                                         const cv::Vec3d& t,
                                                         const CameraIntrinsics& intr,
                                                         int img_w,
                                                         int img_h,
                                                         std::vector<cv::Point2f>* out_corners) const
{
    const double fx = (intr.fx > 100.0) ? intr.fx : 608.215;
    const double fy = (intr.fy > 100.0) ? intr.fy : 608.128;
    const double cx = (intr.ppx > 10.0) ? intr.ppx : ((intr.cx > 10.0) ? intr.cx : 0.5 * img_w);
    const double cy = (intr.ppy > 10.0) ? intr.ppy : ((intr.cy > 10.0) ? intr.cy : 0.5 * img_h);

    const double x0 = _cad_min[0], x1 = _cad_max[0];
    const double y0 = _cad_min[1], y1 = _cad_max[1];
    const double z0 = _cad_min[2], z1 = _cad_max[2];

    const cv::Vec3d corners_3d[8] = {
        {x0, y0, z0}, {x1, y0, z0}, {x1, y1, z0}, {x0, y1, z0},
        {x0, y0, z1}, {x1, y0, z1}, {x1, y1, z1}, {x0, y1, z1}
    };

    float min_u = 1e9f, min_v = 1e9f, max_u = -1e9f, max_v = -1e9f;
    if (out_corners) out_corners->clear();

    for (int i = 0; i < 8; ++i) {
        cv::Vec3d p = R * corners_3d[i] + t;
        double z = std::max(0.05, p[2]);
        float u = static_cast<float>(fx * p[0] / z + cx);
        float v = static_cast<float>(fy * p[1] / z + cy);
        if (out_corners) out_corners->emplace_back(u, v);
        min_u = std::min(min_u, u); max_u = std::max(max_u, u);
        min_v = std::min(min_v, v); max_v = std::max(max_v, v);
    }
    // Khung 2D ôm khít hình chiếu bề mặt thật (_mesh_pts) thay vì 8 đỉnh OBB:
    // OBB 3D vẫn giữ kích thước CAD (corners_2d), nhưng bbox_2d co lại đúng phần thân thấy được
    // (vd quai cốc xoay ra sau => bề ngang 2D thu hẹp về thân trụ).
    if (_mesh_pts.size() >= 32) {
        float mu0 = 1e9f, mv0 = 1e9f, mu1 = -1e9f, mv1 = -1e9f;
        const size_t step = std::max<size_t>(1, _mesh_pts.size() / 1500);
        int cnt = 0;
        for (size_t i = 0; i < _mesh_pts.size(); i += step) {
            const cv::Vec3d p = R * cv::Vec3d(_mesh_pts[i]) + t;
            if (p[2] <= 0.05) continue;
            const float u = static_cast<float>(fx * p[0] / p[2] + cx);
            const float v = static_cast<float>(fy * p[1] / p[2] + cy);
            mu0 = std::min(mu0, u); mu1 = std::max(mu1, u);
            mv0 = std::min(mv0, v); mv1 = std::max(mv1, v);
            ++cnt;
        }
        if (cnt >= 16 && mu1 > mu0 && mv1 > mv0) {
            return cv::Rect2f(mu0, mv0, mu1 - mu0, mv1 - mv0);
        }
    }
    return cv::Rect2f(min_u, min_v, max_u - min_u, max_v - min_v);
}

void UniversalPoseEstimator::drawOverlay(cv::Mat& img,
                                         const ObjectPose& pose,
                                         const CameraIntrinsics& intr) const
{
    if (img.empty() || !pose.valid) return;

    const double fx = (intr.fx > 100.0) ? intr.fx : 608.215;
    const double fy = (intr.fy > 100.0) ? intr.fy : 608.128;
    const double cx = (intr.ppx > 10.0) ? intr.ppx : ((intr.cx > 10.0) ? intr.cx : (0.5 * img.cols));
    const double cy = (intr.ppy > 10.0) ? intr.ppy : ((intr.cy > 10.0) ? intr.cy : (0.5 * img.rows));

    auto proj_f = [&](double x, double y, double z) -> cv::Point2f {
        cv::Vec3d p = pose.R * cv::Vec3d(x, y, z) + pose.t;
        double pz = std::max(0.05, p[2]);
        return cv::Point2f(static_cast<float>(fx * p[0] / pz + cx),
                           static_cast<float>(fy * p[1] / pz + cy));
    };
    auto to_pt = [](const cv::Point2f& p) -> cv::Point {
        return cv::Point(static_cast<int>(std::round(p.x)), static_cast<int>(std::round(p.y)));
    };

    const cv::Scalar CYAN(255, 229, 0), GREEN(50, 235, 50), YELLOW(0, 235, 255), RED(40, 40, 255), BLUE(255, 120, 30), WHITE(245, 245, 245);

    // 1. Project ONLY front-facing / silhouette 3D CAD feature/crease wireframe edges (no back-face clutter!)
    for (const auto& e : _cad_feature_edges) {
        const cv::Vec3d pm = pose.R * (0.5 * (cv::Vec3d(e.p0) + cv::Vec3d(e.p1))) + pose.t;
        if (pm[2] <= 0.08) continue;
        const double pm_len = std::max(1e-6, cv::norm(pm));
        const cv::Vec3d n0_c = pose.R * cv::Vec3d(e.n0);
        const cv::Vec3d n1_c = pose.R * cv::Vec3d(e.n1);
        const bool front0 = (n0_c.dot(pm) <= 0.12 * pm_len);
        const bool front1 = (n1_c.dot(pm) <= 0.12 * pm_len);
        if (!front0 && !front1) continue; // Hidden back-face edge
        cv::Point2f a = proj_f(e.p0[0], e.p0[1], e.p0[2]);
        cv::Point2f b = proj_f(e.p1[0], e.p1[1], e.p1[2]);
        cv::line(img, to_pt(a), to_pt(b), CYAN, 1, cv::LINE_AA);
    }

    // 1b. Draw floor-standing foot contact ellipses from ONNX _cad_foot_centers (no hardcoded insets)
    if (_is_floor_standing && !_cad_foot_centers.empty()) {
        for (const auto& fc : _cad_foot_centers) {
            const cv::Vec3d p_cam = pose.R * cv::Vec3d(fc[0], fc[1], fc[2]) + pose.t;
            if (p_cam[2] <= 0.10) continue;
            const cv::Point2f bp = proj_f(fc[0], fc[1], fc[2]);
            const int rx = std::clamp(static_cast<int>(std::round(0.020 * fx / p_cam[2])), 5, 18);
            const int ry = std::max(3, rx * 2 / 5);
            cv::ellipse(img, to_pt(bp), cv::Size(rx, ry), 0, 0, 360, GREEN, 1, cv::LINE_AA);
        }
    }

    // 2. Draw 8-corner 3D Oriented Bounding Box
    std::vector<cv::Point2f> c2d = pose.corners_2d;
    if (c2d.size() != 8) {
        projectCadBoundingBox(pose.R, pose.t, intr, img.cols, img.rows, &c2d);
    }
    if (c2d.size() == 8) {
        const int box_thick = (pose.bbox_2d.width > 0.0f && pose.bbox_2d.width < 120.0f) ? 1 : 2;
        for (int i = 0; i < 4; ++i) {
            cv::line(img, to_pt(c2d[i]), to_pt(c2d[(i + 1) % 4]), GREEN, box_thick, cv::LINE_AA);
            cv::line(img, to_pt(c2d[i + 4]), to_pt(c2d[((i + 1) % 4) + 4]), CYAN, box_thick, cv::LINE_AA);
            cv::line(img, to_pt(c2d[i]), to_pt(c2d[i + 4]), YELLOW, box_thick, cv::LINE_AA);
        }
    }

    // 3. Scale-adaptive 3D Coordinate Axes at geometric center
    const cv::Vec3d org = _is_floor_standing ? cv::Vec3d(0, 0, 0) : (0.5 * (_cad_min + _cad_max));
    const double axis_len = std::clamp(_real_bounding_diag_m * 0.22, 0.03, 0.14);
    cv::Point2f p_c = proj_f(org[0], org[1], org[2]);
    cv::Point2f p_x = proj_f(org[0] + axis_len, org[1], org[2]);
    cv::Point2f p_y = proj_f(org[0], org[1] + axis_len, org[2]);
    cv::Point2f p_z = proj_f(org[0], org[1], org[2] + axis_len);
    cv::arrowedLine(img, to_pt(p_c), to_pt(p_x), RED, 2, cv::LINE_AA, 0, 0.22);
    cv::arrowedLine(img, to_pt(p_c), to_pt(p_y), GREEN, 2, cv::LINE_AA, 0, 0.22);
    cv::arrowedLine(img, to_pt(p_c), to_pt(p_z), BLUE, 2, cv::LINE_AA, 0, 0.22);

    // 4. Universal Object Telemetry Label
    std::ostringstream oss;
    oss << "[" << pose.model_name << "] Z:" << std::fixed << std::setprecision(2) << pose.t[2]
        << "m | Yaw:" << std::setprecision(1) << pose.yaw_deg << " deg";
    cv::Point lbl_pt = (c2d.size() == 8) ? to_pt(c2d[4]) : to_pt(p_c);
    lbl_pt.x = std::clamp(lbl_pt.x, 10, std::max(10, img.cols - 260));
    lbl_pt.y = std::clamp(lbl_pt.y - 10, 24, std::max(24, img.rows - 10));
    cv::putText(img, oss.str(), lbl_pt, cv::FONT_HERSHEY_SIMPLEX, 0.48, WHITE, 1, cv::LINE_AA);
}

void UniversalPoseEstimator::drawMultiOverlay(cv::Mat& img,
                                              const std::vector<ObjectPose>& poses,
                                              const CameraIntrinsics& intr) const
{
    for (const auto& p : poses) {
        drawOverlay(img, p, intr);
    }
}

void UniversalPoseEstimator::transformPoseCameraFrame(ObjectPose& pose,
                                                      const cv::Matx33d& target_from_source_R,
                                                      const cv::Vec3d& target_from_source_t,
                                                      const CameraIntrinsics& target_intr,
                                                      int target_width,
                                                      int target_height) const
{
    pose.R = target_from_source_R * pose.R;
    pose.t = target_from_source_R * pose.t + target_from_source_t;
    pose.t_glass = pose.t;
    const bool fold_c2 = (_is_floor_standing && _symmetry_code >= 1);
    cv::Vec3d euler = rotationMatrixToEulerDeg(pose.R, fold_c2);
    pose.roll_deg = euler[0];
    pose.pitch_deg = euler[1];
    pose.yaw_deg = euler[2];
    pose.bbox_2d = projectCadBoundingBox(pose.R, pose.t, target_intr,
                                         target_width, target_height, &pose.corners_2d);
}

cv::Vec3d UniversalPoseEstimator::rotationMatrixToEulerDeg(const cv::Matx33d& R, bool fold_c2_yaw)
{
    cv::Vec3d v_rail(R(0, 1), R(1, 1), R(2, 1));
    cv::Vec3d v_up(R(0, 2), R(1, 2), R(2, 2));
    double roll = std::asin(std::clamp(v_up[0], -1.0, 1.0)) * 180.0 / kPi;
    double pitch = std::asin(std::clamp(v_up[2], -1.0, 1.0)) * 180.0 / kPi;
    double yaw = std::atan2(v_rail[2], -v_rail[0]) * 180.0 / kPi;
    if (fold_c2_yaw) {
        while (yaw > 90.0) yaw -= 180.0;
        while (yaw < -90.0) yaw += 180.0;
    }
    return cv::Vec3d(roll, pitch, yaw);
}

bool UniversalPoseEstimator::configureSyntheticCad(const std::string& model_name,
                                                   const std::vector<cv::Vec3f>& mesh_pts,
                                                   const std::vector<cv::Vec3f>& mesh_normals,
                                                   const std::vector<cv::Vec3f>& cad_centroids,
                                                   const std::vector<float>& cad_descriptors,
                                                   size_t desc_dim,
                                                   int symmetry_code,
                                                   bool is_floor_standing)
{
    if (mesh_pts.size() < 16 || mesh_normals.size() != mesh_pts.size() ||
        cad_centroids.size() < 8 || desc_dim == 0 ||
        cad_descriptors.size() != cad_centroids.size() * desc_dim) {
        return false;
    }
    _model_name = model_name;
    _mesh_pts = mesh_pts;
    _mesh_normals = mesh_normals;
    _cad_centroids = cad_centroids;
    _cad_descriptors = cad_descriptors;
    _desc_dim = desc_dim;
    _num_cad_samples = cad_centroids.size();
    _num_obs_points = 1024;
    _symmetry_code = symmetry_code;
    _is_floor_standing = is_floor_standing;
    _topology_type = is_floor_standing ? "FLOOR_STANDING" : "COMPLEX_SOLID";
    _has_surface_colors = false;
    _mesh_colors_rgb.clear();
    _cad_feature_edges.clear();
    _protrusion_indices.clear();

    cv::Vec3d mn(1e9, 1e9, 1e9), mx(-1e9, -1e9, -1e9);
    for (const auto& p : _mesh_pts) {
        for (int k = 0; k < 3; ++k) {
            mn[k] = std::min(mn[k], static_cast<double>(p[k]));
            mx[k] = std::max(mx[k], static_cast<double>(p[k]));
        }
    }
    _cad_min = mn;
    _cad_max = mx;
    _half_w = 0.5 * (mx[0] - mn[0]);
    _half_l = 0.5 * (mx[1] - mn[1]);
    _bot_z = mn[2];
    _top_z = mx[2];
    _real_bounding_diag_m = std::max(0.05, cv::norm(_cad_max - _cad_min));

    _tracker_symmetry_matrices.clear();
    _tracker_symmetry_matrices.push_back(cv::Matx33d::eye());
    if (_symmetry_code >= 1) {
        _tracker_symmetry_matrices.push_back(cv::Matx33d(-1, 0, 0, 0, -1, 0, 0, 0, 1));
    }
    detectSo2RotationalSymmetry();
    _tracker.configure(_real_bounding_diag_m, _cad_min, _cad_max, _is_floor_standing, _tracker_symmetry_matrices);
    _initialized = true;
    return true;
}

ObjectPose UniversalPoseEstimator::estimateFromDescriptors(const std::vector<cv::Vec3f>& obs_pts,
                                                           const std::vector<float>& obs_desc,
                                                           const cv::Mat& depth_z16,
                                                           const CameraIntrinsics& intr,
                                                           bool run_icp,
                                                           const cv::Vec4d& floor_plane,
                                                           bool has_floor) const
{
    ObjectPose pose;
    if (!_initialized || obs_pts.size() < 16) return pose;

    pose = solveRansacKabsch(obs_pts, obs_desc, floor_plane, has_floor);
    if (!pose.valid) return pose;

    const float saved_uniq = pose.corr_uniqueness_ratio;
    const float saved_margin = pose.corr_mean_margin;
    const int w = (!depth_z16.empty()) ? depth_z16.cols : intr.width;
    const int h = (!depth_z16.empty()) ? depth_z16.rows : intr.height;

    if (run_icp) {
        refineMultiScaleMeshICP(obs_pts, pose, intr, depth_z16, &floor_plane, has_floor);
    }
    if (!depth_z16.empty() && depth_z16.type() == CV_16UC1 && w > 0 && h > 0) {
        pose.bbox_2d = projectCadBoundingBox(pose.R, pose.t, intr, w, h, &pose.corners_2d);
        if (run_icp) {
            rescorePoseUnclipped(pose, obs_pts, depth_z16, intr, w, h, false);
        }
    }
    pose.corr_uniqueness_ratio = saved_uniq;
    pose.corr_mean_margin = saved_margin;
    pose.valid_depth_pts = static_cast<int>(obs_pts.size());
    return pose;
}

} // namespace tmcad
