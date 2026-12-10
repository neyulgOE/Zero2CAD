#include "z2c/engine/SmartKeyframeCollector.h"

#include <opencv2/features2d.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <numeric>
#include <queue>
#include <sstream>

namespace fs = std::filesystem;

namespace z2c {

namespace {

inline cv::Vec3d safeNormalize(const cv::Vec3d& v, const cv::Vec3d& fallback) {
    const double n = cv::norm(v);
    return (n > 1e-9) ? (v / n) : fallback;
}

bool solveKabsch3D(const std::vector<cv::Vec3d>& src,
                   const std::vector<cv::Vec3d>& dst,
                   cv::Matx33d& out_R,
                   cv::Vec3d& out_t) {
    if (src.size() < 3 || src.size() != dst.size()) return false;
    cv::Vec3d mu_s(0.0, 0.0, 0.0), mu_d(0.0, 0.0, 0.0);
    for (size_t i = 0; i < src.size(); ++i) {
        mu_s += src[i];
        mu_d += dst[i];
    }
    const double inv_n = 1.0 / static_cast<double>(src.size());
    mu_s *= inv_n;
    mu_d *= inv_n;

    cv::Mat H = cv::Mat::zeros(3, 3, CV_64F);
    for (size_t i = 0; i < src.size(); ++i) {
        const cv::Vec3d ps = src[i] - mu_s;
        const cv::Vec3d pd = dst[i] - mu_d;
        for (int r = 0; r < 3; ++r) {
            for (int c = 0; c < 3; ++c) {
                H.at<double>(r, c) += pd[r] * ps[c];
            }
        }
    }
    cv::Mat U, S, Vt;
    cv::SVDecomp(H, S, U, Vt);
    cv::Mat R = U * Vt;
    if (cv::determinant(R) < 0.0) {
        U.col(2) *= -1.0;
        R = U * Vt;
    }
    out_R = cv::Matx33d(reinterpret_cast<const double*>(R.ptr<double>(0)));
    out_t = mu_d - out_R * mu_s;
    return true;
}

double computeSharpnessBgr(const cv::Mat& bgr_or_gray, const cv::Rect& roi) {
    if (bgr_or_gray.empty()) return 0.0;
    const cv::Rect img_bounds(0, 0, bgr_or_gray.cols, bgr_or_gray.rows);
    cv::Rect r = roi & img_bounds;
    if (r.width < 24 || r.height < 24) {
        r = cv::Rect(bgr_or_gray.cols / 4, bgr_or_gray.rows / 4, bgr_or_gray.cols / 2, bgr_or_gray.rows / 2) & img_bounds;
    }
    if (r.width < 16 || r.height < 16) return 0.0;

    cv::Mat patch = bgr_or_gray(r);
    if (patch.channels() == 3) {
        std::array<cv::Mat, 3> chs;
        cv::split(patch, chs.data());
        double max_var = 0.0;
        for (int c = 0; c < 3; ++c) {
            cv::Mat lap;
            cv::Laplacian(chs[c], lap, CV_64F);
            cv::Scalar mean, stddev;
            cv::meanStdDev(lap, mean, stddev);
            max_var = std::max(max_var, stddev[0] * stddev[0]);
        }
        return max_var;
    }

    cv::Mat lap;
    cv::Laplacian(patch, lap, CV_64F);
    cv::Scalar mean, stddev;
    cv::meanStdDev(lap, mean, stddev);
    return stddev[0] * stddev[0];
}

double depthAtMedian(const cv::Mat& depth_z16, int u, int v, double depth_scale) {
    std::array<double, 9> vals{};
    int cnt = 0;
    for (int dy = -1; dy <= 1; ++dy) {
        const int y = v + dy;
        if (y < 0 || y >= depth_z16.rows) continue;
        const uint16_t* row = depth_z16.ptr<uint16_t>(y);
        for (int dx = -1; dx <= 1; ++dx) {
            const int x = u + dx;
            if (x < 0 || x >= depth_z16.cols) continue;
            const double z = static_cast<double>(row[x]) * depth_scale;
            if (z >= 0.10 && z <= 1.25) {
                vals[cnt++] = z;
            }
        }
    }
    if (cnt == 0) return 0.0;
    std::nth_element(vals.begin(), vals.begin() + cnt / 2, vals.begin() + cnt);
    return vals[cnt / 2];
}

} // namespace

void SmartKeyframeCollector::startCapture(int pass_id, const std::string& session_dir, const CameraIntrinsics& intr) {
    std::lock_guard<std::mutex> lk(_mtx);
    const bool new_session = (session_dir != _session_dir);
    if (new_session) {
        _snaps.clear();
        _pass1_count = 0;
        _pass2_count = 0;
        _distinct_p1 = 0;
        _distinct_p2 = 0;
        _unique_valid_pts_p1 = 0;
        _unique_valid_pts_p2 = 0;
        _has_stable_table = false;
        _stable_table_plane = cv::Vec4d(0.0, 0.0, 1.0, 0.0);
        _ref_obj_height_m = 0.0;
        _ref_obj_max_xy_m = 0.0;
        _ref_obj_mask_px = 0;
        _rolling_sharpness = 40.0;
        _manual_snap_retries = 0;
        _pass2_waiting_for_flip = false;
        _last_bg_rot_deg = 0.0;
        _is_fixed_tripod = false;
        _has_open_top_rim = false;
        _cavity_views_p1 = 0;
        _last_snap_gray.release();
        _last_snap_depth.release();
        _last_snap_mask.release();
        _last_snap_has_table = false;
        _last_snap_plane = cv::Vec4d(0.0, 0.0, 1.0, 0.0);
        _last_snap_median_z = 0.35;
        _last_snap_obb_R = cv::Matx33d::eye();
        _last_snap_extents = cv::Vec3d(0.04, 0.04, 0.04);
        _last_snap_pass = 0;
    }
    _session_dir = session_dir;
    _active_pass = (pass_id == 2) ? 2 : 1;
    _capturing = true;
    _steady_streak = 0;
    _frames_since_snap = 100;
    if (intr.valid()) {
        _intrinsics = intr;
    }
    if (!_session_dir.empty()) {
        fs::create_directories(fs::path(_session_dir) / "rgb");
        fs::create_directories(fs::path(_session_dir) / "depth_raw");
        fs::create_directories(fs::path(_session_dir) / "init_masks");
        if (intr.valid() && !_intrinsics_written) {
            writeIntrinsicsLocked(intr);
        }
    }
}

void SmartKeyframeCollector::pauseCapture() {
    std::lock_guard<std::mutex> lk(_mtx);
    _capturing = false;
}

void SmartKeyframeCollector::switchPass(int pass_id) {
    std::lock_guard<std::mutex> lk(_mtx);
    const int p = (pass_id == 2) ? 2 : 1;
    if (_active_pass != p) {
        _active_pass = p;
        _steady_streak = 0;
        _frames_since_snap = 100;
        _pass2_waiting_for_flip = (p == 2 && _pass1_count > 0);
        _ref_obj_height_m = 0.0;
        _ref_obj_max_xy_m = 0.0;
        _ref_obj_mask_px = 0;
        _last_snap_gray.release();
        _last_snap_depth.release();
        _last_snap_mask.release();
        _last_snap_has_table = false;
        _last_snap_plane = cv::Vec4d(0.0, 0.0, 1.0, 0.0);
        _last_snap_median_z = 0.35;
        _last_snap_obb_R = cv::Matx33d::eye();
        _last_snap_extents = cv::Vec3d(0.04, 0.04, 0.04);
        _last_snap_pass = 0;
    }
}

void SmartKeyframeCollector::requestManualSnap() {
    std::lock_guard<std::mutex> lk(_mtx);
    _manual_snap_retries = 3;
}

void SmartKeyframeCollector::recomputeReadinessLocked() {
    _pass1_count = 0;
    _pass2_count = 0;
    _distinct_p1 = 0;
    _distinct_p2 = 0;
    _unique_valid_pts_p1 = 0;
    _unique_valid_pts_p2 = 0;
    std::vector<double> elevs;
    int bg_moved_cnt = 0;
    int open_rim_cnt = 0;
    _cavity_views_p1 = 0;
    for (const auto& s : _snaps) {
        if (s.pass_id == 2) {
            ++_pass2_count;
            if (s.counts_as_distinct) {
                ++_distinct_p2;
                _unique_valid_pts_p2 += s.valid_depth_pts;
            }
        } else {
            ++_pass1_count;
            if (s.counts_as_distinct) {
                ++_distinct_p1;
                _unique_valid_pts_p1 += s.valid_depth_pts;
            }
            if (s.has_table && s.hand_ratio < 0.03) {
                elevs.push_back(s.cam_elev_deg);
            }
            if (s.bg_moved) ++bg_moved_cnt;
            if (s.open_rim_cand) ++open_rim_cnt;
            if (s.sees_deep_cavity) ++_cavity_views_p1;
        }
    }
    if (elevs.size() >= 3) {
        const double mean_e = std::accumulate(elevs.begin(), elevs.end(), 0.0) / static_cast<double>(elevs.size());
        double var_e = 0.0;
        for (double e : elevs) {
            const double d = e - mean_e;
            var_e += d * d;
        }
        const double std_e = std::sqrt(var_e / static_cast<double>(elevs.size()));
        _is_fixed_tripod = (bg_moved_cnt == 0 && std_e < 3.0);
    } else {
        _is_fixed_tripod = false;
    }
    _has_open_top_rim = (open_rim_cnt >= 2 || (_ever_axisym_p1 && open_rim_cnt >= 1));
    if (_distinct_p1 == 0) _ever_axisym_p1 = false;
}

void SmartKeyframeCollector::restoreLastSnapInPassLocked() {
    _last_snap_gray.release();
    _last_snap_depth.release();
    _last_snap_mask.release();
    _last_snap_has_table = false;
    _last_snap_plane = cv::Vec4d(0.0, 0.0, 1.0, 0.0);
    _last_snap_median_z = 0.35;
    _last_snap_obb_R = cv::Matx33d::eye();
    _last_snap_extents = cv::Vec3d(0.04, 0.04, 0.04);
    _last_snap_pass = 0;
    _ref_obj_height_m = 0.0;
    _ref_obj_max_xy_m = 0.0;
    _ref_obj_mask_px = 0;

    for (const auto& s : _snaps) {
        if (s.pass_id != _active_pass) continue;
        if (_ref_obj_height_m <= 0.0 && s.has_table && !s.hand_detected) {
            _ref_obj_height_m = 2.0 * s.obb_half_extents[2];
            _ref_obj_max_xy_m = 2.0 * std::max(s.obb_half_extents[0], s.obb_half_extents[1]);
        }
        if (!_session_dir.empty()) {
            const cv::Mat bgr = cv::imread((fs::path(_session_dir) / "rgb" / s.filename).string(), cv::IMREAD_COLOR);
            const cv::Mat dep = cv::imread((fs::path(_session_dir) / "depth_raw" / s.filename).string(), cv::IMREAD_UNCHANGED);
            const cv::Mat msk = cv::imread((fs::path(_session_dir) / "init_masks" / s.filename).string(), cv::IMREAD_GRAYSCALE);
            if (!bgr.empty() && !dep.empty() && !msk.empty()) {
                cv::cvtColor(bgr, _last_snap_gray, cv::COLOR_BGR2GRAY);
                _last_snap_depth = dep;
                _last_snap_mask = msk;
                _last_snap_has_table = s.has_table;
                _last_snap_plane = s.plane_abcd;
                _last_snap_median_z = (s.centroid_cam[2] > 0.10) ? s.centroid_cam[2] : 0.35;
                _last_snap_obb_R = s.obb_R_cam;
                _last_snap_extents = s.obb_half_extents;
                _last_snap_pass = s.pass_id;
                if (_ref_obj_mask_px <= 0 && s.has_table && !s.hand_detected) {
                    _ref_obj_mask_px = cv::countNonZero(msk);
                }
            }
        }
    }
}

bool SmartKeyframeCollector::undoLastSnap() {
    std::lock_guard<std::mutex> lk(_mtx);
    if (_snaps.empty()) return false;
    const SnappedMeta popped = _snaps.back();
    _snaps.pop_back();
    if (!_session_dir.empty()) {
        std::error_code ec;
        fs::remove(fs::path(_session_dir) / "rgb" / popped.filename, ec);
        fs::remove(fs::path(_session_dir) / "depth_raw" / popped.filename, ec);
        fs::remove(fs::path(_session_dir) / "init_masks" / popped.filename, ec);
    }
    recomputeReadinessLocked();
    restoreLastSnapInPassLocked();
    writeManifestLocked();
    _frames_since_snap = 100;
    return true;
}

void SmartKeyframeCollector::reset() {
    std::lock_guard<std::mutex> lk(_mtx);
    _capturing = false;
    _active_pass = 1;
    _session_dir.clear();
    _intrinsics_written = false;
    _focus_roi = cv::Rect();
    _prev_small_gray.release();
    _prev_vis_centroid = cv::Vec3d(0.0, 0.0, 0.0);
    _has_prev_frame = false;
    _steady_streak = 0;
    _frames_since_snap = 100;
    _rolling_sharpness = 40.0;
    _manual_snap_retries = 0;
    _pass2_waiting_for_flip = false;
    _has_stable_table = false;
    _stable_table_plane = cv::Vec4d(0.0, 0.0, 1.0, 0.0);
    _ref_obj_height_m = 0.0;
    _ref_obj_max_xy_m = 0.0;
    _ref_obj_mask_px = 0;
    _distinct_p1 = 0;
    _distinct_p2 = 0;
    _unique_valid_pts_p1 = 0;
    _unique_valid_pts_p2 = 0;
    _ever_axisym_p1 = false;
    _last_bg_rot_deg = 0.0;
    _is_fixed_tripod = false;
    _has_open_top_rim = false;
    _cavity_views_p1 = 0;
    _last_snap_gray.release();
    _last_snap_depth.release();
    _last_snap_mask.release();
    _last_snap_has_table = false;
    _last_snap_plane = cv::Vec4d(0.0, 0.0, 1.0, 0.0);
    _last_snap_median_z = 0.35;
    _last_snap_obb_R = cv::Matx33d::eye();
    _last_snap_extents = cv::Vec3d(0.04, 0.04, 0.04);
    _last_snap_pass = 0;
    _snaps.clear();
    _pass1_count = 0;
    _pass2_count = 0;
}

void SmartKeyframeCollector::setOptionalFocusRoi(const cv::Rect& roi) {
    std::lock_guard<std::mutex> lk(_mtx);
    _focus_roi = roi;
}

std::string SmartKeyframeCollector::sessionDir() const {
    std::lock_guard<std::mutex> lk(_mtx);
    return _session_dir;
}

int SmartKeyframeCollector::totalSnapped() const {
    std::lock_guard<std::mutex> lk(_mtx);
    return static_cast<int>(_snaps.size());
}

int SmartKeyframeCollector::passCount(int pass_id) const {
    std::lock_guard<std::mutex> lk(_mtx);
    return (pass_id == 2) ? _pass2_count : _pass1_count;
}

bool SmartKeyframeCollector::isCapturing() const {
    std::lock_guard<std::mutex> lk(_mtx);
    return _capturing;
}

int SmartKeyframeCollector::activePass() const {
    std::lock_guard<std::mutex> lk(_mtx);
    return _active_pass;
}

std::string SmartKeyframeCollector::pass2GuidanceHint(bool manual_mode) const {
    std::lock_guard<std::mutex> lk(_mtx);
    if (_is_fixed_tripod && _has_open_top_rim && _cavity_views_p1 < 2) {
        return "🔄 Đã chuyển sang LƯỢT 2 (Camera cố định — Vật rỗng miệng): Đặt vật nằm ngang (kê nhẹ mép miệng cao ~15°–20° hướng về camera), xoay 3–4 góc hướng miệng + 3–4 góc hướng đáy (giữ lộ một phần thân/quai)!";
    }
    if (manual_mode) {
        return "🔄 Đã chuyển sang LƯỢT 2 (Lật đáy — Thủ công): Lật ngửa vật rồi bấm [📸 Chụp Góc / phím C] thêm 2–6 góc đáy!";
    }
    return "🔄 Đã chuyển sang LƯỢT 2 (Lật đáy): Lật ngửa vật (trên bàn hoặc cầm tay soi mặt đáy), máy tự chụp thêm góc sạch!";
}

bool SmartKeyframeCollector::detectTablePlaneHalf(const cv::Mat& pts_3d,
                                                  const cv::Mat& valid_mask,
                                                  cv::Vec4d& out_abcd) const {
    std::vector<cv::Vec3d> samples;
    samples.reserve(2500);
    const int hw = pts_3d.cols;
    const int hh = pts_3d.rows;
    const int x0 = hw / 14, x1 = hw - hw / 14;
    const int y0 = hh / 10, y1 = hh - hh / 20;

    for (int y = y0; y < y1; y += 3) {
        const auto* pr = pts_3d.ptr<cv::Vec3f>(y);
        const uint8_t* vr = valid_mask.ptr<uint8_t>(y);
        for (int x = x0; x < x1; x += 3) {
            if (vr[x]) {
                const cv::Vec3f& p = pr[x];
                if (p[2] >= 0.14f && p[2] <= 0.68f) {
                    samples.emplace_back(p[0], p[1], p[2]);
                }
            }
        }
    }
    if (samples.size() < 120) return false;

    std::vector<int> best_inliers;
    cv::Vec4d best_plane(0.0, 0.0, 0.0, 0.0);
    const int n_samp = static_cast<int>(samples.size());
    uint32_t rng = 0x9E3779B9u;
    auto nextIdx = [&]() -> int {
        rng ^= rng << 13;
        rng ^= rng >> 17;
        rng ^= rng << 5;
        return static_cast<int>(rng % static_cast<uint32_t>(n_samp));
    };

    for (int it = 0; it < 110; ++it) {
        const cv::Vec3d& p0 = samples[nextIdx()];
        const cv::Vec3d& p1 = samples[nextIdx()];
        const cv::Vec3d& p2 = samples[nextIdx()];
        const cv::Vec3d e1 = p1 - p0;
        const cv::Vec3d e2 = p2 - p0;
        cv::Vec3d n = e1.cross(e2);
        const double nn = cv::norm(n);
        if (nn < 1e-5) continue;
        n /= nn;
        double d = -n.dot(p0);
        // Orient normal toward camera origin (0,0,0): so n.(0) + d = d > 0
        if (d < 0.0) {
            n = -n;
            d = -d;
        }
        // Reject steep overhanging/keyboard/forearm planes pointing insufficiently upward
        if (n[1] > -0.50) continue;

        int cnt = 0;
        int behind_cnt = 0;
        for (int k = 0; k < n_samp; ++k) {
            const double h = n.dot(samples[k]) + d;
            if (std::abs(h) < 0.009) {
                ++cnt;
            } else if (h < -0.025) {
                ++behind_cnt;
            }
        }
        // Reject foreground occluders (arms/hands/cube front faces) with many scene points behind them
        if (behind_cnt > std::max(45, static_cast<int>(0.18 * n_samp))) continue;
        if (n[1] > -0.32 && std::abs(n[2]) > 0.82 && behind_cnt > std::max(20, static_cast<int>(0.08 * n_samp))) continue;

        if (cnt > static_cast<int>(best_inliers.size())) {
            best_inliers.clear();
            for (int k = 0; k < n_samp; ++k) {
                if (std::abs(n.dot(samples[k]) + d) < 0.009) {
                    best_inliers.push_back(k);
                }
            }
            best_plane = cv::Vec4d(n[0], n[1], n[2], d);
        }
    }

    const int min_inliers = std::max(80, static_cast<int>(0.18 * n_samp));
    if (static_cast<int>(best_inliers.size()) < min_inliers) return false;

    // Refine plane via SVD on all best inliers
    cv::Vec3d mean(0.0, 0.0, 0.0);
    for (int idx : best_inliers) mean += samples[idx];
    mean /= static_cast<double>(best_inliers.size());

    cv::Mat cov = cv::Mat::zeros(3, 3, CV_64F);
    for (int idx : best_inliers) {
        const cv::Vec3d q = samples[idx] - mean;
        for (int r = 0; r < 3; ++r) {
            for (int c = 0; c < 3; ++c) {
                cov.at<double>(r, c) += q[r] * q[c];
            }
        }
    }
    cv::Mat evals, evecs;
    cv::eigen(cov, evals, evecs);
    cv::Vec3d n(evecs.at<double>(2, 0), evecs.at<double>(2, 1), evecs.at<double>(2, 2));
    n = safeNormalize(n, cv::Vec3d(best_plane[0], best_plane[1], best_plane[2]));
    double d = -n.dot(mean);
    if (d < 0.0) {
        n = -n;
        d = -d;
    }
    out_abcd = cv::Vec4d(n[0], n[1], n[2], d);
    return true;
}

SmartKeyframeCollector::SegmentationResult SmartKeyframeCollector::segmentZeroClick(const RgbdFrame& frame) const {
    SegmentationResult res;
    if (!frame.valid() || frame.rgb.empty()) return res;

    const int fw = frame.rgb.cols;
    const int fh = frame.rgb.rows;
    const int hw = std::max(160, fw / 2);
    const int hh = std::max(120, fh / 2);
    const double sx = static_cast<double>(hw) / static_cast<double>(fw);
    const double sy = static_cast<double>(hh) / static_cast<double>(fh);

    cv::Mat small_bgr, small_depth;
    cv::resize(frame.rgb, small_bgr, cv::Size(hw, hh), 0.0, 0.0, cv::INTER_AREA);
    cv::resize(frame.depth_z16, small_depth, cv::Size(hw, hh), 0.0, 0.0, cv::INTER_NEAREST);

    const CameraIntrinsics& intr = frame.intrinsics;
    const double fx = intr.fx * sx;
    const double fy = intr.fy * sy;
    const double cx = intr.principalX() * sx;
    const double cy = intr.principalY() * sy;
    const double dscale = (frame.depth_scale > 0.0) ? frame.depth_scale : intr.depth_scale;

    cv::Mat pts_3d(hh, hw, CV_32FC3, cv::Scalar(0, 0, 0));
    cv::Mat valid_depth = cv::Mat::zeros(hh, hw, CV_8U);

    for (int y = 0; y < hh; ++y) {
        const uint16_t* drow = small_depth.ptr<uint16_t>(y);
        auto* prow = pts_3d.ptr<cv::Vec3f>(y);
        uint8_t* vrow = valid_depth.ptr<uint8_t>(y);
        for (int x = 0; x < hw; ++x) {
            const double raw_z = static_cast<double>(drow[x]) * dscale;
            const double z = intr.compensateDepthM(raw_z);
            if (z >= 0.12 && z <= 1.15) {
                prow[x] = cv::Vec3f(
                    static_cast<float>((x - cx) * z / fx),
                    static_cast<float>((y - cy) * z / fy),
                    static_cast<float>(z));
                vrow[x] = 255;
            }
        }
    }

    // 1. Optional focus ROI mapped to half-resolution
    cv::Rect focus_half;
    bool use_focus = false;
    {
        std::lock_guard<std::mutex> lk(_mtx);
        if (_focus_roi.width >= 20 && _focus_roi.height >= 20) {
            focus_half = cv::Rect(
                static_cast<int>(std::floor(_focus_roi.x * sx)),
                static_cast<int>(std::floor(_focus_roi.y * sy)),
                static_cast<int>(std::ceil(_focus_roi.width * sx)),
                static_cast<int>(std::ceil(_focus_roi.height * sy))) & cv::Rect(0, 0, hw, hh);
            use_focus = (focus_half.width >= 10 && focus_half.height >= 10);
        }
    }

    // 2. Detect tabletop support plane & stabilize against transient arm/keyboard hijacks
    bool has_stable_tbl = false;
    cv::Vec4d stable_tbl(0.0, 0.0, 1.0, 0.0);
    {
        std::lock_guard<std::mutex> lk(_mtx);
        has_stable_tbl = _has_stable_table;
        stable_tbl = _stable_table_plane;
    }

    cv::Vec4d plane_abcd(0.0, 0.0, 1.0, 0.0);
    bool has_table = detectTablePlaneHalf(pts_3d, valid_depth, plane_abcd);
    if (has_stable_tbl) {
        const cv::Vec3d n_stab(stable_tbl[0], stable_tbl[1], stable_tbl[2]);
        const cv::Vec3d n_curr(plane_abcd[0], plane_abcd[1], plane_abcd[2]);
        constexpr double kCos8_5 = 0.98901586; // cos(8.5 deg)
        if (!has_table || n_curr.dot(n_stab) < kCos8_5) {
            int agree_cnt = 0;
            for (int y = hh / 10; y < hh - hh / 20; y += 3) {
                const auto* pr = pts_3d.ptr<cv::Vec3f>(y);
                const uint8_t* vr = valid_depth.ptr<uint8_t>(y);
                for (int x = hw / 14; x < hw - hw / 14; x += 3) {
                    if (!vr[x]) continue;
                    const cv::Vec3f& p = pr[x];
                    if (p[2] < 0.14f || p[2] > 0.68f) continue;
                    const double h = n_stab[0] * p[0] + n_stab[1] * p[1] + n_stab[2] * p[2] + stable_tbl[3];
                    if (std::abs(h) <= 0.009) ++agree_cnt;
                }
            }
            if (agree_cnt >= 140) {
                has_table = true;
                plane_abcd = stable_tbl;
            }
        }
    }
    res.has_table = has_table;
    res.plane_abcd = plane_abcd;

    // 3. Build foreground candidate mask (never erase orange/red/tan objects by YCrCb!)
    cv::Mat cand_mask = cv::Mat::zeros(hh, hw, CV_8U);
    if (has_table) {
        const cv::Vec3d n(plane_abcd[0], plane_abcd[1], plane_abcd[2]);
        const double d = plane_abcd[3];
        for (int y = 0; y < hh; ++y) {
            if (use_focus && (y < focus_half.y || y >= focus_half.y + focus_half.height)) continue;
            const auto* prow = pts_3d.ptr<cv::Vec3f>(y);
            const uint8_t* vrow = valid_depth.ptr<uint8_t>(y);
            uint8_t* mrow = cand_mask.ptr<uint8_t>(y);
            for (int x = 0; x < hw; ++x) {
                if (use_focus && (x < focus_half.x || x >= focus_half.x + focus_half.width)) continue;
                if (!vrow[x]) continue;
                const cv::Vec3f& pf = prow[x];
                if (pf[2] > 0.72f) continue;
                const double h = n[0] * pf[0] + n[1] * pf[1] + n[2] * pf[2] + d;
                if (h >= 0.008 && h <= 0.24) {
                    mrow[x] = 255;
                }
            }
        }
    } else {
        // In-hand or near-camera mode without a dominant tabletop: take closest central cluster
        const cv::Rect win = use_focus ? focus_half
                                       : cv::Rect(hw / 6, hh / 8, (hw * 2) / 3, (hh * 3) / 4);
        std::vector<float> z_vals;
        z_vals.reserve(4000);
        for (int y = win.y; y < win.y + win.height; y += 2) {
            const auto* prow = pts_3d.ptr<cv::Vec3f>(y);
            const uint8_t* vrow = valid_depth.ptr<uint8_t>(y);
            for (int x = win.x; x < win.x + win.width; x += 2) {
                if (vrow[x] && prow[x][2] <= 0.75f) {
                    z_vals.push_back(prow[x][2]);
                }
            }
        }
        if (z_vals.size() >= 60) {
            const size_t p15_idx = z_vals.size() * 15 / 100;
            std::nth_element(z_vals.begin(), z_vals.begin() + p15_idx, z_vals.end());
            const float z_near = z_vals[p15_idx];
            for (int y = win.y; y < win.y + win.height; ++y) {
                const auto* prow = pts_3d.ptr<cv::Vec3f>(y);
                const uint8_t* vrow = valid_depth.ptr<uint8_t>(y);
                uint8_t* mrow = cand_mask.ptr<uint8_t>(y);
                for (int x = win.x; x < win.x + win.width; ++x) {
                    if (!vrow[x]) continue;
                    const float z = prow[x][2];
                    if (z >= z_near - 0.025f && z <= z_near + 0.16f) {
                        mrow[x] = 255;
                    }
                }
            }
        }
    }

    const int cand_px = cv::countNonZero(cand_mask);
    if (cand_px < 90) return res;

    // 4. Connected components with border-entering arm/hand separation & closeness priority
    cv::Mat visited = cv::Mat::zeros(hh, hw, CV_8U);
    cv::Mat arm_border_mask = cv::Mat::zeros(hh, hw, CV_8U);
    const double ref_cx = use_focus ? (focus_half.x + 0.5 * focus_half.width) : (0.5 * hw);
    const double ref_cy = use_focus ? (focus_half.y + 0.5 * focus_half.height) : (0.5 * hh);
    double best_detached_score = -1.0;
    double best_fallback_score = -1.0;
    std::vector<cv::Point> best_detached_cluster;
    std::vector<cv::Point> best_fallback_cluster;
    bool best_touches_top = false;

    std::queue<cv::Point> q;
    static constexpr int kDx[8] = {1, -1, 0, 0, 1, 1, -1, -1};
    static constexpr int kDy[8] = {0, 0, 1, -1, 1, -1, 1, -1};

    for (int y = 0; y < hh; ++y) {
        const uint8_t* crow = cand_mask.ptr<uint8_t>(y);
        uint8_t* vrow = visited.ptr<uint8_t>(y);
        for (int x = 0; x < hw; ++x) {
            if (!crow[x] || vrow[x]) continue;
            std::vector<cv::Point> comp;
            q.push(cv::Point(x, y));
            vrow[x] = 255;

            double sum_x = 0.0, sum_y = 0.0, sum_z = 0.0, sum_h = 0.0;
            int min_x = x, max_x = x, min_y = y, max_y = y;
            int border_px = 0, top_border_px = 0, side_border_px = 0, bottom_border_px = 0;

            while (!q.empty()) {
                const cv::Point p = q.front();
                q.pop();
                comp.push_back(p);
                const cv::Vec3f& p3 = pts_3d.at<cv::Vec3f>(p.y, p.x);
                sum_x += p.x;
                sum_y += p.y;
                sum_z += p3[2];
                if (has_table) {
                    sum_h += plane_abcd[0] * p3[0] + plane_abcd[1] * p3[1] + plane_abcd[2] * p3[2] + plane_abcd[3];
                }
                min_x = std::min(min_x, p.x); max_x = std::max(max_x, p.x);
                min_y = std::min(min_y, p.y); max_y = std::max(max_y, p.y);
                if (p.y <= 4) ++top_border_px;
                if (p.y >= hh - 4) ++bottom_border_px;
                if (p.x <= 4 || p.x >= hw - 5) ++side_border_px;
                if (p.y <= 4 || p.x <= 8 || p.x >= hw - 9) ++border_px;

                for (int d = 0; d < 8; ++d) {
                    const int nx = p.x + kDx[d];
                    const int ny = p.y + kDy[d];
                    if (nx < 0 || nx >= hw || ny < 0 || ny >= hh) continue;
                    if (visited.at<uint8_t>(ny, nx) || !cand_mask.at<uint8_t>(ny, nx)) continue;
                    const float nz = pts_3d.at<cv::Vec3f>(ny, nx)[2];
                    if (std::abs(nz - p3[2]) <= 0.016f) {
                        visited.at<uint8_t>(ny, nx) = 255;
                        q.push(cv::Point(nx, ny));
                    }
                }
            }

            if (comp.size() < 90) continue;
            const double inv_n = 1.0 / static_cast<double>(comp.size());
            const double mx = sum_x * inv_n;
            const double my = sum_y * inv_n;
            const double mz = sum_z * inv_n;
            const double mean_h = sum_h * inv_n;
            const double bw_frac = static_cast<double>(max_x - min_x + 1) / static_cast<double>(hw);
            const double bh_frac = static_cast<double>(max_y - min_y + 1) / static_cast<double>(hh);
            if (bw_frac > 0.85 && bh_frac > 0.85) continue;

            const bool is_arm_border = has_table && !use_focus &&
                                       (top_border_px >= 4 ||
                                        (side_border_px >= 10 && bw_frac > 0.18) ||
                                        (bottom_border_px >= 10 && side_border_px >= 6 && bw_frac > 0.22) ||
                                        (border_px >= 10 && (mean_h > 0.085 || max_y < (hh * 3) / 4 || bw_frac > 0.65 || min_y <= hh / 8)));
            if (is_arm_border) {
                for (const auto& pt : comp) arm_border_mask.at<uint8_t>(pt.y, pt.x) = 255;
            }

            const double dn = std::hypot((mx - ref_cx) / (0.5 * hw), (my - ref_cy) / (0.5 * hh));
            const double score = static_cast<double>(comp.size())
                               * std::pow(0.25 / std::max(0.18, mz), 2.5)
                               / (1.0 + 0.8 * dn * dn);

            if (!is_arm_border) {
                if (score > best_detached_score) {
                    best_detached_score = score;
                    best_detached_cluster = std::move(comp);
                }
            } else if (score > best_fallback_score) {
                best_fallback_score = score;
                best_fallback_cluster = std::move(comp);
                best_touches_top = (top_border_px >= 4 || border_px >= 10);
            }
        }
    }

    const bool use_detached = !best_detached_cluster.empty() &&
                              !(best_touches_top && best_fallback_score > 4.0 * best_detached_score);
    std::vector<cv::Point> best_cluster = use_detached
                                              ? std::move(best_detached_cluster)
                                              : std::move(best_fallback_cluster);
    if (best_cluster.size() < 90) return res;

    cv::Mat best_half = cv::Mat::zeros(hh, hw, CV_8U);
    std::vector<cv::Vec3d> obj_pts;
    std::vector<double> obj_zs;
    obj_pts.reserve(best_cluster.size());
    obj_zs.reserve(best_cluster.size());
    for (const auto& pt : best_cluster) {
        best_half.at<uint8_t>(pt.y, pt.x) = 255;
        const cv::Vec3f& p3 = pts_3d.at<cv::Vec3f>(pt.y, pt.x);
        obj_pts.emplace_back(p3[0], p3[1], p3[2]);
        obj_zs.push_back(p3[2]);
    }
    {
        const size_t mid = obj_zs.size() / 2;
        std::nth_element(obj_zs.begin(), obj_zs.begin() + mid, obj_zs.end());
        res.median_depth_m = obj_zs[mid];
    }

    cv::Vec3d vis_mean(0.0, 0.0, 0.0);
    for (const auto& p : obj_pts) vis_mean += p;
    vis_mean /= static_cast<double>(obj_pts.size());
    res.vis_centroid_cam = vis_mean;

    if (has_table) {
        if (!use_detached) {
            res.hand_detected = true;
            res.hand_ratio = 0.25;
        } else if (cv::countNonZero(arm_border_mask) > 0) {
            cv::Mat best_dil, overlap;
            cv::dilate(best_half, best_dil, cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(5, 5)));
            cv::bitwise_and(best_dil, arm_border_mask, overlap);
            int close_ov_px = 0;
            for (int y = 0; y < hh; ++y) {
                const uint8_t* orow = overlap.ptr<uint8_t>(y);
                const auto* prow = pts_3d.ptr<cv::Vec3f>(y);
                for (int x = 0; x < hw; ++x) {
                    if (orow[x] && std::abs(static_cast<double>(prow[x][2]) - res.median_depth_m) <= 0.025) {
                        ++close_ov_px;
                    }
                }
            }
            res.hand_detected = (close_ov_px >= 6);
            res.hand_ratio = static_cast<double>(close_ov_px) / static_cast<double>(best_cluster.size());
        }
        if (!res.hand_detected) {
            const cv::Vec3d n_up_chk(plane_abcd[0], plane_abcd[1], plane_abcd[2]);
            double obj_max_h = 0.02;
            for (const auto& p : obj_pts) {
                obj_max_h = std::max(obj_max_h, n_up_chk.dot(p) + plane_abcd[3]);
            }
            cv::Mat other_cand;
            cv::subtract(cand_mask, best_half, other_cand);
            const cv::Rect bb_h = cv::boundingRect(best_half);
            const int pad_x = std::max(6, bb_h.width / 4);
            const int rx0 = std::max(0, bb_h.x - pad_x);
            const int rx1 = std::min(hw, bb_h.x + bb_h.width + pad_x);
            const int ry0 = std::max(0, bb_h.y - std::max(16, bb_h.height));
            const int ry1 = std::min(hh, bb_h.y + std::max(8, bb_h.height / 3));

            int roof_hand_px = 0;
            for (int y = ry0; y < ry1; ++y) {
                const uint8_t* oc_row = other_cand.ptr<uint8_t>(y);
                const auto* prow = pts_3d.ptr<cv::Vec3f>(y);
                for (int x = rx0; x < rx1; ++x) {
                    if (!oc_row[x]) continue;
                    const cv::Vec3f& p3 = prow[x];
                    const double dz = static_cast<double>(p3[2]) - res.median_depth_m;
                    if (dz < -0.055 || dz > 0.115) continue;
                    const double h = n_up_chk[0] * p3[0] + n_up_chk[1] * p3[1] + n_up_chk[2] * p3[2] + plane_abcd[3];
                    if (h >= obj_max_h + 0.014 && h <= obj_max_h + 0.135) {
                        ++roof_hand_px;
                    }
                }
            }
            const int min_roof_px = std::max(16, (hw * hh) / 2000);
            if (roof_hand_px >= min_roof_px) {
                res.hand_detected = true;
                res.hand_ratio = std::max(res.hand_ratio,
                                          static_cast<double>(roof_hand_px) / static_cast<double>(best_cluster.size()));
            }
        }
    }

    // Morphological close + topology-safe depth/Lab-verified hole fill (preserves through-holes!)
    cv::morphologyEx(best_half, best_half, cv::MORPH_CLOSE,
                     cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(3, 3)));
    {
        cv::Mat padded = cv::Mat::zeros(hh + 2, hw + 2, CV_8U);
        best_half.copyTo(padded(cv::Rect(1, 1, hw, hh)));
        cv::Mat inv;
        cv::bitwise_not(padded, inv);
        cv::floodFill(inv, cv::Point(0, 0), cv::Scalar(0));
        cv::Mat holes = inv(cv::Rect(1, 1, hw, hh));
        const int hole_px = cv::countNonZero(holes);
        if (hole_px > 0 && hole_px < static_cast<int>(0.35 * best_cluster.size())) {
            cv::Mat small_lab;
            cv::cvtColor(small_bgr, small_lab, cv::COLOR_BGR2Lab);

            cv::Mat ext_dil, ext_in, ext_ring;
            cv::dilate(best_half, ext_dil, cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(15, 15)));
            cv::dilate(best_half, ext_in, cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(5, 5)));
            cv::subtract(ext_dil, ext_in, ext_ring);
            const cv::Scalar bg_lab_mean = (cv::countNonZero(ext_ring) >= 20)
                                               ? cv::mean(small_lab, ext_ring)
                                               : cv::Scalar(128, 128, 128);

            cv::Mat hole_labels;
            const int n_hcomp = cv::connectedComponents(holes, hole_labels, 8, CV_32S);
            const cv::Mat k5 = cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(5, 5));

            for (int hid = 1; hid < n_hcomp; ++hid) {
                cv::Mat h_mask = (hole_labels == hid);
                const int h_area = cv::countNonZero(h_mask);
                if (h_area <= 0) continue;
                if (h_area <= 5) {
                    best_half.setTo(255, h_mask);
                    continue;
                }

                cv::Mat h_dil, h_ring;
                cv::dilate(h_mask, h_dil, k5);
                cv::bitwise_and(h_dil, best_half, h_ring);

                std::vector<double> ring_zs, ring_hs;
                ring_zs.reserve(128);
                ring_hs.reserve(128);
                for (int y = 0; y < hh; ++y) {
                    const uint8_t* rrow = h_ring.ptr<uint8_t>(y);
                    const uint16_t* drow = small_depth.ptr<uint16_t>(y);
                    const auto* prow = pts_3d.ptr<cv::Vec3f>(y);
                    const uint8_t* vrow = valid_depth.ptr<uint8_t>(y);
                    for (int x = 0; x < hw; ++x) {
                        if (!rrow[x]) continue;
                        const double rz = intr.compensateDepthM(static_cast<double>(drow[x]) * dscale);
                        if (rz >= 0.10 && rz <= 1.25) {
                            ring_zs.push_back(rz);
                            if (has_table && vrow[x]) {
                                const cv::Vec3f& p3 = prow[x];
                                ring_hs.push_back(plane_abcd[0] * p3[0] + plane_abcd[1] * p3[1] +
                                                  plane_abcd[2] * p3[2] + plane_abcd[3]);
                            }
                        }
                    }
                }
                if (ring_zs.empty()) continue;
                std::nth_element(ring_zs.begin(), ring_zs.begin() + ring_zs.size() / 2, ring_zs.end());
                const double z_ring_med = ring_zs[ring_zs.size() / 2];
                double h_ring_p25 = 0.02;
                if (!ring_hs.empty()) {
                    const size_t idx25 = ring_hs.size() / 4;
                    std::nth_element(ring_hs.begin(), ring_hs.begin() + idx25, ring_hs.end());
                    h_ring_p25 = ring_hs[idx25];
                }

                int zero_ir_px = 0, far_bg_px = 0, near_surf_px = 0, table_hit_px = 0;
                for (int y = 0; y < hh; ++y) {
                    const uint8_t* hrow = h_mask.ptr<uint8_t>(y);
                    const uint16_t* drow = small_depth.ptr<uint16_t>(y);
                    const auto* prow = pts_3d.ptr<cv::Vec3f>(y);
                    const uint8_t* vrow = valid_depth.ptr<uint8_t>(y);
                    for (int x = 0; x < hw; ++x) {
                        if (!hrow[x]) continue;
                        const double rz = intr.compensateDepthM(static_cast<double>(drow[x]) * dscale);
                        if (rz <= 0.05) {
                            ++zero_ir_px;
                        } else if (rz > z_ring_med + 0.025) {
                            ++far_bg_px;
                        } else if (std::abs(rz - z_ring_med) <= 0.022) {
                            ++near_surf_px;
                        }
                        if (has_table && vrow[x]) {
                            const cv::Vec3f& p3 = prow[x];
                            const double ht = plane_abcd[0] * p3[0] + plane_abcd[1] * p3[1] +
                                              plane_abcd[2] * p3[2] + plane_abcd[3];
                            if (std::abs(ht) < 0.0028) {
                                ++table_hit_px;
                            }
                        }
                    }
                }

                const cv::Scalar hole_lab = cv::mean(small_lab, h_mask);
                const cv::Scalar ring_lab = (cv::countNonZero(h_ring) > 0)
                                                ? cv::mean(small_lab, h_ring)
                                                : hole_lab;
                const double d_bg = std::hypot(hole_lab[1] - bg_lab_mean[1], hole_lab[2] - bg_lab_mean[2]) +
                                    0.5 * std::abs(hole_lab[0] - bg_lab_mean[0]);
                const double d_obj = std::hypot(hole_lab[1] - ring_lab[1], hole_lab[2] - ring_lab[2]) +
                                     0.5 * std::abs(hole_lab[0] - ring_lab[0]);

                const bool is_far_through = (far_bg_px * 4 >= h_area);
                const bool is_table_through = has_table && (table_hit_px * 5 >= h_area * 2) &&
                                              (h_ring_p25 >= 0.011 || (d_bg < 14.0 && d_bg + 4.0 < d_obj));
                const bool is_sky_through = (zero_ir_px * 2 >= h_area) &&
                                            (hole_lab[0] > 55.0 && hole_lab[0] < 235.0) &&
                                            (d_bg < 12.0 && d_bg + 6.0 < d_obj);

                if (is_far_through || is_table_through || is_sky_through) {
                    continue; // Keep genuine through-hole open (mug handle, ring, bracket cutout)
                }
                if (near_surf_px * 2 >= h_area || zero_ir_px * 2 >= h_area) {
                    best_half.setTo(255, h_mask);
                }
            }
        }
    }

    // Upsample clean object mask to full resolution and verify 3D depth-point sufficiency
    cv::Mat fg_full;
    cv::resize(best_half, fg_full, cv::Size(fw, fh), 0.0, 0.0, cv::INTER_NEAREST);
    cv::Rect raw_bb = cv::boundingRect(fg_full);
    if (raw_bb.width < 16 || raw_bb.height < 16) return res;

    int fg_mask_px_full = 0;
    int fg_valid_depth_full = 0;
    const double z_lo_fg = std::max(0.10, res.median_depth_m - 0.15);
    const double z_hi_fg = res.median_depth_m + 0.17;
    for (int y = raw_bb.y; y < raw_bb.y + raw_bb.height; ++y) {
        const uint8_t* mrow = fg_full.ptr<uint8_t>(y);
        const uint16_t* drow = frame.depth_z16.ptr<uint16_t>(y);
        for (int x = raw_bb.x; x < raw_bb.x + raw_bb.width; ++x) {
            if (!mrow[x]) continue;
            ++fg_mask_px_full;
            const double z = intr.compensateDepthM(static_cast<double>(drow[x]) * dscale);
            if (z >= z_lo_fg && z <= z_hi_fg) {
                ++fg_valid_depth_full;
            }
        }
    }
    res.valid_depth_pts = fg_valid_depth_full;
    res.depth_fill_ratio = static_cast<double>(fg_valid_depth_full) / static_cast<double>(std::max(1, fg_mask_px_full));

    // 6. Compute oriented 3D volumetric bounding box so preview never appears flat

    cv::Matx33d R_obb = cv::Matx33d::eye();
    if (has_table) {
        // Align axis Z with table normal pointing toward camera, X/Y via 2D PCA on plane
        const cv::Vec3d n_up(plane_abcd[0], plane_abcd[1], plane_abcd[2]);
        cv::Mat cov2 = cv::Mat::zeros(3, 3, CV_64F);
        for (const auto& p : obj_pts) {
            const cv::Vec3d rel = p - vis_mean;
            const cv::Vec3d proj = rel - n_up.dot(rel) * n_up;
            for (int r = 0; r < 3; ++r) {
                for (int c = 0; c < 3; ++c) {
                    cov2.at<double>(r, c) += proj[r] * proj[c];
                }
            }
        }
        cv::Mat evals, evecs;
        cv::eigen(cov2, evals, evecs);
        cv::Vec3d ax(evecs.at<double>(0, 0), evecs.at<double>(0, 1), evecs.at<double>(0, 2));
        ax = ax - n_up.dot(ax) * n_up;
        const cv::Vec3d fallback_x = (std::abs(n_up[0]) < 0.8) ? cv::Vec3d(1, 0, 0) : cv::Vec3d(0, 1, 0);
        ax = safeNormalize(ax, safeNormalize(fallback_x.cross(n_up), cv::Vec3d(1, 0, 0)));
        cv::Vec3d ay = safeNormalize(n_up.cross(ax), cv::Vec3d(0, 1, 0));
        ax = safeNormalize(ay.cross(n_up), ax);
        R_obb = cv::Matx33d(
            ax[0], ay[0], n_up[0],
            ax[1], ay[1], n_up[1],
            ax[2], ay[2], n_up[2]);
    }

    const cv::Matx33d Rt = R_obb.t();
    std::vector<double> xs, ys, zs;
    xs.reserve(obj_pts.size());
    ys.reserve(obj_pts.size());
    zs.reserve(obj_pts.size());
    for (const auto& p : obj_pts) {
        const cv::Vec3d loc = Rt * (p - vis_mean);
        xs.push_back(loc[0]);
        ys.push_back(loc[1]);
        zs.push_back(loc[2]);
    }
    auto pct = [](std::vector<double>& v, double f) -> double {
        const size_t idx = std::min(v.size() - 1, static_cast<size_t>(std::floor(f * v.size())));
        std::nth_element(v.begin(), v.begin() + idx, v.end());
        return v[idx];
    };
    const double x_lo = pct(xs, 0.03), x_hi = pct(xs, 0.97);
    const double y_lo = pct(ys, 0.03), y_hi = pct(ys, 0.97);
    const double z_lo = pct(zs, 0.03), z_hi = pct(zs, 0.97);

    double span_x = std::max(0.025, x_hi - x_lo);
    double span_y = std::max(0.025, y_hi - y_lo);
    double span_z = std::max(0.020, z_hi - z_lo);

    cv::Vec3d loc_center(0.5 * (x_lo + x_hi), 0.5 * (y_lo + y_hi), 0.5 * (z_lo + z_hi));
    if (has_table) {
        // Object bottom height above table distinguishes tabletop resting vs lifted in-hand
        double max_h = 0.03;
        int near_table_pts = 0;
        std::vector<double> hs;
        hs.reserve(obj_pts.size());
        const cv::Vec3d n_up(plane_abcd[0], plane_abcd[1], plane_abcd[2]);
        for (const auto& p : obj_pts) {
            const double h = n_up.dot(p) + plane_abcd[3];
            hs.push_back(h);
            if (h > max_h) max_h = h;
            if (h < 0.025) ++near_table_pts;
        }
        const size_t p10_idx = hs.size() / 10;
        std::nth_element(hs.begin(), hs.begin() + p10_idx, hs.end());
        res.lifted_in_hand = use_detached && !res.hand_detected &&
                             (hs[p10_idx] >= 0.035) && (near_table_pts < 45);
        span_z = std::max(span_z, max_h);
        // Push back along horizontal view ray when only the front face is visible (span << visible width/height)
        const double expected_depth = 0.85 * std::min(span_z, std::max(span_x, span_y));
        const cv::Vec3d view_dir = safeNormalize(vis_mean, cv::Vec3d(0, 0, 1));
        const cv::Vec3d view_loc = Rt * view_dir;
        if (span_x < expected_depth * 0.7 && std::abs(view_loc[0]) > 0.35) {
            loc_center[0] += (expected_depth - span_x) * 0.5 * (view_loc[0] > 0 ? 1.0 : -1.0);
            span_x = expected_depth;
        }
        if (span_y < expected_depth * 0.7 && std::abs(view_loc[1]) > 0.35) {
            loc_center[1] += (expected_depth - span_y) * 0.5 * (view_loc[1] > 0 ? 1.0 : -1.0);
            span_y = expected_depth;
        }
    } else {
        const double expected_z = 0.85 * std::min(span_x, span_y);
        if (span_z < expected_z) {
            loc_center[2] = z_lo + 0.5 * expected_z;
            span_z = expected_z;
        }
    }

    res.detected = true;
    res.fg_mask_full = std::move(fg_full);
    res.bbox_full = raw_bb;
    res.obb_R_cam = R_obb;
    res.centroid_cam = vis_mean + R_obb * loc_center;
    res.obb_half_extents = cv::Vec3d(0.5 * span_x, 0.5 * span_y, 0.5 * span_z);
    return res;
}

cv::Mat SmartKeyframeCollector::computeAppearanceSig(const cv::Mat& bgr,
                                                     const cv::Mat& fg_mask,
                                                     const cv::Rect& bbox) const {
    const cv::Rect valid_full = bbox & cv::Rect(0, 0, bgr.cols, bgr.rows);
    if (valid_full.width < 12 || valid_full.height < 12) return cv::Mat();

    // Inner 76% box avoids background edge leakage while capturing face colors & patterns
    const int mx = std::max(2, valid_full.width * 12 / 100);
    const int my = std::max(2, valid_full.height * 12 / 100);
    cv::Rect inner_r(valid_full.x + mx, valid_full.y + my,
                     std::max(8, valid_full.width - 2 * mx),
                     std::max(8, valid_full.height - 2 * my));
    inner_r &= cv::Rect(0, 0, bgr.cols, bgr.rows);
    if (cv::countNonZero(fg_mask(inner_r)) < 24) {
        inner_r = valid_full;
    }

    const cv::Mat sub_bgr = bgr(inner_r);
    const cv::Mat sub_mask = fg_mask(inner_r);
    if (cv::countNonZero(sub_mask) < 16) return cv::Mat();

    cv::Mat lab_u8, lab_f;
    cv::cvtColor(sub_bgr, lab_u8, cv::COLOR_BGR2Lab);
    lab_u8.convertTo(lab_f, CV_32F, 1.0 / 255.0);
    const float mean_L = static_cast<float>(cv::mean(lab_f, sub_mask)[0]);

    cv::Mat centered_lab = cv::Mat::zeros(lab_f.size(), CV_32FC3);
    for (int y = 0; y < lab_f.rows; ++y) {
        const auto* src = lab_f.ptr<cv::Vec3f>(y);
        const uint8_t* mrow = sub_mask.ptr<uint8_t>(y);
        auto* dst = centered_lab.ptr<cv::Vec3f>(y);
        for (int x = 0; x < lab_f.cols; ++x) {
            if (!mrow[x]) continue;
            // Remove neutral gray (a*=b*=128/255) & global L* DC offset so different colors yield low/negative cosine
            dst[x] = cv::Vec3f(
                0.5f * (src[x][0] - mean_L) + 0.5f * (src[x][0] - 0.5f),
                (src[x][1] - 0.5019608f) * 2.2f,
                (src[x][2] - 0.5019608f) * 2.2f);
        }
    }
    cv::Mat tiny_lab;
    cv::resize(centered_lab, tiny_lab, cv::Size(8, 8), 0.0, 0.0, cv::INTER_AREA);
    cv::Mat flat_lab = tiny_lab.reshape(1, 1).clone();
    const double n_lab = cv::norm(flat_lab, cv::NORM_L2);
    if (n_lab > 1e-6) flat_lab /= n_lab;

    // Multi-slice HSV histogram separates hues (e.g. Red/Orange/Green) AND achromatic shading (White/Gray/Black)
    cv::Mat hsv;
    cv::cvtColor(sub_bgr, hsv, cv::COLOR_BGR2HSV);
    const int hs_sizes[2] = {18, 4};
    const float h_rng[2] = {0.0f, 180.0f};
    const float s_rng[2] = {0.0f, 256.0f};
    const float* hs_ranges[2] = {h_rng, s_rng};
    const int hs_ch[2] = {0, 1};
    cv::Mat hist_hs;
    cv::calcHist(&hsv, 1, hs_ch, sub_mask, hist_hs, 2, hs_sizes, hs_ranges, true, false);
    {
        cv::Mat h_orig = hist_hs.clone();
        hist_hs.row(0) += 0.18f * h_orig.row(17);
        hist_hs.row(17) += 0.18f * h_orig.row(0);
    }
    cv::GaussianBlur(hist_hs, hist_hs, cv::Size(3, 1), 0.55, 0.0, cv::BORDER_REPLICATE);

    const int sv_sizes[2] = {4, 6};
    const float v_rng[2] = {0.0f, 256.0f};
    const float* sv_ranges[2] = {s_rng, v_rng};
    const int sv_ch[2] = {1, 2};
    cv::Mat hist_sv;
    cv::calcHist(&hsv, 1, sv_ch, sub_mask, hist_sv, 2, sv_sizes, sv_ranges, true, false);
    cv::GaussianBlur(hist_sv, hist_sv, cv::Size(3, 3), 0.55, 0.55, cv::BORDER_REPLICATE);

    cv::Mat flat_hs = hist_hs.reshape(1, 1);
    cv::Mat flat_sv = hist_sv.reshape(1, 1) * 0.7f;
    cv::Mat flat_hist;
    cv::hconcat(flat_hs, flat_sv, flat_hist);
    const double n_hist = cv::norm(flat_hist, cv::NORM_L2);
    if (n_hist > 1e-6) flat_hist /= n_hist;

    // Equal 50/50 energy balance between spatial Lab layout and color histogram
    constexpr float kW = 0.70710678f;
    cv::Mat sig;
    cv::hconcat(flat_lab * kW, flat_hist * kW, sig);
    const double n = cv::norm(sig, cv::NORM_L2);
    if (n > 1e-8) sig /= n;
    return sig;
}

cv::Mat SmartKeyframeCollector::computeGeometrySig(const cv::Mat& depth_z16,
                                                   const cv::Mat& fg_mask,
                                                   const cv::Rect& bbox,
                                                   const cv::Vec3d& obb_half_extents,
                                                   double depth_scale) const {
    const cv::Rect valid_full = bbox & cv::Rect(0, 0, depth_z16.cols, depth_z16.rows);
    if (valid_full.width < 12 || valid_full.height < 12) return cv::Mat();

    const cv::Mat sub_d = depth_z16(valid_full);
    const cv::Mat sub_m = fg_mask(valid_full);
    const double ds = (depth_scale > 1e-9) ? depth_scale : 0.001;

    std::vector<float> z_vals;
    z_vals.reserve(static_cast<size_t>(valid_full.width) * valid_full.height / 2);
    for (int y = 0; y < sub_d.rows; ++y) {
        const uint16_t* drow = sub_d.ptr<uint16_t>(y);
        const uint8_t* mrow = sub_m.ptr<uint8_t>(y);
        for (int x = 0; x < sub_d.cols; ++x) {
            if (!mrow[x]) continue;
            const double z = static_cast<double>(drow[x]) * ds;
            if (z >= 0.10 && z <= 1.25) z_vals.push_back(static_cast<float>(z));
        }
    }
    if (z_vals.size() < 40) return cv::Mat();

    const size_t mid = z_vals.size() / 2;
    std::nth_element(z_vals.begin(), z_vals.begin() + mid, z_vals.end());
    const float z_med = z_vals[mid];
    const float max_span = static_cast<float>(std::max(0.025, 2.0 * std::max({obb_half_extents[0], obb_half_extents[1], obb_half_extents[2]})));
    const float inv_span = 1.0f / max_span;
    const int step = std::max(2, std::min(sub_d.cols, sub_d.rows) / 20);

    cv::Mat shape_patch = cv::Mat::zeros(sub_d.size(), CV_32FC3);
    for (int y = 0; y < sub_d.rows; ++y) {
        const uint16_t* drow = sub_d.ptr<uint16_t>(y);
        const uint8_t* mrow = sub_m.ptr<uint8_t>(y);
        auto* dst = shape_patch.ptr<cv::Vec3f>(y);
        const int y0 = std::max(0, y - step), y1 = std::min(sub_d.rows - 1, y + step);
        for (int x = 0; x < sub_d.cols; ++x) {
            if (!mrow[x]) continue;
            const float z = static_cast<float>(drow[x] * ds);
            if (z < 0.10f || z > 1.25f) continue;

            const int x0 = std::max(0, x - step), x1 = std::min(sub_d.cols - 1, x + step);
            float dzx = 0.0f, dzy = 0.0f;
            const float zl = static_cast<float>(sub_d.ptr<uint16_t>(y)[x0] * ds);
            const float zr = static_cast<float>(sub_d.ptr<uint16_t>(y)[x1] * ds);
            if (sub_m.ptr<uint8_t>(y)[x0] && sub_m.ptr<uint8_t>(y)[x1] && zl >= 0.10f && zr >= 0.10f) {
                dzx = -(zr - zl) * inv_span * 6.0f;
            }
            const float zu = static_cast<float>(sub_d.ptr<uint16_t>(y0)[x] * ds);
            const float zd = static_cast<float>(sub_d.ptr<uint16_t>(y1)[x] * ds);
            if (sub_m.ptr<uint8_t>(y0)[x] && sub_m.ptr<uint8_t>(y1)[x] && zu >= 0.10f && zd >= 0.10f) {
                dzy = -(zd - zu) * inv_span * 6.0f;
            }
            dst[x] = cv::Vec3f(
                std::clamp((z - z_med) * inv_span * 2.2f, -1.0f, 1.0f),
                std::clamp(dzx, -1.0f, 1.0f),
                std::clamp(dzy, -1.0f, 1.0f));
        }
    }

    cv::Mat tiny_shape;
    cv::resize(shape_patch, tiny_shape, cv::Size(8, 8), 0.0, 0.0, cv::INTER_AREA);
    cv::Mat flat_shape = tiny_shape.reshape(1, 1).clone();
    const double n_sh = cv::norm(flat_shape, cv::NORM_L2);
    if (n_sh < 1e-5) return cv::Mat();
    flat_shape *= (0.94 / n_sh);

    const float aspect_2d = static_cast<float>(std::min(valid_full.width, valid_full.height)) /
                            static_cast<float>(std::max(valid_full.width, valid_full.height));
    const float ext_norm = static_cast<float>(std::max({obb_half_extents[0], obb_half_extents[1], obb_half_extents[2], 0.015}));
    cv::Mat tail = (cv::Mat_<float>(1, 4) <<
        0.20f * static_cast<float>(obb_half_extents[0]) / ext_norm,
        0.20f * static_cast<float>(obb_half_extents[1]) / ext_norm,
        0.20f * static_cast<float>(obb_half_extents[2]) / ext_norm,
        0.25f * aspect_2d);

    cv::Mat gsig;
    cv::hconcat(flat_shape, tail, gsig);
    const double n = cv::norm(gsig, cv::NORM_L2);
    if (n > 1e-8) gsig /= n;
    return gsig;
}

SmartKeyframeCollector::MotionNoveltyResult SmartKeyframeCollector::estimateMotionVsLastSnap(
    const cv::Mat& gray,
    const cv::Mat& depth_z16,
    const cv::Mat& fg_mask,
    const CameraIntrinsics& intr,
    bool has_table,
    const cv::Vec4d& curr_plane,
    double median_depth_m,
    const cv::Vec3d& obj_vis_centroid) const {
    MotionNoveltyResult res;
    if (_last_snap_gray.empty() || _last_snap_depth.empty() || _last_snap_mask.empty()) {
        return res;
    }

    const double fx = intr.fx, fy = intr.fy;
    const double cx = intr.principalX(), cy = intr.principalY();
    const double dscale = intr.depth_scale > 0.0 ? intr.depth_scale : 0.001;
    auto orb = cv::ORB::create(400, 1.2f, 4, 12, 0, 2, cv::ORB::HARRIS_SCORE, 19, 12);
    auto orb_coaster = cv::ORB::create(500, 1.2f, 4, 12, 0, 2, cv::ORB::HARRIS_SCORE, 19, 10);

    auto runOrbKabsch = [&](const cv::Mat& mask1,
                            const cv::Mat& mask2,
                            bool& out_ok,
                            double& out_rot_deg,
                            double& out_trans_m,
                            int& out_kp1,
                            int& out_kp2,
                            int& out_pairs,
                            int& out_inliers,
                            int& out_stationary_pairs,
                            cv::Matx33d& out_R,
                            cv::Vec3d& out_t,
                            bool exclude_stationary = false,
                            bool use_coaster_orb = false) {
        out_ok = false;
        out_rot_deg = 0.0;
        out_trans_m = 0.0;
        out_kp1 = 0;
        out_kp2 = 0;
        out_pairs = 0;
        out_inliers = 0;
        out_stationary_pairs = 0;
        out_R = cv::Matx33d::eye();
        out_t = cv::Vec3d(0.0, 0.0, 0.0);

        std::vector<cv::KeyPoint> kp1, kp2;
        cv::Mat des1, des2;
        auto& det_orb = use_coaster_orb ? orb_coaster : orb;
        det_orb->detectAndCompute(_last_snap_gray, mask1, kp1, des1);
        det_orb->detectAndCompute(gray, mask2, kp2, des2);
        out_kp1 = static_cast<int>(kp1.size());
        out_kp2 = static_cast<int>(kp2.size());
        if (kp1.size() < 8 || kp2.size() < 8 || des1.empty() || des2.empty()) return;

        cv::BFMatcher matcher(cv::NORM_HAMMING, true);
        std::vector<cv::DMatch> matches;
        matcher.match(des1, des2, matches);
        if (matches.size() < 5) return;

        std::sort(matches.begin(), matches.end(),
                  [](const cv::DMatch& a, const cv::DMatch& b) { return a.distance < b.distance; });

        std::vector<cv::Vec3d> p1, p2;
        p1.reserve(90);
        p2.reserve(90);
        const float max_ham = use_coaster_orb ? 58.0f : 52.0f;
        for (const auto& m : matches) {
            if (m.distance > max_ham) continue;
            const cv::Point2f& u1 = kp1[m.queryIdx].pt;
            const cv::Point2f& u2 = kp2[m.trainIdx].pt;
            const double z1 = depthAtMedian(_last_snap_depth, static_cast<int>(std::round(u1.x)), static_cast<int>(std::round(u1.y)), dscale);
            const double z2 = depthAtMedian(depth_z16, static_cast<int>(std::round(u2.x)), static_cast<int>(std::round(u2.y)), dscale);
            if (z1 < 0.12 || z2 < 0.12) continue;
            const cv::Vec3d q1((u1.x - cx) * z1 / fx, (u1.y - cy) * z1 / fy, z1);
            const cv::Vec3d q2((u2.x - cx) * z2 / fx, (u2.y - cy) * z2 / fy, z2);
            const double disp = cv::norm(q2 - q1);
            if (disp < 0.005) ++out_stationary_pairs;
            if (exclude_stationary && disp < 0.005) continue;
            p1.push_back(q1);
            p2.push_back(q2);
            if (p1.size() >= 90) break;
        }
        out_pairs = static_cast<int>(p1.size());
        if (p1.size() < 5) return;

        std::vector<int> best_inliers;
        double best_err_sum = 1e9;
        cv::Matx33d best_R = cv::Matx33d::eye();
        cv::Vec3d best_t(0.0, 0.0, 0.0);
        const int N = static_cast<int>(p1.size());

        if (!exclude_stationary) {
            double err_sum_id = 0.0;
            for (int k = 0; k < N; ++k) {
                const double err = cv::norm(p1[k] - p2[k]);
                if (err < 0.008) {
                    best_inliers.push_back(k);
                    err_sum_id += err;
                }
            }
            if (!best_inliers.empty()) {
                best_err_sum = err_sum_id;
            }
        }

        uint32_t rng = 0x12345678u;
        auto nextIdx = [&]() -> int {
            rng ^= rng << 13;
            rng ^= rng >> 17;
            rng ^= rng << 5;
            return static_cast<int>(rng % static_cast<uint32_t>(N));
        };

        for (int it = 0; it < 120; ++it) {
            const int i0 = nextIdx(), i1 = nextIdx(), i2 = nextIdx();
            if (i0 == i1 || i1 == i2 || i0 == i2) continue;
            const cv::Vec3d e01_1 = p1[i1] - p1[i0];
            const cv::Vec3d e12_1 = p1[i2] - p1[i1];
            const cv::Vec3d e20_1 = p1[i0] - p1[i2];
            const double d01_1 = cv::norm(e01_1), d12_1 = cv::norm(e12_1), d20_1 = cv::norm(e20_1);
            const double d01_2 = cv::norm(p2[i1] - p2[i0]);
            const double d12_2 = cv::norm(p2[i2] - p2[i1]);
            const double d20_2 = cv::norm(p2[i0] - p2[i2]);
            if (std::min({d01_1, d12_1, d20_1, d01_2, d12_2, d20_2}) < 0.006) continue;
            if (std::abs(d01_1 - d01_2) > 0.011 ||
                std::abs(d12_1 - d12_2) > 0.011 ||
                std::abs(d20_1 - d20_2) > 0.011) {
                continue;
            }
            const double max_side = std::max({d01_1, d12_1, d20_1});
            const double alt = cv::norm(e01_1.cross(p1[i2] - p1[i0])) / max_side;
            if (alt < 0.0045) continue;

            cv::Matx33d R;
            cv::Vec3d t;
            if (!solveKabsch3D({p1[i0], p1[i1], p1[i2]}, {p2[i0], p2[i1], p2[i2]}, R, t)) continue;
            std::vector<int> inl;
            double err_sum = 0.0;
            for (int k = 0; k < N; ++k) {
                const double err = cv::norm(R * p1[k] + t - p2[k]);
                if (err < 0.012) {
                    inl.push_back(k);
                    err_sum += err;
                }
            }
            if (inl.size() > best_inliers.size() ||
                (inl.size() == best_inliers.size() && err_sum < best_err_sum)) {
                best_inliers = std::move(inl);
                best_err_sum = err_sum;
                best_R = R;
                best_t = t;
            }
        }
        const size_t min_inl = use_coaster_orb ? 4 : 5;
        if (best_inliers.size() < min_inl) return;

        std::vector<cv::Vec3d> s_inl, d_inl;
        s_inl.reserve(best_inliers.size());
        d_inl.reserve(best_inliers.size());
        cv::Vec3d mu_s(0.0, 0.0, 0.0), mu_d(0.0, 0.0, 0.0);
        for (int idx : best_inliers) {
            s_inl.push_back(p1[idx]);
            d_inl.push_back(p2[idx]);
            mu_s += p1[idx];
            mu_d += p2[idx];
        }
        const double inv_inl = 1.0 / static_cast<double>(best_inliers.size());
        mu_s *= inv_inl;
        mu_d *= inv_inl;
        if (!solveKabsch3D(s_inl, d_inl, best_R, best_t)) return;

        out_R = best_R;
        out_t = best_t;
        const double tr = std::clamp(0.5 * (best_R(0, 0) + best_R(1, 1) + best_R(2, 2) - 1.0), -1.0, 1.0);
        out_rot_deg = std::acos(tr) * 180.0 / 3.14159265358979323846;
        out_trans_m = cv::norm(mu_d - mu_s);
        out_inliers = static_cast<int>(best_inliers.size());
        out_ok = true;
    };

    // 1. Strictly foreground-only motion / turnover (never diluted by stationary desk!)
    int kp_fg_prev = 0, kp_fg_curr = 0, fg_pairs = 0, fg_stat_pairs = 0;
    cv::Matx33d fg_R = cv::Matx33d::eye();
    cv::Vec3d fg_t(0.0, 0.0, 0.0);
    runOrbKabsch(_last_snap_mask, fg_mask, res.fg_kabsch_ok, res.fg_rot_deg, res.fg_trans_m,
                 kp_fg_prev, kp_fg_curr, fg_pairs, res.fg_inliers, fg_stat_pairs, fg_R, fg_t);
    res.fg_turnover = (kp_fg_prev >= 18 && kp_fg_curr >= 18 && fg_pairs < 4);

    // 2. Background-only camera orbit estimation strictly on tabletop plane (ignore moving people/background behind desk)
    if (has_table) {
        cv::Mat dil1, dil2, bg1, bg2;
        const cv::Mat k9 = cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(9, 9));
        cv::dilate(_last_snap_mask, dil1, k9);
        cv::dilate(fg_mask, dil2, k9);
        auto buildTableBgMask = [&](const cv::Mat& dil_fg, const cv::Mat& dep, bool tbl_ok, const cv::Vec4d& pl) -> cv::Mat {
            cv::Mat bg = cv::Mat::zeros(dep.size(), CV_8U);
            if (!tbl_ok) return bg;
            for (int y = 0; y < dep.rows; ++y) {
                const uint8_t* df = dil_fg.ptr<uint8_t>(y);
                const uint16_t* dr = dep.ptr<uint16_t>(y);
                uint8_t* out = bg.ptr<uint8_t>(y);
                for (int x = 0; x < dep.cols; ++x) {
                    if (df[x]) continue;
                    const double z = static_cast<double>(dr[x]) * dscale;
                    if (z < 0.14 || z > 0.68) continue;
                    const double px = (x - cx) * z / fx;
                    const double py = (y - cy) * z / fy;
                    if (std::abs(pl[0] * px + pl[1] * py + pl[2] * z + pl[3]) <= 0.018) {
                        out[x] = 255;
                    }
                }
            }
            return bg;
        };
        bg1 = buildTableBgMask(dil1, _last_snap_depth, _last_snap_has_table, _last_snap_plane);
        bg2 = buildTableBgMask(dil2, depth_z16, has_table, curr_plane);
        bool bg_ok = false;
        double bg_rot = 0.0, bg_tr = 0.0;
        int bg_kp1 = 0, bg_kp2 = 0, bg_pairs = 0, bg_inl = 0, bg_stat_pairs = 0;
        cv::Matx33d bg_R = cv::Matx33d::eye();
        cv::Vec3d bg_t(0.0, 0.0, 0.0);
        runOrbKabsch(bg1, bg2, bg_ok, bg_rot, bg_tr, bg_kp1, bg_kp2, bg_pairs, bg_inl, bg_stat_pairs, bg_R, bg_t);
        if (bg_ok && bg_inl >= 10 && (bg_inl * 2 > bg_stat_pairs)) {
            res.bg_kabsch_ok = true;
            res.bg_rot_deg = bg_rot;
            res.bg_trans_m = bg_tr;
            res.bg_inliers = bg_inl;
        }

        // 3. Co-rotating textured coaster ring (~7.5 cm around base on table) when camera & outer desk are stationary
        if (_last_snap_has_table && (!res.bg_kabsch_ok || res.bg_rot_deg < 4.0)) {
            auto buildCoasterRing = [&](const cv::Mat& m_fg, const cv::Mat& dep, const cv::Vec4d& pl, double z_med) -> cv::Mat {
                cv::Vec3d c_fg(0.0, 0.0, 0.0);
                int n_fg = 0;
                for (int y = 0; y < dep.rows; y += 2) {
                    const uint8_t* mr = m_fg.ptr<uint8_t>(y);
                    const uint16_t* dr = dep.ptr<uint16_t>(y);
                    for (int x = 0; x < dep.cols; x += 2) {
                        if (!mr[x]) continue;
                        const double z = static_cast<double>(dr[x]) * dscale;
                        if (z < 0.12 || z > 1.10) continue;
                        c_fg += cv::Vec3d((x - cx) * z / fx, (y - cy) * z / fy, z);
                        ++n_fg;
                    }
                }
                if (n_fg > 0) c_fg *= (1.0 / static_cast<double>(n_fg));
                else c_fg = cv::Vec3d(0.0, 0.0, std::max(0.18, z_med));
                const cv::Vec3d n_p = safeNormalize(cv::Vec3d(pl[0], pl[1], pl[2]), cv::Vec3d(0.0, -1.0, 0.0));
                const cv::Vec3d p_base = c_fg - (n_p.dot(c_fg) + pl[3]) * n_p;

                const int r_px = std::clamp(static_cast<int>(std::round(0.085 * fx / std::max(0.18, z_med))), 16, 130);
                cv::Mat d_outer, d_inner, ring_2d;
                cv::dilate(m_fg, d_outer, cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(2 * r_px + 1, 2 * r_px + 1)));
                cv::dilate(m_fg, d_inner, cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(9, 9)));
                cv::subtract(d_outer, d_inner, ring_2d);
                cv::Mat ring = cv::Mat::zeros(dep.size(), CV_8U);
                for (int y = 0; y < dep.rows; ++y) {
                    const uint8_t* r2 = ring_2d.ptr<uint8_t>(y);
                    const uint16_t* dr = dep.ptr<uint16_t>(y);
                    uint8_t* out = ring.ptr<uint8_t>(y);
                    for (int x = 0; x < dep.cols; ++x) {
                        if (!r2[x]) continue;
                        const double z = static_cast<double>(dr[x]) * dscale;
                        if (z < 0.12 || z > 1.10) continue;
                        const double px = (x - cx) * z / fx;
                        const double py = (y - cy) * z / fy;
                        if (std::abs(pl[0] * px + pl[1] * py + pl[2] * z + pl[3]) <= 0.010 &&
                            cv::norm(cv::Vec3d(px, py, z) - p_base) <= 0.102) {
                            out[x] = 255;
                        }
                    }
                }
                return ring;
            };
            const cv::Mat coast1 = buildCoasterRing(_last_snap_mask, _last_snap_depth, _last_snap_plane, _last_snap_median_z);
            const cv::Mat coast2 = buildCoasterRing(fg_mask, depth_z16, curr_plane, median_depth_m);
            bool c_ok = false;
            double c_rot = 0.0, c_tr = 0.0;
            int c_kp1 = 0, c_kp2 = 0, c_pairs = 0, c_inliers = 0, c_stat_pairs = 0;
            cv::Matx33d c_R = cv::Matx33d::eye();
            cv::Vec3d c_t(0.0, 0.0, 0.0);
            runOrbKabsch(coast1, coast2, c_ok, c_rot, c_tr, c_kp1, c_kp2, c_pairs, c_inliers,
                         c_stat_pairs, c_R, c_t, true, true);
            const cv::Vec3d n_tbl = safeNormalize(cv::Vec3d(curr_plane[0], curr_plane[1], curr_plane[2]), cv::Vec3d(0.0, -1.0, 0.0));
            const cv::Vec3d p_base2 = obj_vis_centroid - (n_tbl.dot(obj_vis_centroid) + curr_plane[3]) * n_tbl;
            const double axis_align = n_tbl.dot(c_R * n_tbl);
            const double pivot_shift = (cv::norm(obj_vis_centroid) > 0.05) ? cv::norm(c_R * p_base2 + c_t - p_base2) : 0.0;
            if (c_ok && c_inliers >= 5 && c_rot >= 14.0 &&
                (c_inliers * 3 > c_stat_pairs) && (axis_align >= 0.86) && (pivot_shift <= 0.048)) {
                res.coaster_kabsch_ok = true;
                res.coaster_rot_deg = c_rot;
            }
        }
    }
    return res;
}

bool SmartKeyframeCollector::detectAxisymmetricLowTexture(const cv::Mat& gray,
                                                          const cv::Mat& depth_z16,
                                                          const SegmentationResult& seg,
                                                          const CameraIntrinsics& intr) const {
    if (!seg.detected || !seg.has_table || seg.lifted_in_hand || seg.fg_mask_full.empty() || gray.empty() || depth_z16.empty()) {
        return false;
    }
    const double ex = seg.obb_half_extents[0], ey = seg.obb_half_extents[1];
    const double aspect = std::max(ex, ey) / std::max(0.008, std::min(ex, ey));
    if (aspect > 1.20) return false;

    cv::Mat inner_fg;
    const int er_sz = (std::min(gray.cols, gray.rows) >= 400) ? 9 : 5;
    cv::erode(seg.fg_mask_full, inner_fg, cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(er_sz, er_sz)));
    const int min_inner_px = (std::min(gray.cols, gray.rows) >= 400) ? 120 : 60;
    if (cv::countNonZero(inner_fg) < min_inner_px) return false;

    // Require low internal ORB texture inside the object body (excluding rim/coaster silhouette)
    auto orb = cv::ORB::create(120, 1.2f, 3);
    std::vector<cv::KeyPoint> kps;
    orb->detect(gray, kps, inner_fg);
    if (static_cast<int>(kps.size()) >= 14) return false;

    // Build orthonormal basis with +Z along tabletop normal
    const cv::Vec3d n_tbl = safeNormalize(
        cv::Vec3d(seg.plane_abcd[0], seg.plane_abcd[1], seg.plane_abcd[2]),
        cv::Vec3d(0.0, -1.0, 0.0));
    const cv::Vec3d tmp_ax = (std::abs(n_tbl[0]) < 0.8) ? cv::Vec3d(1.0, 0.0, 0.0) : cv::Vec3d(0.0, 1.0, 0.0);
    const cv::Vec3d u_ax = safeNormalize(tmp_ax.cross(n_tbl), cv::Vec3d(1.0, 0.0, 0.0));
    const cv::Vec3d v_ax = safeNormalize(n_tbl.cross(u_ax), cv::Vec3d(0.0, 1.0, 0.0));

    const double fx = intr.fx, fy = intr.fy;
    const double cx = intr.principalX(), cy = intr.principalY();
    const double dscale = intr.depth_scale > 0.0 ? intr.depth_scale : 0.001;
    const double H_obj = std::max(0.025, 2.0 * seg.obb_half_extents[2]);

    struct NormalSample2D {
        double px, py;
        double tx, ty;
        double hz;
    };
    std::vector<NormalSample2D> nsamps;
    nsamps.reserve(800);

    cv::Mat z_f(depth_z16.size(), CV_32F, cv::Scalar(0.0f));
    cv::Mat w_f(depth_z16.size(), CV_32F, cv::Scalar(0.0f));
    for (int y = 0; y < depth_z16.rows; ++y) {
        const uint16_t* dr = depth_z16.ptr<uint16_t>(y);
        float* zrow = z_f.ptr<float>(y);
        float* wrow = w_f.ptr<float>(y);
        for (int x = 0; x < depth_z16.cols; ++x) {
            const double z = intr.compensateDepthM(static_cast<double>(dr[x]) * dscale);
            if (z >= 0.12 && z <= 1.15) {
                zrow[x] = static_cast<float>(z);
                wrow[x] = 1.0f;
            }
        }
    }
    cv::Mat z_blur, w_blur;
    cv::GaussianBlur(z_f, z_blur, cv::Size(5, 5), 1.15);
    cv::GaussianBlur(w_f, w_blur, cv::Size(5, 5), 1.15);

    auto backproj = [&](int u, int v, cv::Vec3d& out_p) -> bool {
        if (u < 0 || u >= depth_z16.cols || v < 0 || v >= depth_z16.rows) return false;
        const float w = w_blur.at<float>(v, u);
        if (w <= 0.35f) return false;
        const double z = static_cast<double>(z_blur.at<float>(v, u)) / static_cast<double>(w);
        if (z < 0.12 || z > 1.15) return false;
        out_p = cv::Vec3d((u - cx) * z / fx, (v - cy) * z / fy, z);
        return true;
    };

    const int step = 2;
    const int dpx = (std::min(gray.cols, gray.rows) >= 400) ? 3 : 2;
    const cv::Rect bb = seg.bbox_full & cv::Rect(dpx, dpx, depth_z16.cols - 2 * dpx, depth_z16.rows - 2 * dpx);
    for (int y = bb.y; y < bb.y + bb.height; y += step) {
        const uint8_t* mrow = inner_fg.ptr<uint8_t>(y);
        for (int x = bb.x; x < bb.x + bb.width; x += step) {
            if (!mrow[x]) continue;
            cv::Vec3d p, pl, pr, pu, pd;
            if (!backproj(x, y, p) || !backproj(x - dpx, y, pl) || !backproj(x + dpx, y, pr) ||
                !backproj(x, y - dpx, pu) || !backproj(x, y + dpx, pd)) continue;
            if (std::abs(pr[2] - pl[2]) > 0.008 || std::abs(pd[2] - pu[2]) > 0.008) continue;

            const double h_tbl = n_tbl.dot(p) + seg.plane_abcd[3];
            if (h_tbl < 0.15 * H_obj || h_tbl > 0.85 * H_obj) continue;

            cv::Vec3d n3 = (pr - pl).cross(pd - pu);
            const double nn = cv::norm(n3);
            if (nn < 1e-8) continue;
            n3 /= nn;
            if (n3.dot(-p) < 0.0) n3 = -n3;

            const double nx_t = u_ax.dot(n3);
            const double ny_t = v_ax.dot(n3);
            const double n_xy = std::hypot(nx_t, ny_t);
            if (n_xy < 0.55) continue;

            const double tx = -ny_t / n_xy;
            const double ty = nx_t / n_xy;
            nsamps.push_back(NormalSample2D{u_ax.dot(p), v_ax.dot(p), tx, ty, h_tbl});
        }
    }
    if (nsamps.size() < 45) return false;

    // 2x2 least-squares normal-line intersection + eigenvalue check rejecting planar faces
    double a00 = 0.0, a01 = 0.0, a11 = 0.0, b0 = 0.0, b1 = 0.0;
    for (const auto& s : nsamps) {
        const double t_dot_p = s.tx * s.px + s.ty * s.py;
        a00 += s.tx * s.tx;
        a01 += s.tx * s.ty;
        a11 += s.ty * s.ty;
        b0 += t_dot_p * s.tx;
        b1 += t_dot_p * s.ty;
    }
    const double det = a00 * a11 - a01 * a01;
    const double tr = a00 + a11;
    const double disc = std::sqrt(std::max(0.0, (a00 - a11) * (a00 - a11) + 4.0 * a01 * a01));
    const double eig_max = 0.5 * (tr + disc);
    const double eig_min = 0.5 * (tr - disc);
    if (det <= 1e-10 || eig_max <= 1e-10 || (eig_min / eig_max) < 0.07) {
        return false;
    }

    const double cx_0 = (b0 * a11 - b1 * a01) / det;
    const double cy_0 = (a00 * b1 - a01 * b0) / det;

    std::vector<double> d_perp, radii;
    d_perp.reserve(nsamps.size());
    radii.reserve(nsamps.size());
    constexpr int kNumSlices = 8;
    const double h_min_s = 0.15 * H_obj;
    const double h_span_s = std::max(0.010, 0.70 * H_obj);
    std::array<std::vector<double>, kNumSlices> slice_radii;

    for (const auto& s : nsamps) {
        const double dx = s.px - cx_0;
        const double dy = s.py - cy_0;
        d_perp.push_back(std::abs(s.tx * dx + s.ty * dy));
        const double r = std::hypot(dx, dy);
        radii.push_back(r);
        const int bi = std::clamp(
            static_cast<int>(std::floor((s.hz - h_min_s) / h_span_s * kNumSlices)),
            0, kNumSlices - 1);
        slice_radii[bi].push_back(r);
    }

    std::vector<double> slice_rmses;
    slice_rmses.reserve(kNumSlices);
    for (int bi = 0; bi < kNumSlices; ++bi) {
        auto& sr = slice_radii[bi];
        if (sr.size() < 6) continue;
        const size_t smid = sr.size() / 2;
        std::nth_element(sr.begin(), sr.begin() + smid, sr.end());
        const double r_smed = sr[smid];
        double sq_sum = 0.0;
        for (double rv : sr) {
            const double dr = rv - r_smed;
            sq_sum += dr * dr;
        }
        slice_rmses.push_back(std::sqrt(sq_sum / static_cast<double>(sr.size())));
    }
    const int min_req_slices = (H_obj < 0.045) ? 2 : 3;
    if (static_cast<int>(slice_rmses.size()) < min_req_slices) return false;

    std::sort(slice_rmses.begin(), slice_rmses.end());
    const double med_slice_rmse = slice_rmses[slice_rmses.size() / 2];
    const double p85_slice_rmse = slice_rmses[std::min(slice_rmses.size() - 1, (slice_rmses.size() * 85) / 100)];

    const size_t mid = d_perp.size() / 2;
    std::nth_element(d_perp.begin(), d_perp.begin() + mid, d_perp.end());
    std::nth_element(radii.begin(), radii.begin() + mid, radii.end());
    const double r_med = radii[mid];
    if (r_med < 0.012 || r_med > 0.16) return false;
    return (d_perp[mid] <= std::max(0.0046, 0.16 * r_med)) &&
           (med_slice_rmse <= std::max(0.0028, 0.075 * r_med)) &&
           (p85_slice_rmse <= std::max(0.0038, 0.105 * r_med));
}

void SmartKeyframeCollector::inspectTopCavityGeometry(const cv::Mat& depth_z16,
                                                      const SegmentationResult& seg,
                                                      const CameraIntrinsics& intr,
                                                      double depth_scale,
                                                      bool& out_open_rim,
                                                      bool& out_deep_cavity) const {
    out_open_rim = false;
    out_deep_cavity = false;
    if (!seg.detected || !seg.has_table || seg.hand_ratio >= 0.05 || !intr.valid() ||
        depth_scale <= 0.0 || depth_z16.empty() || seg.fg_mask_full.empty()) {
        return;
    }

    const double nn = std::sqrt(seg.plane_abcd[0] * seg.plane_abcd[0] +
                                seg.plane_abcd[1] * seg.plane_abcd[1] +
                                seg.plane_abcd[2] * seg.plane_abcd[2]);
    if (nn < 1e-8) return;
    const cv::Vec3d n_tbl(seg.plane_abcd[0] / nn, seg.plane_abcd[1] / nn, seg.plane_abcd[2] / nn);
    const double d_tbl = seg.plane_abcd[3] / nn;

    const double fx = intr.fx, fy = intr.fy, cx = intr.principalX(), cy = intr.principalY();
    const int W = depth_z16.cols, H = depth_z16.rows;

    struct SurfSample {
        cv::Vec3d p;
        cv::Vec3d n;
        cv::Vec3d p_lat;
        double h;
    };
    std::vector<SurfSample> samples;
    samples.reserve(2500);

    auto readPt = [&](int x, int y, cv::Vec3d& p_out) -> bool {
        if (x < 0 || x >= W || y < 0 || y >= H) return false;
        const double z = static_cast<double>(depth_z16.at<uint16_t>(y, x)) * depth_scale;
        if (z < 0.10 || z > 1.10) return false;
        p_out = cv::Vec3d((x - cx) * z / fx, (y - cy) * z / fy, z);
        return true;
    };

    for (int y = 2; y < H - 2; y += 2) {
        const uint8_t* mr = seg.fg_mask_full.ptr<uint8_t>(y);
        for (int x = 2; x < W - 2; x += 2) {
            if (!mr[x]) continue;
            cv::Vec3d p, px0, px1, py0, py1;
            if (!readPt(x, y, p)) continue;
            if (!readPt(x - 2, y, px0) || !readPt(x + 2, y, px1) ||
                !readPt(x, y - 2, py0) || !readPt(x, y + 2, py1)) {
                continue;
            }
            const cv::Vec3d cr = (py1 - py0).cross(px1 - px0);
            const double cn = cv::norm(cr);
            if (cn < 1e-8) continue;
            cv::Vec3d n = cr / cn;
            if (n.dot(-p) < 0.0) n = -n;
            const double h = n_tbl.dot(p) + d_tbl;
            samples.push_back({p, n, p - h * n_tbl, h});
        }
    }
    if (samples.size() < 80) return;

    std::vector<double> hs;
    hs.reserve(samples.size());
    for (const auto& s : samples) hs.push_back(s.h);
    const size_t idx_top = std::min(hs.size() - 1, (hs.size() * 985) / 1000);
    std::nth_element(hs.begin(), hs.begin() + idx_top, hs.end());
    const double h_top = hs[idx_top];
    if (h_top < 0.025) return;

    std::vector<size_t> top_band;
    top_band.reserve(samples.size() / 4);
    for (size_t i = 0; i < samples.size(); ++i) {
        if (samples[i].h >= h_top - 0.007) top_band.push_back(i);
    }
    if (top_band.size() < 15) return;

    std::vector<double> tx, ty, tz, tz_cam;
    tx.reserve(top_band.size());
    ty.reserve(top_band.size());
    tz.reserve(top_band.size());
    tz_cam.reserve(top_band.size());
    for (size_t i : top_band) {
        tx.push_back(samples[i].p_lat[0]);
        ty.push_back(samples[i].p_lat[1]);
        tz.push_back(samples[i].p_lat[2]);
        tz_cam.push_back(samples[i].p[2]);
    }
    const size_t tmid = top_band.size() / 2;
    std::nth_element(tx.begin(), tx.begin() + tmid, tx.end());
    std::nth_element(ty.begin(), ty.begin() + tmid, ty.end());
    std::nth_element(tz.begin(), tz.begin() + tmid, tz.end());
    const cv::Vec3d c_top(tx[tmid], ty[tmid], tz[tmid]);

    const size_t z20_idx = std::min(tz_cam.size() - 1, tz_cam.size() / 5);
    std::nth_element(tz_cam.begin(), tz_cam.begin() + z20_idx, tz_cam.end());
    const double z_front_lip = tz_cam[z20_idx];

    std::vector<double> r_top;
    r_top.reserve(top_band.size());
    for (size_t i : top_band) {
        r_top.push_back(cv::norm(samples[i].p_lat - c_top));
    }
    const size_t r88_idx = std::min(r_top.size() - 1, (r_top.size() * 88) / 100);
    std::nth_element(r_top.begin(), r_top.begin() + r88_idx, r_top.end());
    const double r_rim = r_top[r88_idx];
    if (r_rim < 0.015) return;

    int upward_cap = 0;
    int deep_concave = 0;
    for (const auto& s : samples) {
        const cv::Vec3d rad = s.p_lat - c_top;
        const double r_xy = cv::norm(rad);
        const double n_up = s.n.dot(n_tbl);
        if (r_xy < 0.58 * r_rim && s.h >= h_top - 0.009 && n_up > 0.65) {
            ++upward_cap;
        }
        if (r_xy < 0.82 * r_rim && s.h > 0.006 && s.h < h_top - 0.012 && s.p[2] > z_front_lip + 0.008) {
            const cv::Vec3d rad_dir = (r_xy > 1e-6) ? (rad / r_xy) : cv::Vec3d(0.0, 0.0, 0.0);
            const cv::Vec3d n_lat = s.n - n_up * n_tbl;
            const double rad_ndot = rad_dir.dot(n_lat);
            if (rad_ndot < -0.25 || (n_up > 0.70 && s.h < h_top - 0.018)) {
                ++deep_concave;
            }
        }
    }

    const int cap_limit = std::max(12, static_cast<int>(top_band.size() / 5));
    if (upward_cap < cap_limit) {
        const cv::Vec3d ref_ax = (std::abs(n_tbl[0]) < 0.82) ? cv::Vec3d(1.0, 0.0, 0.0) : cv::Vec3d(0.0, 1.0, 0.0);
        const cv::Vec3d u_t = safeNormalize(ref_ax.cross(n_tbl), cv::Vec3d(1.0, 0.0, 0.0));
        const cv::Vec3d v_t = safeNormalize(n_tbl.cross(u_t), cv::Vec3d(0.0, 1.0, 0.0));
        int probe_total = 0;
        int probe_deep = 0;
        for (int iy = -2; iy <= 2; ++iy) {
            for (int ix = -2; ix <= 2; ++ix) {
                const double gx = 0.20 * r_rim * ix;
                const double gy = 0.20 * r_rim * iy;
                if (std::hypot(gx, gy) > 0.50 * r_rim) continue;
                const cv::Vec3d p_test = c_top + h_top * n_tbl + gx * u_t + gy * v_t;
                if (p_test[2] <= 0.10) continue;
                const int u = static_cast<int>(std::round(p_test[0] * fx / p_test[2] + cx));
                const int v = static_cast<int>(std::round(p_test[1] * fy / p_test[2] + cy));
                if (u < 0 || u >= W || v < 0 || v >= H) continue;
                const double z_meas = depthAtMedian(depth_z16, u, v, depth_scale);
                if (z_meas > 0.10) {
                    ++probe_total;
                    if (z_meas > p_test[2] + 0.010) {
                        ++probe_deep;
                    }
                }
            }
        }
        out_open_rim = (probe_total >= 4 && probe_deep * 4 >= probe_total);
    }
    out_deep_cavity = out_open_rim && (deep_concave >= 15);
}

void SmartKeyframeCollector::writeIntrinsicsLocked(const CameraIntrinsics& intr) const {
    if (_session_dir.empty() || !intr.valid()) return;
    const double dscale_inv = (intr.depth_scale > 1e-9) ? (1.0 / intr.depth_scale) : 1000.0;
    std::ofstream ofs(fs::path(_session_dir) / "intrinsics.json");
    if (!ofs.is_open()) return;
    ofs << std::fixed << std::setprecision(6)
        << "{\n"
        << "  \"width\": " << intr.width << ",\n"
        << "  \"height\": " << intr.height << ",\n"
        << "  \"fx\": " << intr.fx << ",\n"
        << "  \"fy\": " << intr.fy << ",\n"
        << "  \"cx\": " << intr.principalX() << ",\n"
        << "  \"cy\": " << intr.principalY() << ",\n"
        << "  \"depth_scale\": " << dscale_inv << "\n"
        << "}\n";
}

void SmartKeyframeCollector::writeManifestLocked() const {
    if (_session_dir.empty()) return;
    const fs::path tmp_path = fs::path(_session_dir) / "smart_manifest.json.tmp";
    const fs::path dst_path = fs::path(_session_dir) / "smart_manifest.json";
    std::ofstream ofs(tmp_path);
    if (!ofs.is_open()) return;

    ofs << std::fixed << std::setprecision(6) << "{\n";
    ofs << "  \"version\": 1,\n";
    ofs << "  \"pass1_count\": " << _pass1_count << ",\n";
    ofs << "  \"pass2_count\": " << _pass2_count << ",\n";
    ofs << "  \"keyframes\": [\n";
    for (size_t i = 0; i < _snaps.size(); ++i) {
        const auto& k = _snaps[i];
        ofs << "    {\n"
            << "      \"id\": " << k.id << ",\n"
            << "      \"filename\": \"" << k.filename << "\",\n"
            << "      \"pass_id\": " << k.pass_id << ",\n"
            << "      \"has_table\": " << (k.has_table ? "true" : "false") << ",\n"
            << "      \"plane_abcd\": [" << k.plane_abcd[0] << ", " << k.plane_abcd[1]
            << ", " << k.plane_abcd[2] << ", " << k.plane_abcd[3] << "],\n"
            << "      \"hand_detected\": " << (k.hand_detected ? "true" : "false") << ",\n"
            << "      \"hand_ratio\": " << k.hand_ratio << ",\n"
            << "      \"sharpness\": " << k.sharpness << ",\n"
            << "      \"centroid_cam\": [" << k.centroid_cam[0] << ", " << k.centroid_cam[1] << ", " << k.centroid_cam[2] << "],\n"
            << "      \"obb_half_extents\": [" << k.obb_half_extents[0] << ", " << k.obb_half_extents[1] << ", " << k.obb_half_extents[2] << "]\n"
            << "    }" << (i + 1 < _snaps.size() ? "," : "") << "\n";
    }
    ofs << "  ]\n}\n";
    ofs.close();
    std::error_code ec;
    fs::rename(tmp_path, dst_path, ec);
}

void SmartKeyframeCollector::saveKeyframeLocked(const RgbdFrame& frame,
                                                  const SegmentationResult& seg,
                                                  const cv::Mat& app_sig,
                                                  const cv::Mat& geom_sig,
                                                  double sharpness,
                                                  bool counts_as_distinct,
                                                  SmartFrameStatus& out_st) {
    if (_session_dir.empty()) return;
    if (!_intrinsics_written && frame.intrinsics.valid()) {
        _intrinsics = frame.intrinsics;
        writeIntrinsicsLocked(frame.intrinsics);
        _intrinsics_written = true;
    }

    const int id = static_cast<int>(_snaps.size());
    char fname_buf[32];
    std::snprintf(fname_buf, sizeof(fname_buf), "%06d.png", id);
    const std::string fname(fname_buf);

    cv::imwrite((fs::path(_session_dir) / "rgb" / fname).string(), frame.rgb);
    cv::imwrite((fs::path(_session_dir) / "depth_raw" / fname).string(), frame.depth_z16);
    cv::imwrite((fs::path(_session_dir) / "init_masks" / fname).string(), seg.fg_mask_full);

    SnappedMeta meta;
    meta.id = id;
    meta.pass_id = _active_pass;
    meta.filename = fname;
    meta.has_table = seg.has_table;
    meta.plane_abcd = seg.plane_abcd;
    meta.hand_detected = seg.hand_detected;
    meta.hand_ratio = seg.hand_ratio;
    meta.sharpness = sharpness;
    meta.centroid_cam = seg.centroid_cam;
    meta.obb_half_extents = seg.obb_half_extents;
    meta.obb_R_cam = seg.obb_R_cam;
    meta.app_sig = app_sig;
    meta.geom_sig = geom_sig;
    meta.valid_depth_pts = seg.valid_depth_pts;
    meta.counts_as_distinct = counts_as_distinct;
    if (seg.has_table) {
        const double nn = std::sqrt(seg.plane_abcd[0] * seg.plane_abcd[0] +
                                    seg.plane_abcd[1] * seg.plane_abcd[1] +
                                    seg.plane_abcd[2] * seg.plane_abcd[2]);
        if (nn > 1e-8) {
            meta.cam_elev_deg = std::asin(std::clamp(std::abs(seg.plane_abcd[2]) / nn, 0.0, 1.0))
                              * 180.0 / 3.14159265358979323846;
        }
    }
    meta.bg_moved = (_last_bg_rot_deg >= 14.0);
    _last_bg_rot_deg = 0.0;
    const double ds = (frame.depth_scale > 0.0) ? frame.depth_scale : frame.intrinsics.depth_scale;
    inspectTopCavityGeometry(frame.depth_z16, seg, frame.intrinsics, ds, meta.open_rim_cand, meta.sees_deep_cavity);
    _snaps.push_back(std::move(meta));

    if (_active_pass == 1 && out_st.axisymmetric_low_texture && _distinct_p1 <= 1) {
        _ever_axisym_p1 = true;
    }
    if (seg.has_table && !seg.hand_detected && !seg.lifted_in_hand) {
        const double h_cur = 2.0 * seg.obb_half_extents[2];
        const double xy_cur = 2.0 * std::max(seg.obb_half_extents[0], seg.obb_half_extents[1]);
        const int px_cur = cv::countNonZero(seg.fg_mask_full);
        if (_ref_obj_height_m <= 0.0) {
            _ref_obj_height_m = h_cur;
            _ref_obj_max_xy_m = xy_cur;
            _ref_obj_mask_px = px_cur;
        } else if (h_cur <= _ref_obj_height_m * 1.18 + 0.008) {
            _ref_obj_height_m = 0.80 * _ref_obj_height_m + 0.20 * h_cur;
            _ref_obj_max_xy_m = 0.80 * _ref_obj_max_xy_m + 0.20 * xy_cur;
            _ref_obj_mask_px = static_cast<int>(std::round(0.80 * _ref_obj_mask_px + 0.20 * px_cur));
        }
    }
    recomputeReadinessLocked();

    _last_snap_gray = cv::Mat();
    cv::cvtColor(frame.rgb, _last_snap_gray, cv::COLOR_BGR2GRAY);
    _last_snap_depth = frame.depth_z16.clone();
    _last_snap_mask = seg.fg_mask_full.clone();
    _last_snap_has_table = seg.has_table;
    _last_snap_plane = seg.plane_abcd;
    _last_snap_median_z = (seg.median_depth_m > 0.10) ? seg.median_depth_m : 0.35;
    _last_snap_obb_R = seg.obb_R_cam;
    _last_snap_extents = seg.obb_half_extents;
    _last_snap_pass = _active_pass;
    _frames_since_snap = 0;

    writeManifestLocked();
    out_st.just_snapped = true;
}

SmartFrameStatus SmartKeyframeCollector::processFrame(const RgbdFrame& frame) {
    SmartFrameStatus st;
    if (!frame.valid() || frame.rgb.empty()) return st;

    const SegmentationResult seg = segmentZeroClick(frame);

    cv::Mat gray, small_gray;
    cv::cvtColor(frame.rgb, gray, cv::COLOR_BGR2GRAY);
    cv::resize(gray, small_gray, cv::Size(160, 120), 0.0, 0.0, cv::INTER_AREA);

    const double sharpness = computeSharpnessBgr(
        frame.rgb, seg.detected ? seg.bbox_full : cv::Rect(frame.rgb.cols / 4, frame.rgb.rows / 4, frame.rgb.cols / 2, frame.rgb.rows / 2));

    std::lock_guard<std::mutex> lk(_mtx);

    // Measure pixel motion inside the object ROI so background arm/window flicker cannot break steadiness
    cv::Rect small_roi(40, 30, 80, 60);
    if (seg.detected) {
        const double sx = 160.0 / static_cast<double>(frame.rgb.cols);
        const double sy = 120.0 / static_cast<double>(frame.rgb.rows);
        const int padx = std::max(4, static_cast<int>(std::round(seg.bbox_full.width * sx * 0.2)));
        const int pady = std::max(4, static_cast<int>(std::round(seg.bbox_full.height * sy * 0.2)));
        small_roi = cv::Rect(
            static_cast<int>(std::floor(seg.bbox_full.x * sx)) - padx,
            static_cast<int>(std::floor(seg.bbox_full.y * sy)) - pady,
            std::max(32, static_cast<int>(std::ceil(seg.bbox_full.width * sx)) + 2 * padx),
            std::max(24, static_cast<int>(std::ceil(seg.bbox_full.height * sy)) + 2 * pady)) & cv::Rect(0, 0, 160, 120);
        if (small_roi.width < 12 || small_roi.height < 12) small_roi = cv::Rect(40, 30, 80, 60);
    }

    double motion_diff = 99.0;
    double centroid_jump = 0.0;
    if (_has_prev_frame && _prev_small_gray.size() == small_gray.size()) {
        cv::Mat diff;
        cv::absdiff(small_gray(small_roi), _prev_small_gray(small_roi), diff);
        motion_diff = cv::mean(diff)[0];
        if (seg.detected && cv::norm(_prev_vis_centroid) > 1e-6) {
            centroid_jump = cv::norm(seg.vis_centroid_cam - _prev_vis_centroid);
        }
    }
    _prev_small_gray = small_gray;
    if (seg.detected) _prev_vis_centroid = seg.vis_centroid_cam;
    _has_prev_frame = true;

    constexpr int kSteadyTarget = 6;
    const bool frame_steady = (motion_diff < 2.8) && (centroid_jump < 0.012);
    if (frame_steady) _steady_streak = std::min(_steady_streak + 1, 60);
    else _steady_streak = 0;
    ++_frames_since_snap;

    if (frame_steady && sharpness > 18.0) {
        _rolling_sharpness = 0.88 * _rolling_sharpness + 0.12 * sharpness;
    }

    if (seg.detected && seg.has_table && !seg.hand_detected && !seg.lifted_in_hand) {
        const cv::Vec3d n_cur(seg.plane_abcd[0], seg.plane_abcd[1], seg.plane_abcd[2]);
        const cv::Vec3d n_old(_stable_table_plane[0], _stable_table_plane[1], _stable_table_plane[2]);
        if (!_has_stable_table) {
            _stable_table_plane = seg.plane_abcd;
            _has_stable_table = true;
        } else if (n_cur.dot(n_old) >= 0.98901586) {
            cv::Vec4d blended = 0.85 * _stable_table_plane + 0.15 * seg.plane_abcd;
            const double bn = std::sqrt(blended[0] * blended[0] + blended[1] * blended[1] + blended[2] * blended[2]);
            if (bn > 1e-6) blended /= bn;
            _stable_table_plane = blended;
        }
    }

    const int active_count = (_active_pass == 2) ? _pass2_count : _pass1_count;
    const bool pass_full = (_active_pass == 1 && _pass1_count >= 18) ||
                           (_active_pass == 2 && _pass2_count >= 12) ||
                           (_snaps.size() >= 28);
    const bool sharp_ok = sharpness >= std::max(28.0, 0.56 * _rolling_sharpness);
    const int min_valid_pts = std::max(160, (frame.rgb.cols * frame.rgb.rows) / 260);
    const bool depth_pts_ok = (seg.valid_depth_pts >= min_valid_pts) && (seg.depth_fill_ratio >= 0.62);

    const double curr_h = 2.0 * seg.obb_half_extents[2];
    const double curr_max_xy = 2.0 * std::max(seg.obb_half_extents[0], seg.obb_half_extents[1]);
    const bool hand_swelling =
        (active_count >= 1 && seg.has_table && !seg.lifted_in_hand && _ref_obj_height_m > 0.015) &&
        ((curr_h > _ref_obj_height_m * 1.22 + 0.010) ||
         (curr_max_xy > std::max(_ref_obj_max_xy_m * 1.55 + 0.025, _ref_obj_max_xy_m + 0.065)));
    const bool hand_blocking = (seg.has_table && seg.hand_detected && !seg.lifted_in_hand) || hand_swelling;

    st.object_detected = seg.detected;
    st.has_table_plane = seg.has_table;
    st.hand_detected = seg.hand_detected || hand_swelling;
    st.lifted_in_hand = seg.lifted_in_hand;
    st.hand_ratio = hand_swelling ? std::max(seg.hand_ratio, 0.30) : seg.hand_ratio;
    st.is_steady = frame_steady;
    st.active_pass = _active_pass;
    st.capturing = _capturing;
    st.steady_streak = _steady_streak;
    st.steady_target = kSteadyTarget;
    st.sharpness = sharpness;
    st.motion_diff = motion_diff;
    st.median_depth_m = seg.median_depth_m;
    st.valid_depth_pts = seg.valid_depth_pts;
    st.depth_fill_ratio = seg.depth_fill_ratio;
    st.frame_quality_ok = seg.detected && !hand_blocking && frame_steady && sharp_ok && depth_pts_ok;
    st.plane_abcd = seg.plane_abcd;
    st.centroid_cam = seg.centroid_cam;
    st.obb_half_extents = seg.obb_half_extents;
    st.obb_R_cam = seg.obb_R_cam;
    st.fg_mask = seg.fg_mask_full;
    st.axisymmetric_low_texture = seg.detected && seg.has_table && !hand_swelling &&
                                  detectAxisymmetricLowTexture(gray, frame.depth_z16, seg, frame.intrinsics);

    {
        char qbuf[160];
        if (!seg.detected) {
            st.frame_quality_text = "⚪ Khung hình: Chưa thấy vật thể ở vùng trung tâm";
        } else {
            const int fill_pct = static_cast<int>(std::round(seg.depth_fill_ratio * 100.0));
            const int sharp_i = static_cast<int>(std::round(sharpness));
            if (hand_blocking) {
                std::snprintf(qbuf, sizeof(qbuf), "🟠 Khung chưa sạch: Vướng tay / phồng mask (%d pts, %d%% kín)",
                              seg.valid_depth_pts, fill_pct);
            } else if (!depth_pts_ok) {
                std::snprintf(qbuf, sizeof(qbuf), "🟠 Thiếu điểm Depth 3D: %d/%d pts (%d%% kín) — đưa ra >22cm",
                              seg.valid_depth_pts, min_valid_pts, fill_pct);
            } else if (!frame_steady) {
                std::snprintf(qbuf, sizeof(qbuf), "🟡 Đang rung (nét %d) — giữ yên tay 0.2s (%d pts)",
                              sharp_i, seg.valid_depth_pts);
            } else if (!sharp_ok) {
                std::snprintf(qbuf, sizeof(qbuf), "🟡 Hơi nhòe (nét %d) — giữ yên thêm (%d pts)",
                              sharp_i, seg.valid_depth_pts);
            } else {
                std::snprintf(qbuf, sizeof(qbuf), "🟢 Đạt chuẩn: %.1fk điểm 3D (%d%% kín) • Nét %d • Sẵn sàng chụp",
                              seg.valid_depth_pts / 1000.0, fill_pct, sharp_i);
            }
            st.frame_quality_text = qbuf;
        }
    }

    if (_pass2_waiting_for_flip) {
        if (_active_pass != 2 || _pass2_count > 0 || !seg.detected || hand_blocking ||
            seg.lifted_in_hand || motion_diff >= 4.5 || centroid_jump >= 0.012) {
            _pass2_waiting_for_flip = false;
        } else if (!_snaps.empty() && cv::norm(seg.centroid_cam - _snaps.back().centroid_cam) >= 0.018) {
            _pass2_waiting_for_flip = false;
        }
    }

    const bool manual_req = (_manual_snap_retries > 0);
    const double dscale = (frame.depth_scale > 0.0) ? frame.depth_scale : frame.intrinsics.depth_scale;

    bool can_eval_snap = false;
    bool manual_accepted = false;

    if (manual_req) {
        if (!seg.detected || seg.valid_depth_pts < 80) {
            --_manual_snap_retries;
            if (_manual_snap_retries <= 0) {
                st.manual_rejected = true;
                st.gate_reason = "⚠️ Chưa chụp được: Chưa thấy vật rõ ở vùng giữa (0.22m – 0.85m)!";
            } else {
                st.gate_reason = "⏳ Đang lấy nét Depth để chụp thủ công...";
            }
        } else if (hand_blocking) {
            _manual_snap_retries = 0;
            st.manual_rejected = true;
            st.gate_reason = "🖐 Chưa chụp: Tay đang chạm/che vật trên bàn — hãy rút tay ra rồi bấm [Chụp Góc]!";
        } else if (_snaps.size() >= 60) {
            _manual_snap_retries = 0;
            st.manual_rejected = true;
            st.gate_reason = "✅ Đã đạt tối đa 60 góc chụp — hãy bấm [Ghép & Đúc Mesh]!";
        } else {
            _manual_snap_retries = 0;
            _pass2_waiting_for_flip = false;
            can_eval_snap = true;
            manual_accepted = true;
        }
    } else if (!seg.detected) {
        st.gate_reason = "⚪ Đặt vật vào vùng giữa khung hình (0.22m – 0.85m) để tự tách vật.";
    } else if (!_capturing) {
        const std::string env_tag = !seg.has_table ? "Cầm tay"
                                  : (seg.lifted_in_hand ? "Giơ trên tay" : "Trên bàn");
        const std::string prox_tip = (seg.median_depth_m > 0.0 && seg.median_depth_m < 0.20)
                                   ? " (đưa ra xa > 22cm để depth nét hơn)" : "";
        st.gate_reason = st.frame_quality_ok
            ? ("🟢 Khung đạt chuẩn (" + env_tag + ")" + prox_tip + " — bấm [▶ Tự Động] hoặc [📸 Chụp Góc]!")
            : ("🟡 Đã thấy vật (" + env_tag + ")" + prox_tip + " — căn yên để đạt chuẩn trước khi chụp!");
    } else if (pass_full) {
        st.gate_reason = "✅ Đã đạt trần góc cho Lượt " + std::to_string(_active_pass)
                       + " — bấm [Lật Đáy] hoặc [Ghép & Đúc Mesh]!";
    } else if (hand_blocking) {
        st.gate_reason = hand_swelling
            ? ("🖐 Lượt " + std::to_string(_active_pass) + " • Phát hiện tay chạm/trùm lên vật — rút tay ra để chụp sạch!")
            : ("🖐 Lượt " + std::to_string(_active_pass) + " • Bỏ tay khỏi vật để máy tự chụp góc sạch!");
    } else if (!depth_pts_ok) {
        st.gate_reason = "🟠 Lượt " + std::to_string(_active_pass)
                       + " • Chưa đủ điểm Depth 3D (" + std::to_string(seg.valid_depth_pts) + " pts, "
                       + std::to_string(static_cast<int>(std::round(seg.depth_fill_ratio * 100.0)))
                       + "% kín) — chỉnh khoảng cách > 22cm!";
    } else if (_steady_streak < kSteadyTarget) {
        st.gate_reason = "🟡 Lượt " + std::to_string(_active_pass)
                       + " • Đang ổn định ảnh (" + std::to_string(_steady_streak)
                       + "/" + std::to_string(kSteadyTarget) + ")...";
    } else if (!sharp_ok) {
        st.gate_reason = "🟡 Lượt " + std::to_string(_active_pass)
                       + " • Ảnh hơi nhòe — giữ yên ~0.2s...";
    } else if (_frames_since_snap < 6) {
        st.gate_reason = "📸 Đã chụp góc #" + std::to_string(_snaps.size())
                       + " (L" + std::to_string(_active_pass) + ") — xoay tiếp sang góc mới!";
    } else {
        can_eval_snap = true;
    }

    if (can_eval_snap) {
        const cv::Mat app_sig = computeAppearanceSig(frame.rgb, seg.fg_mask_full, seg.bbox_full);
        const cv::Mat geom_sig = computeGeometrySig(frame.depth_z16, seg.fg_mask_full, seg.bbox_full, seg.obb_half_extents, dscale);
        bool is_distinct = true;
        bool accept_novel = false;
        bool held_for_pass2_flip = false;

        if ((_last_snap_pass != _active_pass) || (active_count == 0)) {
            st.novelty_score = 1.0;
            is_distinct = true;
            accept_novel = true;
            if (!manual_accepted && _active_pass == 2 && active_count == 0 && _pass2_waiting_for_flip && !_snaps.empty()) {
                const auto& prev_s = _snaps.back();
                const double app_s = (!app_sig.empty() && !prev_s.app_sig.empty() && app_sig.cols == prev_s.app_sig.cols)
                                         ? app_sig.dot(prev_s.app_sig) : 0.0;
                const double geom_s = (!geom_sig.empty() && !prev_s.geom_sig.empty() && geom_sig.cols == prev_s.geom_sig.cols)
                                          ? geom_sig.dot(prev_s.geom_sig) : 0.0;
                if (app_s < 0.90 || geom_s < 0.92) {
                    _pass2_waiting_for_flip = false;
                } else {
                    accept_novel = false;
                    held_for_pass2_flip = true;
                }
            }
        } else {
            double max_app_sim = 0.0;
            double max_geom_sim = 0.0;
            for (const auto& s : _snaps) {
                if (s.pass_id != _active_pass) continue;
                if (!app_sig.empty() && !s.app_sig.empty() && app_sig.cols == s.app_sig.cols) {
                    max_app_sim = std::max(max_app_sim, app_sig.dot(s.app_sig));
                }
                if (!geom_sig.empty() && !s.geom_sig.empty() && geom_sig.cols == s.geom_sig.cols) {
                    max_geom_sim = std::max(max_geom_sim, geom_sig.dot(s.geom_sig));
                }
            }

            const double ex = seg.obb_half_extents[0], ey = seg.obb_half_extents[1];
            const double aspect_ratio = std::max(ex, ey) / std::max(0.008, std::min(ex, ey));
            const cv::Vec3d ax_curr(seg.obb_R_cam(0, 0), seg.obb_R_cam(1, 0), seg.obb_R_cam(2, 0));
            const cv::Vec3d ax_prev(_last_snap_obb_R(0, 0), _last_snap_obb_R(1, 0), _last_snap_obb_R(2, 0));
            const double dot_ax = std::clamp(std::abs(ax_curr.dot(ax_prev)), 0.0, 1.0);
            const double obb_axis_deg = std::acos(dot_ax) * 180.0 / 3.14159265358979323846;
            const bool obb_rotated = (aspect_ratio >= 1.42 && obb_axis_deg >= 18.0);

            const MotionNoveltyResult mres = estimateMotionVsLastSnap(
                gray, frame.depth_z16, seg.fg_mask_full, frame.intrinsics, seg.has_table,
                seg.plane_abcd, (seg.median_depth_m > 0.10) ? seg.median_depth_m : 0.35, seg.vis_centroid_cam);
            _last_bg_rot_deg = mres.bg_kabsch_ok ? mres.bg_rot_deg : 0.0;

            const double s_app_raw = (!app_sig.empty()) ? (1.0 - max_app_sim) / 0.19 : 0.0;
            const double s_geom_raw = (!geom_sig.empty()) ? (1.0 - max_geom_sim) / 0.18 : 0.0;
            double s_app = s_app_raw;
            double s_geom = s_geom_raw;
            const double s_fg = mres.fg_kabsch_ok ? std::max(mres.fg_rot_deg / 16.0, mres.fg_trans_m / 0.040) : 0.0;
            const double s_bg = mres.bg_kabsch_ok ? std::max(mres.bg_rot_deg / 16.0, mres.bg_trans_m / 0.045) : 0.0;

            const bool protrusion_revealed =
                (active_count >= 1 && _ref_obj_max_xy_m > 0.015 && !hand_blocking &&
                 (_ever_axisym_p1 || !mres.fg_kabsch_ok || mres.fg_rot_deg >= 12.0) &&
                 curr_max_xy > _ref_obj_max_xy_m * 1.12);

            // Static-object ORB veto: suppress light/mask jitter duplicates, but never suppress
            // a rear handle/spout rotating into the silhouette or novel rear face graphics!
            const bool orb_static_veto =
                !protrusion_revealed &&
                mres.fg_kabsch_ok && mres.fg_inliers >= 6 &&
                (!mres.bg_kabsch_ok || mres.bg_rot_deg < 6.0) &&
                mres.fg_rot_deg < 12.0 && mres.fg_trans_m < 0.025 &&
                !mres.coaster_kabsch_ok &&
                (app_sig.empty() || max_app_sim >= 0.65);

            const double s_turn = (mres.fg_turnover && !orb_static_veto &&
                                   (app_sig.empty() || max_app_sim < 0.84) &&
                                   (geom_sig.empty() || max_geom_sim < 0.88))
                                      ? 1.02
                                      : 0.0;
            const double s_obb = (!orb_static_veto && obb_rotated && (geom_sig.empty() || max_geom_sim < 0.965)) ? (obb_axis_deg / 18.0) : 0.0;
            const double s_coast = mres.coaster_kabsch_ok ? (mres.coaster_rot_deg / 16.0) : 0.0;
            const double s_prot = protrusion_revealed ? 1.15 : 0.0;

            if (orb_static_veto) {
                s_app = std::min(s_app, 0.75);
                s_geom = std::min(s_geom, 0.75);
            }

            st.novelty_score = std::clamp(std::max({s_app, s_geom, s_fg, s_bg, s_turn, s_obb, s_coast, s_prot}), 0.0, 2.0);
            is_distinct = (st.novelty_score >= 0.80);
            accept_novel = manual_accepted ? true : (st.novelty_score >= 1.0);

            const bool hidden_feature_revealed =
                protrusion_revealed || (!orb_static_veto && (s_geom_raw >= 1.10 || s_app_raw >= 1.15));
            if (hidden_feature_revealed && _active_pass == 1) {
                _ever_axisym_p1 = false;
                st.axisymmetric_low_texture = false;
            }
            if (!manual_accepted && _active_pass == 1 && st.axisymmetric_low_texture &&
                active_count >= 1 && !mres.coaster_kabsch_ok &&
                (!mres.bg_kabsch_ok || mres.bg_rot_deg < 14.0) &&
                !hidden_feature_revealed) {
                accept_novel = false;
            }
        }

        if (accept_novel && !_session_dir.empty()) {
            saveKeyframeLocked(frame, seg, app_sig, geom_sig, sharpness, is_distinct, st);
            st.gate_reason = manual_accepted
                ? ("📸 Đã chụp thủ công góc #" + std::to_string(_snaps.size()) + " (Lượt " + std::to_string(_active_pass) + ")!")
                : ("📸 Đã tự chụp góc #" + std::to_string(_snaps.size()) + " (Lượt " + std::to_string(_active_pass) + ")!");
        } else if (held_for_pass2_flip) {
            st.gate_reason = (_is_fixed_tripod && _has_open_top_rim && _cavity_views_p1 < 2)
                ? "🔄 Lượt 2 (Camera cố định): Đặt vật nằm ngang (kê nhẹ mép miệng cao ~15°–20°), xoay 3–4 góc hướng miệng + 3–4 góc hướng đáy!"
                : "🔄 Lượt 2 (Lật đáy): Hãy lật ngửa hoặc đặt nghiêng vật lộ mặt đáy/lòng rỗng rồi rút tay ra!";
        } else if (_active_pass == 1 && _distinct_p1 >= 6 && _has_open_top_rim && _cavity_views_p1 < 2) {
            st.gate_reason = _is_fixed_tripod
                ? "🔵 Mở miệng hở (Camera cố định): Bấm [Lật Đáy (L2)], đặt vật nằm ngang (kê nhẹ miệng cao ~15°–20°) & quay soi miệng!"
                : "🔵 Mở miệng hở: Hãy nâng cao góc camera (50°–65°) chụp thêm 2–3 góc soi thẳng vào miệng vật trước khi [Lật Đáy]!";
        } else if (st.axisymmetric_low_texture && active_count >= 1) {
            if (_active_pass == 1) {
                st.gate_reason = "🔵 Vật tròn xoay ít họa tiết: Xoay thử 1 vòng kiểm tra quai/nhãn khuất, hoặc bấm [Lật Đáy] / [Ghép & Đúc Mesh]!";
            } else {
                st.gate_reason = "🔵 Vật tròn xoay ít họa tiết: Đã đủ Lượt 1 & Mặt đáy — bấm [Ghép & Đúc Mesh] ngay!";
            }
        } else {
            const int nov_pct = static_cast<int>(std::round(std::clamp(st.novelty_score, 0.0, 0.99) * 100.0));
            const std::string prox_tip = (seg.median_depth_m > 0.0 && seg.median_depth_m < 0.20)
                                       ? " • hơi gần (<20cm)" : "";
            st.gate_reason = "🔄 Lượt " + std::to_string(_active_pass)
                           + " • Góc này trùng (độ mới " + std::to_string(nov_pct)
                           + "%) — xoay thêm >=16° sang góc mới" + prox_tip + "!";
        }
    }

    st.pass1_count = _pass1_count;
    st.pass2_count = _pass2_count;
    st.total_count = static_cast<int>(_snaps.size());
    st.distinct_views_p1 = _distinct_p1;
    st.distinct_views_p2 = _distinct_p2;
    st.cavity_views_p1 = _cavity_views_p1;
    st.is_fixed_tripod = _is_fixed_tripod;
    st.has_open_top_rim = _has_open_top_rim;
    st.total_valid_3d_pts = _unique_valid_pts_p1 + _unique_valid_pts_p2;

    const double target_vp = std::max(300.0, static_cast<double>(frame.rgb.cols * frame.rgb.rows) / 45.0);
    if (_ever_axisym_p1 && _distinct_p1 <= 2) {
        const double p1_sc = (_distinct_p1 >= 1 ? 45.0 : 0.0)
                           + 20.0 * std::min(1.0, static_cast<double>(_unique_valid_pts_p1) / target_vp);
        const double p2_sc = (_distinct_p2 >= 1 ? 25.0 : 0.0)
                           + 10.0 * std::min(1.0, static_cast<double>(_unique_valid_pts_p2) / (0.8 * target_vp));
        st.readiness_pct = std::clamp(static_cast<int>(std::round(p1_sc + p2_sc)), 0, 100);
        st.ready_to_build = (st.readiness_pct >= 62);
    } else {
        const double p1_sc = 50.0 * std::min(1.0, static_cast<double>(_distinct_p1) / 6.0)
                           + 20.0 * std::min(1.0, static_cast<double>(_unique_valid_pts_p1) / (5.0 * target_vp));
        const double p2_sc = 20.0 * std::min(1.0, static_cast<double>(_distinct_p2) / 2.0)
                           + 10.0 * std::min(1.0, static_cast<double>(_unique_valid_pts_p2) / (1.5 * target_vp));
        st.readiness_pct = std::clamp(static_cast<int>(std::round(p1_sc + p2_sc)), 0, 100);
        st.ready_to_build = (_distinct_p1 >= 5 && st.readiness_pct >= 68);
    }
    return st;
}

} // namespace z2c
