#include "TemporalPoseTracker.h"
#include <opencv2/calib3d.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/video/tracking.hpp>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>

namespace tmcad {

namespace {
constexpr double kPi = 3.14159265358979323846;
constexpr double kTauObs = 0.18;

double rotationAngleDeg(const cv::Matx33d& R_diff) {
    const double tr = R_diff(0, 0) + R_diff(1, 1) + R_diff(2, 2);
    const double c = std::clamp((tr - 1.0) * 0.5, -1.0, 1.0);
    return std::acos(c) * 180.0 / kPi;
}

// Lọc vector vận tốc theo mức độ quan sát từng trục riêng của Hessian Schur:
// trục suy biến (mu_k -> 0) bị triệt tiêu hoàn toàn để chặn trôi tích lũy (runaway drift).
cv::Vec3d gateVectorByObservability(const cv::Vec3d& v,
                                    const cv::Vec3d axes[3],
                                    const double obs[3],
                                    double tau_obs = kTauObs)
{
    cv::Vec3d out(0.0, 0.0, 0.0);
    for (int k = 0; k < 3; ++k) {
        const double gk = std::clamp(obs[k] / std::max(1e-6, tau_obs), 0.0, 1.0);
        out += (gk * v.dot(axes[k])) * axes[k];
    }
    return out;
}

// Độ lớn dịch chuyển chỉ tính trên không gian con quan sát được (tránh nhiễu trục yếu đánh lừa bộ lọc là đang di chuyển nhanh)
double observableDeltaNorm(const cv::Vec3d& delta,
                           const cv::Vec3d axes[3],
                           const double obs[3],
                           double tau_obs = kTauObs)
{
    double sum_sq = 0.0;
    for (int k = 0; k < 3; ++k) {
        const double gk = std::clamp(obs[k] / std::max(1e-6, tau_obs), 0.0, 1.0);
        const double proj = gk * delta.dot(axes[k]);
        sum_sq += proj * proj;
    }
    return std::sqrt(sum_sq);
}
} // namespace

void TemporalPoseTracker::configure(double cad_diag_m,
                                    const cv::Vec3d& cad_min,
                                    const cv::Vec3d& cad_max,
                                    bool is_floor_standing,
                                    const std::vector<cv::Matx33d>& symmetry_matrices)
{
    _cad_diag_m = std::max(0.05, cad_diag_m);
    _cad_min = cad_min;
    _cad_max = cad_max;
    _is_floor_standing = is_floor_standing;
    _symmetry_matrices = symmetry_matrices;
    if (_symmetry_matrices.empty()) {
        _symmetry_matrices.push_back(cv::Matx33d::eye());
    }
    reset();
}

void TemporalPoseTracker::reset() noexcept
{
    _state = TrackState::SEARCHING;
    _confirm_streak = 0;
    _lost_streak = 0;
    _weak_frames = 0;
    _tracked_frames = 0;
    _has_floor = false;
    _floor_plane = cv::Vec4d(0.0, -1.0, 0.0, 0.0);
    _track_pose = ObjectPose{};
    _prev_global_pose = ObjectPose{};
    _vel_trans_cam = cv::Vec3d(0.0, 0.0, 0.0);
    _vel_omega_cam = cv::Vec3d(0.0, 0.0, 0.0);
    _last_obs = IcpObservability6DoF{};
    _last_depth_cov = 1.0;
    _fs_violation_streak = 0;
    _last_fs_violation = 0.0;
    _prev_gray.release();
    _kpts_2d.clear();
    _kpts_3d_cad.clear();
    _color_post_lut.clear();
    _color_model_valid = false;
    _landmark_bank.clear();
    _contour_opt.reset();
    _frozen_reid_pose = ObjectPose{};
    _occluded_frames = 0;
    _f2m_locked = false;
}

void TemporalPoseTracker::enterOccludedMemory() noexcept
{
    if (_track_pose.valid) {
        _frozen_reid_pose = _track_pose;
    }
    _state = TrackState::LOST;
    _confirm_streak = 0;
    _lost_streak = 0;
    _weak_frames = 0;
    _fs_violation_streak = 0;
    _vel_trans_cam = cv::Vec3d(0.0, 0.0, 0.0);
    _vel_omega_cam = cv::Vec3d(0.0, 0.0, 0.0);
    _kpts_2d.clear();
    _kpts_3d_cad.clear();
    _prev_gray.release();
    _occluded_frames = 0;
    // Intentionally preserve _landmark_bank, _contour_opt, _color_post_lut & _frozen_reid_pose for instant Re-ID!
}

double TemporalPoseTracker::symmetryAwareRotationDiffDeg(const cv::Matx33d& R_prev,
                                                         const cv::Matx33d& R_curr) const
{
    const cv::Matx33d R_rel = R_prev.t() * R_curr;
    double best_deg = rotationAngleDeg(R_rel);
    for (const auto& S : _symmetry_matrices) {
        const double d = rotationAngleDeg(R_rel * S);
        if (d < best_deg) best_deg = d;
    }
    return best_deg;
}

bool TemporalPoseTracker::passesPoseJumpGuard(const ObjectPose& cand,
                                              const IcpObservability6DoF* obs) const
{
    if (!_track_pose.valid || !cand.valid) return true;
    const double max_dt = (_tracked_frames == 0)
        ? std::max(0.16, 0.75 * _cad_diag_m)
        : std::max(0.11, 0.55 * _cad_diag_m);
    const double dt = cv::norm(cand.t - _track_pose.t);
    if (dt > max_dt) return false;
    const double max_dth = (_tracked_frames == 0) ? 45.0 : 38.0;
    double dtheta = symmetryAwareRotationDiffDeg(_track_pose.R, cand.R);
    // Khi nhánh Free-Space 360° vừa giải cứu trục yếu rot_axes[2]:
    // chỉ kiểm tra độ nhảy góc VUÔNG GÓC với trục yếu (Roll/Pitch vẫn khóa chặt <= max_dth).
    if (obs != nullptr && obs->valid && obs->weak_axis_snapped) {
        const cv::Vec3d jump_rot_vec = so3Log(cand.R * _track_pose.R.t());
        const cv::Vec3d& ax = obs->rot_axes[2];
        const cv::Vec3d perp_rot = jump_rot_vec - (jump_rot_vec.dot(ax)) * ax;
        dtheta = cv::norm(perp_rot) * (180.0 / kPi);
    }
    if (dtheta > max_dth) return false;
    return true;
}

void TemporalPoseTracker::buildColorAppearanceModel(const cv::Mat& rgb,
                                                    const cv::Mat& fg_mask_2d,
                                                    const ObjectPose& pose,
                                                    const CameraIntrinsics& intr,
                                                    const PoseRefinerCallbacks& cb)
{
    if (_is_floor_standing || rgb.empty() || rgb.type() != CV_8UC3 || !pose.valid) {
        return;
    }

    const int w = rgb.cols;
    const int h = rgb.rows;
    cv::Mat clean_fg = cv::Mat::zeros(h, w, CV_8UC1);

    if (!fg_mask_2d.empty() && fg_mask_2d.size() == rgb.size() && fg_mask_2d.type() == CV_8UC1) {
        cv::threshold(fg_mask_2d, clean_fg, 127, 255, cv::THRESH_BINARY);
        if (pose.bbox_2d.width > 8.0f && pose.bbox_2d.height > 8.0f) {
            const int pad = std::max(12, static_cast<int>(std::round(0.18f * std::max(pose.bbox_2d.width, pose.bbox_2d.height))));
            const int bx0 = std::max(0, static_cast<int>(std::floor(pose.bbox_2d.x)) - pad);
            const int by0 = std::max(0, static_cast<int>(std::floor(pose.bbox_2d.y)) - pad);
            const int bx1 = std::min(w, static_cast<int>(std::ceil(pose.bbox_2d.x + pose.bbox_2d.width)) + pad);
            const int by1 = std::min(h, static_cast<int>(std::ceil(pose.bbox_2d.y + pose.bbox_2d.height)) + pad);
            cv::Mat box_m = cv::Mat::zeros(h, w, CV_8UC1);
            if (bx1 > bx0 && by1 > by0) {
                box_m(cv::Rect(bx0, by0, bx1 - bx0, by1 - by0)).setTo(255);
                cv::bitwise_and(clean_fg, box_m, clean_fg);
            }
        }
    } else if (cb.getVisibleCadPoints) {
        const double fx = (intr.fx > 100.0) ? intr.fx : 608.215;
        const double fy = (intr.fy > 100.0) ? intr.fy : 608.128;
        const double cx = (intr.ppx > 10.0) ? intr.ppx : ((intr.cx > 10.0) ? intr.cx : 0.5 * w);
        const double cy = (intr.ppy > 10.0) ? intr.ppy : ((intr.cy > 10.0) ? intr.cy : 0.5 * h);
        std::vector<cv::Vec3d> vis_pts;
        cb.getVisibleCadPoints(pose, intr, w, h, vis_pts);
        for (const auto& vp : vis_pts) {
            const cv::Vec3d pc = pose.R * vp + pose.t;
            if (pc[2] <= 0.10) continue;
            const int ui = static_cast<int>(std::round(fx * pc[0] / pc[2] + cx));
            const int vi = static_cast<int>(std::round(fy * pc[1] / pc[2] + cy));
            if (ui >= 2 && ui < w - 2 && vi >= 2 && vi < h - 2) {
                cv::circle(clean_fg, cv::Point(ui, vi), 4, cv::Scalar(255), -1);
            }
        }
        cv::morphologyEx(clean_fg, clean_fg, cv::MORPH_CLOSE,
                         cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(7, 7)));
    }

    if (cv::countNonZero(clean_fg) < 200) return;

    cv::Rect fg_bb = cv::boundingRect(clean_fg);
    constexpr int kRingOuter = 30;
    const int rx0 = std::max(0, fg_bb.x - kRingOuter - 4);
    const int ry0 = std::max(0, fg_bb.y - kRingOuter - 4);
    const int rx1 = std::min(w, fg_bb.x + fg_bb.width + kRingOuter + 4);
    const int ry1 = std::min(h, fg_bb.y + fg_bb.height + kRingOuter + 4);
    if (rx1 <= rx0 + 8 || ry1 <= ry0 + 8) return;

    const cv::Rect roi(rx0, ry0, rx1 - rx0, ry1 - ry0);
    cv::Mat fg_roi = clean_fg(roi);
    cv::Mat fg_eroded, fg_dil_in, fg_dil_out, bg_ring;
    cv::erode(fg_roi, fg_eroded, cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(7, 7)));
    if (cv::countNonZero(fg_eroded) < 120) {
        cv::erode(fg_roi, fg_eroded, cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(3, 3)));
    }
    if (cv::countNonZero(fg_eroded) < 100) return;

    cv::dilate(fg_roi, fg_dil_in, cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(11, 11)));
    cv::dilate(fg_roi, fg_dil_out, cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(61, 61)));
    cv::subtract(fg_dil_out, fg_dil_in, bg_ring);
    if (cv::countNonZero(bg_ring) < 200) return;

    cv::Mat lab_roi;
    cv::cvtColor(rgb(roi), lab_roi, cv::COLOR_BGR2Lab);

    constexpr int kNL = 16;
    constexpr int kNA = 64;
    constexpr int kNB = 64;
    constexpr int kTotalBins = kNL * kNA * kNB;

    std::vector<float> h_fg(kTotalBins, 0.0f);
    std::vector<float> h_bg(kTotalBins, 0.0f);

    for (int y = 0; y < lab_roi.rows; ++y) {
        const cv::Vec3b* lrow = lab_roi.ptr<cv::Vec3b>(y);
        const uint8_t* frow = fg_eroded.ptr<uint8_t>(y);
        const uint8_t* brow = bg_ring.ptr<uint8_t>(y);
        for (int x = 0; x < lab_roi.cols; ++x) {
            if (frow[x] == 0 && brow[x] == 0) continue;
            const int l = lrow[x][0] >> 4;
            const int a = lrow[x][1] >> 2;
            const int b = lrow[x][2] >> 2;
            const int idx = ((l << 6) | a) << 6 | b;
            if (frow[x] > 0) h_fg[idx] += 1.0f;
            if (brow[x] > 0) h_bg[idx] += 1.0f;
        }
    }

    auto smoothAndNormalize = [](std::vector<float>& hist) {
        std::vector<float> tmp(kTotalBins, 0.0f);
        // Smooth along B
        for (int l = 0; l < kNL; ++l) {
            for (int a = 0; a < kNA; ++a) {
                const int base = ((l << 6) | a) << 6;
                for (int b = 0; b < kNB; ++b) {
                    const float c = hist[base + b];
                    const float p = (b > 0) ? hist[base + b - 1] : c;
                    const float n = (b + 1 < kNB) ? hist[base + b + 1] : c;
                    tmp[base + b] = 0.25f * p + 0.50f * c + 0.25f * n;
                }
            }
        }
        // Smooth along A
        for (int l = 0; l < kNL; ++l) {
            const int lbase = l << 12;
            for (int a = 0; a < kNA; ++a) {
                const int a_prev = (a > 0) ? (a - 1) : 0;
                const int a_next = (a + 1 < kNA) ? (a + 1) : (kNA - 1);
                const int row_c = lbase | (a << 6);
                const int row_p = lbase | (a_prev << 6);
                const int row_n = lbase | (a_next << 6);
                for (int b = 0; b < kNB; ++b) {
                    hist[row_c + b] = 0.25f * tmp[row_p + b] + 0.50f * tmp[row_c + b] + 0.25f * tmp[row_n + b];
                }
            }
        }
        // Smooth along L
        double sum = 0.0;
        for (int l = 0; l < kNL; ++l) {
            const int l_prev = (l > 0) ? (l - 1) : 0;
            const int l_next = (l + 1 < kNL) ? (l + 1) : (kNL - 1);
            const int p_off = l_prev << 12;
            const int c_off = l << 12;
            const int n_off = l_next << 12;
            for (int ab = 0; ab < (kNA * kNB); ++ab) {
                const float v = 0.25f * hist[p_off + ab] + 0.50f * hist[c_off + ab] + 0.25f * hist[n_off + ab];
                tmp[c_off + ab] = v;
                sum += static_cast<double>(v);
            }
        }
        const float inv = (sum > 1e-6) ? static_cast<float>(1.0 / sum) : 0.0f;
        for (int i = 0; i < kTotalBins; ++i) hist[i] = tmp[i] * inv;
    };

    smoothAndNormalize(h_fg);
    smoothAndNormalize(h_bg);

    std::vector<uint8_t> lut(kTotalBins, 0);
    for (int i = 0; i < kTotalBins; ++i) {
        const float pf = h_fg[i];
        const float pb = h_bg[i];
        const float post = (pf + pb > 1e-8f) ? (pf / (pf + pb + 1e-6f)) : 0.0f;
        lut[i] = static_cast<uint8_t>(std::clamp(static_cast<int>(std::lround(post * 255.0f)), 0, 255));
    }

    // Tự kiểm định độ tách biệt màu FG vs BG_ring (tránh bật trên cảnh đơn sắc trùng màu nền)
    double sum_fg_p = 0.0, sum_bg_p = 0.0;
    int cnt_fg = 0, cnt_bg = 0;
    for (int y = 0; y < lab_roi.rows; ++y) {
        const cv::Vec3b* lrow = lab_roi.ptr<cv::Vec3b>(y);
        const uint8_t* frow = fg_eroded.ptr<uint8_t>(y);
        const uint8_t* brow = bg_ring.ptr<uint8_t>(y);
        for (int x = 0; x < lab_roi.cols; ++x) {
            if (frow[x] == 0 && brow[x] == 0) continue;
            const int idx = (((lrow[x][0] >> 4) << 6) | (lrow[x][1] >> 2)) << 6 | (lrow[x][2] >> 2);
            const double p = static_cast<double>(lut[idx]) / 255.0;
            if (frow[x] > 0) { sum_fg_p += p; ++cnt_fg; }
            if (brow[x] > 0) { sum_bg_p += p; ++cnt_bg; }
        }
    }
    const double mean_fg = (cnt_fg > 0) ? (sum_fg_p / static_cast<double>(cnt_fg)) : 0.0;
    const double mean_bg = (cnt_bg > 0) ? (sum_bg_p / static_cast<double>(cnt_bg)) : 1.0;

    if (mean_fg >= 0.55 && (mean_fg - mean_bg) >= 0.18) {
        _color_post_lut = std::move(lut);
        _color_model_valid = true;
    } else {
        _color_post_lut.clear();
        _color_model_valid = false;
    }
    // Also update DLR M3T 2D Region Contour posterior model for shiny/transparent edge locking!
    _contour_opt.updateAppearanceModel(rgb, clean_fg);
}

void TemporalPoseTracker::harvestCanonicalLandmarks(const cv::Mat& gray,
                                                    const cv::Mat& rgb,
                                                    const cv::Mat& depth_z16,
                                                    const ObjectPose& pose,
                                                    const CameraIntrinsics& intr,
                                                    const PoseRefinerCallbacks& cb)
{
    if (_is_floor_standing || gray.empty() || depth_z16.empty() || !pose.valid || !cb.getVisibleCadPoints) {
        return;
    }
    const int w = gray.cols;
    const int h = gray.rows;
    const double fx = (intr.fx > 100.0) ? intr.fx : 608.215;
    const double fy = (intr.fy > 100.0) ? intr.fy : 608.128;
    const double cx = (intr.ppx > 10.0) ? intr.ppx : ((intr.cx > 10.0) ? intr.cx : 0.5 * w);
    const double cy = (intr.ppy > 10.0) ? intr.ppy : ((intr.cy > 10.0) ? intr.cy : 0.5 * h);

    std::vector<cv::Vec3d> vis_pts;
    cb.getVisibleCadPoints(pose, intr, w, h, vis_pts);
    if (vis_pts.size() < 20) return;

    cv::Mat fg_mask = cv::Mat::zeros(h, w, CV_8UC1);
    for (const auto& vp : vis_pts) {
        const cv::Vec3d pc = pose.R * vp + pose.t;
        if (pc[2] <= 0.10) continue;
        const int ui = static_cast<int>(std::round(fx * pc[0] / pc[2] + cx));
        const int vi = static_cast<int>(std::round(fy * pc[1] / pc[2] + cy));
        if (ui >= 3 && ui < w - 3 && vi >= 3 && vi < h - 3) {
            cv::circle(fg_mask, cv::Point(ui, vi), 3, cv::Scalar(255), -1);
        }
    }
    if (_color_model_valid && _color_post_lut.size() == 65536 &&
        !rgb.empty() && rgb.size() == gray.size() && rgb.type() == CV_8UC3) {
        cv::Rect mbb = cv::boundingRect(fg_mask);
        if (mbb.width > 6 && mbb.height > 6) {
            cv::Mat lab_sub;
            cv::cvtColor(rgb(mbb), lab_sub, cv::COLOR_BGR2Lab);
            for (int y = 0; y < mbb.height; ++y) {
                const cv::Vec3b* lrow = lab_sub.ptr<cv::Vec3b>(y);
                uint8_t* mrow = fg_mask.ptr<uint8_t>(mbb.y + y) + mbb.x;
                for (int x = 0; x < mbb.width; ++x) {
                    if (mrow[x] == 0) continue;
                    const int idx = (((lrow[x][0] >> 4) << 6) | (lrow[x][1] >> 2)) << 6 | (lrow[x][2] >> 2);
                    if (_color_post_lut[idx] < 96) mrow[x] = 0;
                }
            }
        }
    }
    if (cv::countNonZero(fg_mask) < 80) return;
    _landmark_bank.harvestKeypoints(gray, depth_z16, fg_mask, intr, pose.R, pose.t, _tracked_frames,
                                    std::clamp(0.025 * _cad_diag_m, 0.003, 0.008));
}

void TemporalPoseTracker::seedKeypoints2D(const cv::Mat& gray,
                                          const cv::Mat& rgb,
                                          const ObjectPose& pose,
                                          const CameraIntrinsics& intr,
                                          const PoseRefinerCallbacks& cb)
{
    _kpts_2d.clear();
    _kpts_3d_cad.clear();
    if (gray.empty() || !pose.valid || !cb.getVisibleCadPoints) return;

    const int w = gray.cols;
    const int h = gray.rows;
    const double fx = (intr.fx > 100.0) ? intr.fx : 608.215;
    const double fy = (intr.fy > 100.0) ? intr.fy : 608.128;
    const double cx = (intr.ppx > 10.0) ? intr.ppx : ((intr.cx > 10.0) ? intr.cx : 0.5 * w);
    const double cy = (intr.ppy > 10.0) ? intr.ppy : ((intr.cy > 10.0) ? intr.cy : 0.5 * h);

    std::vector<cv::Vec3d> vis_pts;
    cb.getVisibleCadPoints(pose, intr, w, h, vis_pts);
    if (vis_pts.size() < 20) return;

    cv::Mat mask = cv::Mat::zeros(h, w, CV_8UC1);
    std::vector<cv::Point2f> proj_uv;
    proj_uv.reserve(vis_pts.size());
    std::vector<cv::Point3f> proj_cad;
    proj_cad.reserve(vis_pts.size());

    for (const auto& vp : vis_pts) {
        const cv::Vec3d pc = pose.R * vp + pose.t;
        if (pc[2] <= 0.10) continue;
        const float u = static_cast<float>(fx * pc[0] / pc[2] + cx);
        const float v = static_cast<float>(fy * pc[1] / pc[2] + cy);
        const int ui = static_cast<int>(std::round(u));
        const int vi = static_cast<int>(std::round(v));
        if (ui >= 2 && ui < w - 2 && vi >= 2 && vi < h - 2) {
            cv::circle(mask, cv::Point(ui, vi), 3, cv::Scalar(255), -1);
            proj_uv.emplace_back(u, v);
            proj_cad.emplace_back(static_cast<float>(vp[0]), static_cast<float>(vp[1]), static_cast<float>(vp[2]));
        }
    }
    if (proj_uv.size() < 20) return;

    // Erode slightly so keypoints stay well inside the object boundary (away from background edges)
    cv::erode(mask, mask, cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(5, 5)));
    if (cv::countNonZero(mask) < 64) return;

    // Lọc bỏ vùng ngoại lai khác màu (vd ngón tay/bàn tay đè lên biên vật) khỏi vùng gieo góc PyrLK
    if (_color_model_valid && _color_post_lut.size() == 65536 &&
        !rgb.empty() && rgb.size() == gray.size() && rgb.type() == CV_8UC3) {
        cv::Rect mbb = cv::boundingRect(mask);
        if (mbb.width > 4 && mbb.height > 4) {
            cv::Mat lab_sub;
            cv::cvtColor(rgb(mbb), lab_sub, cv::COLOR_BGR2Lab);
            cv::Mat color_mask = mask.clone();
            for (int y = 0; y < mbb.height; ++y) {
                const cv::Vec3b* lrow = lab_sub.ptr<cv::Vec3b>(y);
                uint8_t* mrow = color_mask.ptr<uint8_t>(mbb.y + y) + mbb.x;
                for (int x = 0; x < mbb.width; ++x) {
                    if (mrow[x] == 0) continue;
                    const int idx = (((lrow[x][0] >> 4) << 6) | (lrow[x][1] >> 2)) << 6 | (lrow[x][2] >> 2);
                    if (_color_post_lut[idx] < 102) mrow[x] = 0;
                }
            }
            if (cv::countNonZero(color_mask) >= 64) {
                mask = std::move(color_mask);
            }
        }
    }

    std::vector<cv::Point2f> corners;
    cv::goodFeaturesToTrack(gray, corners, 80, 0.02, 7.0, mask);
    if (corners.size() < 12) return;

    _kpts_2d.reserve(corners.size());
    _kpts_3d_cad.reserve(corners.size());
    for (const auto& pt : corners) {
        float best_d2 = 36.0f; // within 6 px of a visible CAD surface point
        int best_idx = -1;
        for (size_t i = 0; i < proj_uv.size(); ++i) {
            const float du = pt.x - proj_uv[i].x;
            const float dv = pt.y - proj_uv[i].y;
            const float d2 = du * du + dv * dv;
            if (d2 < best_d2) {
                best_d2 = d2;
                best_idx = static_cast<int>(i);
            }
        }
        if (best_idx >= 0) {
            _kpts_2d.push_back(pt);
            _kpts_3d_cad.push_back(proj_cad[best_idx]);
        }
    }
    _prev_gray = gray.clone();
}

bool TemporalPoseTracker::trackKeypointsPyrLKAndPnP(const cv::Mat& curr_gray,
                                                    const CameraIntrinsics& intr,
                                                    cv::Matx33d& out_R,
                                                    cv::Vec3d& out_t)
{
    if (_prev_gray.empty() || curr_gray.empty() || _prev_gray.size() != curr_gray.size() ||
        _kpts_2d.size() < 15 || _kpts_2d.size() != _kpts_3d_cad.size()) {
        return false;
    }

    std::vector<cv::Point2f> next_pts, back_pts;
    std::vector<uchar> status_fwd, status_bwd;
    std::vector<float> err_fwd, err_bwd;

    cv::calcOpticalFlowPyrLK(_prev_gray, curr_gray, _kpts_2d, next_pts, status_fwd, err_fwd,
                             cv::Size(15, 15), 2);
    cv::calcOpticalFlowPyrLK(curr_gray, _prev_gray, next_pts, back_pts, status_bwd, err_bwd,
                             cv::Size(15, 15), 2);

    std::vector<cv::Point2f> good_2d;
    std::vector<cv::Point3f> good_3d;
    good_2d.reserve(_kpts_2d.size());
    good_3d.reserve(_kpts_3d_cad.size());

    for (size_t i = 0; i < _kpts_2d.size(); ++i) {
        if (!status_fwd[i] || !status_bwd[i]) continue;
        const float fb_err = static_cast<float>(cv::norm(_kpts_2d[i] - back_pts[i]));
        if (fb_err < 1.5f &&
            next_pts[i].x >= 0.0f && next_pts[i].x < curr_gray.cols &&
            next_pts[i].y >= 0.0f && next_pts[i].y < curr_gray.rows) {
            good_2d.push_back(next_pts[i]);
            good_3d.push_back(_kpts_3d_cad[i]);
        }
    }

    _kpts_2d = std::move(good_2d);
    _kpts_3d_cad = std::move(good_3d);
    _prev_gray = curr_gray.clone();

    if (_kpts_2d.size() < 15) return false;

    const double fx = (intr.fx > 100.0) ? intr.fx : 608.215;
    const double fy = (intr.fy > 100.0) ? intr.fy : 608.128;
    const double cx = (intr.ppx > 10.0) ? intr.ppx : ((intr.cx > 10.0) ? intr.cx : 0.5 * curr_gray.cols);
    const double cy = (intr.ppy > 10.0) ? intr.ppy : ((intr.cy > 10.0) ? intr.cy : 0.5 * curr_gray.rows);

    cv::Mat K = (cv::Mat_<double>(3, 3) << fx, 0.0, cx, 0.0, fy, cy, 0.0, 0.0, 1.0);
    cv::Mat rvec, tvec;
    cv::Rodrigues(_track_pose.R, rvec);
    tvec = (cv::Mat_<double>(3, 1) << _track_pose.t[0], _track_pose.t[1], _track_pose.t[2]);

    std::vector<int> inliers;
    const bool ok = cv::solvePnPRansac(
        _kpts_3d_cad, _kpts_2d, K, cv::Mat(), rvec, tvec,
        true, 60, 3.0f, 0.99, inliers, cv::SOLVEPNP_ITERATIVE);
    if (!ok || inliers.size() < 15) return false;

    cv::Mat R_mat;
    cv::Rodrigues(rvec, R_mat);
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            out_R(r, c) = R_mat.at<double>(r, c);
        }
    }
    out_t = cv::Vec3d(tvec.at<double>(0), tvec.at<double>(1), tvec.at<double>(2));

    // Keep only PnP inlier keypoints for next frame
    std::vector<cv::Point2f> in_2d;
    std::vector<cv::Point3f> in_3d;
    in_2d.reserve(inliers.size());
    in_3d.reserve(inliers.size());
    for (int idx : inliers) {
        in_2d.push_back(_kpts_2d[idx]);
        in_3d.push_back(_kpts_3d_cad[idx]);
    }
    _kpts_2d = std::move(in_2d);
    _kpts_3d_cad = std::move(in_3d);
    return true;
}

bool TemporalPoseTracker::trackFrame(const cv::Mat& rgb,
                                     const cv::Mat& depth_z16,
                                     const CameraIntrinsics& intr,
                                     const PoseRefinerCallbacks& cb,
                                     ObjectPose& out_pose,
                                     std::vector<cv::Vec3f>& out_local_fg)
{
    out_local_fg.clear();
    if (!isTrackingActive() || depth_z16.empty()) return false;

    const int w = depth_z16.cols;
    const int h = depth_z16.rows;
    const double fx = (intr.fx > 100.0) ? intr.fx : 608.215;
    const double fy = (intr.fy > 100.0) ? intr.fy : 608.128;
    const double cx = (intr.ppx > 10.0) ? intr.ppx : ((intr.cx > 10.0) ? intr.cx : 0.5 * w);
    const double cy = (intr.ppy > 10.0) ? intr.ppy : ((intr.cy > 10.0) ? intr.cy : 0.5 * h);
    const double scale = (intr.depth_scale > 0.0) ? intr.depth_scale : 0.001;
    const double diag = _cad_diag_m;
    const double max_ws_z = _is_floor_standing ? 2.95 : std::clamp(diag * 4.2 + 0.35, 1.00, 2.50);

    // 1. Local ROI + Background-Depth-Gated Mask Cleanup (MORPH_OPEN + Largest Connected Component)
    //    Ngoại suy vận tốc SE(3) có cổng quan sát: chỉ ngoại suy dọc các trục Hessian mạnh (chặn trôi tích lũy).
    const bool first_catchup = (_tracked_frames == 0 && !_is_floor_standing);
    const cv::Vec3d v_t_gated = _last_obs.valid
        ? gateVectorByObservability(_vel_trans_cam, _last_obs.trans_axes, _last_obs.trans_obs)
        : _vel_trans_cam;
    const cv::Vec3d v_w_gated = _last_obs.valid
        ? gateVectorByObservability(_vel_omega_cam, _last_obs.rot_axes, _last_obs.rot_obs)
        : cv::Vec3d(0.0, 0.0, 0.0);

    const double vel_norm = cv::norm(v_t_gated);
    const cv::Vec3d t_pred = (!_is_floor_standing && _tracked_frames > 0 && vel_norm >= 0.004)
        ? (_track_pose.t + 0.45 * v_t_gated)
        : _track_pose.t;

    cv::Matx33d R_pred = _track_pose.R;
    const double omega_norm = cv::norm(v_w_gated);
    if (!_is_floor_standing && _tracked_frames > 0 && _last_obs.valid && omega_norm >= 0.015) {
        const double step_rad = std::min(0.45 * omega_norm, 6.0 * kPi / 180.0);
        R_pred = so3Exp(v_w_gated * (step_rad / omega_norm)) * _track_pose.R;
    }
    double du_pred = 0.0, dv_pred = 0.0;
    if (!_is_floor_standing && _tracked_frames > 0 && _track_pose.t[2] > 0.12 && t_pred[2] > 0.12) {
        du_pred = fx * (t_pred[0] / t_pred[2] - _track_pose.t[0] / _track_pose.t[2]);
        dv_pred = fy * (t_pred[1] / t_pred[2] - _track_pose.t[1] / _track_pose.t[2]);
    }
    const cv::Rect2f& pb = _track_pose.bbox_2d;
    const float pad_ratio = first_catchup ? 0.50f : (_color_model_valid ? 0.36f : 0.30f);
    const int min_pad_px = first_catchup ? 56 : (_color_model_valid ? 44 : 40);
    const int pad_x = std::max(min_pad_px, static_cast<int>(std::round(pad_ratio * pb.width)));
    const int pad_y = std::max(min_pad_px, static_cast<int>(std::round(pad_ratio * pb.height)));
    const int x0 = (pb.width > 8.0f) ? std::clamp(static_cast<int>(std::floor(pb.x + du_pred)) - pad_x, 0, w - 1) : 0;
    const int y0 = (pb.height > 8.0f) ? std::clamp(static_cast<int>(std::floor(pb.y + dv_pred)) - pad_y, 0, h - 1) : 0;
    const int x1 = (pb.width > 8.0f) ? std::clamp(static_cast<int>(std::ceil(pb.x + pb.width + du_pred)) + pad_x, 1, w) : w;
    const int y1 = (pb.height > 8.0f) ? std::clamp(static_cast<int>(std::ceil(pb.y + pb.height + dv_pred)) + pad_y, 1, h) : h;
    if (x1 <= x0 + 8 || y1 <= y0 + 8) return false;

    const cv::Matx33d R_inv = _track_pose.R.t();
    const double normal_pad = _color_model_valid
        ? std::clamp(0.18 * diag, 0.022, 0.042)
        : std::clamp(0.14 * diag, 0.018, 0.032);
    const double obb_pad = _is_floor_standing
        ? std::clamp(0.16 * diag, 0.040, 0.120)
        : (first_catchup ? std::clamp(0.28 * diag, 0.036, 0.085) : normal_pad);
    const cv::Vec3d obb_min = _cad_min - cv::Vec3d(obb_pad, obb_pad, obb_pad);
    const cv::Vec3d obb_max = _cad_max + cv::Vec3d(obb_pad, obb_pad, obb_pad);
    const double floor_norm = cv::norm(cv::Vec3d(_floor_plane[0], _floor_plane[1], _floor_plane[2]));
    const bool use_floor_filter = _has_floor && (floor_norm > 0.5);
    const double min_cad_span = std::max(0.005, std::min({_cad_max[0] - _cad_min[0],
                                                          _cad_max[1] - _cad_min[1],
                                                          _cad_max[2] - _cad_min[2]}));
    const double z_bg_cut = t_pred[2] + 0.60 * diag;

    const int roi_w = x1 - x0;
    const int roi_h = y1 - y0;
    cv::Mat roi_fg_mask = cv::Mat::zeros(roi_h, roi_w, CV_8UC1);
    const long long area = static_cast<long long>(roi_w) * roi_h;
    const int stride = (area < 90000) ? 1 : 2;

    for (int v = y0; v < y1; v += stride) {
        const uint16_t* drow = depth_z16.ptr<uint16_t>(v);
        uint8_t* mrow = roi_fg_mask.ptr<uint8_t>(v - y0);
        for (int u = x0; u < x1; u += stride) {
            const uint16_t dr = drow[u];
            if (dr == 0) continue;
            const double z = static_cast<double>(dr) * scale;
            if (z < 0.15 || z > max_ws_z || z > z_bg_cut) continue;
            const double x = (static_cast<double>(u) - cx) * z / fx;
            const double y = (static_cast<double>(v) - cy) * z / fy;
            if (use_floor_filter) {
                const double signed_d = _floor_plane[0] * x + _floor_plane[1] * y +
                                        _floor_plane[2] * z + _floor_plane[3];
                const double floor_margin = _is_floor_standing
                    ? 0.018
                    : std::clamp(std::min(0.018, 0.32 * min_cad_span),
                                 std::max(0.0045, 0.0044 * z * z), 0.018);
                if (std::abs(signed_d) <= floor_margin) continue;
                if (_floor_plane[1] < -0.5 && signed_d > floor_margin) continue;
            }
            const cv::Vec3d pc = R_inv * (cv::Vec3d(x, y, z) - t_pred);
            if (pc[0] >= obb_min[0] && pc[0] <= obb_max[0] &&
                pc[1] >= obb_min[1] && pc[1] <= obb_max[1] &&
                pc[2] >= obb_min[2] && pc[2] <= obb_max[2]) {
                mrow[u - x0] = 255;
            }
        }
    }

    // Online Discriminative Color Gating (PWP3D Lab FG-vs-Ring-BG):
    // Loại bỏ điểm ngoại lai khác màu dính sát cùng độ sâu (vd bàn tay/ngón tay cầm vật) trước khi chạy ICP.
    // Tự động fallback về Depth thuần nếu ánh sáng đổi mạnh làm tỷ lệ điểm giữ lại < 28%.
    if (_color_model_valid && _color_post_lut.size() == 65536 &&
        !_is_floor_standing && !rgb.empty() && rgb.size() == depth_z16.size() && rgb.type() == CV_8UC3) {
        const int depth_cnt = cv::countNonZero(roi_fg_mask);
        if (depth_cnt >= 64) {
            cv::Mat lab_roi;
            cv::cvtColor(rgb(cv::Rect(x0, y0, roi_w, roi_h)), lab_roi, cv::COLOR_BGR2Lab);
            cv::Mat gated = roi_fg_mask.clone();
            int kept_cnt = 0;
            for (int ry = 0; ry < roi_h; ry += stride) {
                const cv::Vec3b* lrow = lab_roi.ptr<cv::Vec3b>(ry);
                uint8_t* grow = gated.ptr<uint8_t>(ry);
                for (int rx = 0; rx < roi_w; rx += stride) {
                    if (grow[rx] == 0) continue;
                    const int idx = (((lrow[rx][0] >> 4) << 6) | (lrow[rx][1] >> 2)) << 6 | (lrow[rx][2] >> 2);
                    if (_color_post_lut[idx] >= 102) {
                        ++kept_cnt;
                    } else {
                        grow[rx] = 0;
                    }
                }
            }
            if (kept_cnt >= 64 && kept_cnt * 100 >= depth_cnt * 28) {
                roi_fg_mask = std::move(gated);
            }
        }
    }

    // Morphological Opening + Largest Connected Component cleanup when stride == 1
    if (stride == 1 && cv::countNonZero(roi_fg_mask) >= 64) {
        cv::Mat cleaned;
        cv::morphologyEx(roi_fg_mask, cleaned, cv::MORPH_OPEN,
                         cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(3, 3)));
        cv::Mat labels, stats, centroids;
        const int n_cc = cv::connectedComponentsWithStats(cleaned, labels, stats, centroids, 8, CV_32S);
        if (n_cc > 2) {
            int best_cc = -1, best_area = 0;
            for (int c = 1; c < n_cc; ++c) {
                const int a = stats.at<int>(c, cv::CC_STAT_AREA);
                if (a > best_area) { best_area = a; best_cc = c; }
            }
            if (best_cc > 0 && best_area >= 32) {
                roi_fg_mask = (labels == best_cc);
            }
        }
    }

    out_local_fg.reserve(2048);
    for (int v = y0; v < y1; v += stride) {
        const uint16_t* drow = depth_z16.ptr<uint16_t>(v);
        const uint8_t* mrow = roi_fg_mask.ptr<uint8_t>(v - y0);
        for (int u = x0; u < x1; u += stride) {
            if (mrow[u - x0] == 0) continue;
            const double z = static_cast<double>(drow[u]) * scale;
            const double x = (static_cast<double>(u) - cx) * z / fx;
            const double y = (static_cast<double>(v) - cy) * z / fy;
            out_local_fg.emplace_back(static_cast<float>(x), static_cast<float>(y), static_cast<float>(z));
        }
    }

    const size_t min_fg_pts = _is_floor_standing ? 48 : 24;
    if (out_local_fg.size() < min_fg_pts) return false;

    // 2. Sparse 2D Keypoint Tracking (PyrLK + FB < 1.5 px + solvePnPRansac)
    cv::Mat curr_gray;
    if (!rgb.empty() && !_is_floor_standing) {
        if (rgb.channels() == 3) cv::cvtColor(rgb, curr_gray, cv::COLOR_BGR2GRAY);
        else curr_gray = rgb;
    }

    ObjectPose cand = _track_pose;
    cand.valid = true;
    cand.method = "warm_start_icp";
    cand.valid_depth_pts = static_cast<int>(out_local_fg.size());
    cand.sparse_depth_fallback = (out_local_fg.size() < 250);

    bool pnp_used = false;
    bool f2m_used = false;
    if (!curr_gray.empty() && !_is_floor_standing) {
        cv::Matx33d R_pnp = cand.R;
        cv::Vec3d t_pnp = cand.t;
        if (trackKeypointsPyrLKAndPnP(curr_gray, intr, R_pnp, t_pnp)) {
            ObjectPose pnp_probe = cand;
            pnp_probe.R = R_pnp;
            pnp_probe.t = t_pnp;
            if (passesPoseJumpGuard(pnp_probe)) {
                cand.R = R_pnp;
                cand.t = t_pnp;
                pnp_used = true;
            }
        }

        // 2a-bis. Hybrid f2m Canonical Texture Anchor (eliminates SO(2) rotational drift on printed cups/cans!)
        if ((!pnp_used || (_tracked_frames % 8 == 0)) && _landmark_bank.size() >= 12) {
            cv::Matx33d R_f2m = cand.R;
            cv::Vec3d t_f2m = cand.t;
            int f2m_inl = 0;
            const cv::Rect search_roi(x0, y0, roi_w, roi_h);
            if (_landmark_bank.relocalizeOrAnchorPose(curr_gray, depth_z16, intr, R_f2m, t_f2m, &f2m_inl, search_roi) &&
                f2m_inl >= 6) {
                ObjectPose f2m_probe = cand;
                f2m_probe.R = R_f2m;
                f2m_probe.t = t_f2m;
                if (passesPoseJumpGuard(f2m_probe)) {
                    cand.R = R_f2m;
                    cand.t = t_f2m;
                    pnp_used = true;
                    f2m_used = true;
                    _f2m_locked = true;
                }
            }
        }
    }

    // 2b. Centroid Pre-Alignment cho vật trơn ít vân ảnh (khi PyrLK không khóa được >=15 điểm):
    if (!pnp_used && !_is_floor_standing) {
        cand.R = R_pred;
        cand.t = t_pred;
        if (_color_model_valid && out_local_fg.size() >= 48 && cb.getVisibleCadPoints) {
            std::vector<cv::Vec3d> vis_pts;
            cb.getVisibleCadPoints(cand, intr, w, h, vis_pts);
            if (vis_pts.size() >= 20) {
                cv::Vec3d c_obs(0.0, 0.0, 0.0), c_vis(0.0, 0.0, 0.0);
                for (const auto& p : out_local_fg) c_obs += cv::Vec3d(p[0], p[1], p[2]);
                c_obs *= (1.0 / static_cast<double>(out_local_fg.size()));
                for (const auto& vp : vis_pts) c_vis += (cand.R * vp + cand.t);
                c_vis *= (1.0 / static_cast<double>(vis_pts.size()));
                const cv::Vec3d shift = c_obs - c_vis;
                const double sn = cv::norm(shift);
                const double min_sn = first_catchup ? 0.014 : 0.018;
                const double max_sn = first_catchup ? std::max(0.12, 0.55 * diag) : std::max(0.06, 0.35 * diag);
                const double max_dz = std::max(0.045, 0.25 * diag);
                if (sn > min_sn && sn <= max_sn && std::abs(shift[2]) <= max_dz) {
                    cand.t += (first_catchup ? 0.85 : 0.65) * shift;
                }
            }
        }
    }

    // 3. Adaptive Warm-Start 3D ICP + 2D Silhouette (only when eta_depth < 0.65)
    const double eta_depth = cb.computeDepthCoverage
        ? cb.computeDepthCoverage(depth_z16, cand, intr)
        : 0.0;

    IcpObservability6DoF curr_obs;
    if (cb.runLocalIcp && (eta_depth >= 0.30 || !pnp_used) && out_local_fg.size() >= 20) {
        cb.runLocalIcp(rgb, depth_z16, out_local_fg, cand, intr, &curr_obs);
    }

    double sil_cost = 0.0;
    if (!_is_floor_standing && !rgb.empty() && eta_depth < 0.72) {
        // DLR M3T-style differentiable 2D Region Contour lines lock glossy/transparent edges (e.g. CHINSU, clear plastic)
        if (_contour_opt.hasAppearanceModel() && cb.cad_surface_pts && !cb.cad_surface_pts->empty()) {
            cv::Matx33d R_m3t = cand.R;
            cv::Vec3d t_m3t = cand.t;
            const int valid_lines = _contour_opt.refinePoseContourOnly(rgb, *cb.cad_surface_pts, R_m3t, t_m3t, intr, 3);
            if (valid_lines >= 12 && cv::norm(t_m3t - cand.t) <= std::max(0.030, 0.18 * diag)) {
                cand.R = R_m3t;
                cand.t = t_m3t;
            }
        }
        if (cb.runLocalSilhouette && eta_depth < 0.65) {
            sil_cost = cb.runLocalSilhouette(rgb, depth_z16, _floor_plane, _has_floor, cand, intr);
        }
    }
    (void)f2m_used;

    if (cb.finalizeGeometry) {
        cb.finalizeGeometry(cand, intr, w, h);
    }

    // 4. Symmetry-Aware Pose Jump Guard (miễn trừ góc nhảy dọc rot_axes[2] khi Free-Space 360° giải cứu trục yếu)
    const bool is_weak_recheck = (cand.method == "weak_axis_recheck");
    if (!is_weak_recheck && !passesPoseJumpGuard(cand, &curr_obs)) {
        return false;
    }

    // 5. Independent Verification
    if (cb.evaluatePose && !cb.evaluatePose(out_local_fg, depth_z16, sil_cost, cand, intr)) {
        return false;
    }

    // Tracking Sanity Watchdog: transition into OCCLUDED_MEMORY (preserving Re-ID bank!) if quality degrades
    const bool weak_frame = (sil_cost > 6.8) || (cand.inliers_count < 24 && cand.confidence < 0.58f);
    _weak_frames = weak_frame ? (_weak_frames + 1) : 0;
    if (_weak_frames >= 3) {
        enterOccludedMemory();
        return false;
    }

    // Free-Space Violation Watchdog: phá thế khóa chết pose sai (vd cốc nghiêng ôm nhầm bàn tay
    // khiến bề mặt CAD thò ra nền sâu phía sau trong khi confidence 3D vẫn >= 0.55).
    double fs_viol = 0.0;
    if (cb.computeFreeSpaceViolation && !depth_z16.empty() && cand.valid) {
        fs_viol = cb.computeFreeSpaceViolation(depth_z16, cand, intr);
    }
    _last_fs_violation = fs_viol;

    constexpr double kFsImmediateAbort = 0.35;
    constexpr double kFsPersistentThr  = 0.22;
    constexpr int    kFsMaxStreak      = 3;

    if (fs_viol >= kFsImmediateAbort) {
        _fs_violation_streak = kFsMaxStreak;
    } else if (fs_viol >= kFsPersistentThr) {
        ++_fs_violation_streak;
    } else {
        _fs_violation_streak = std::max(0, _fs_violation_streak - 1);
    }

    if ((_tracked_frames % 30 == 0 || _fs_violation_streak > 0) && std::getenv("TMCAD_OBS_LOG") != nullptr) {
        std::cout << "[FS_WATCHDOG] fs_viol=" << std::fixed << std::setprecision(3) << fs_viol
                  << " streak=" << _fs_violation_streak << "/" << kFsMaxStreak << "\n";
    }

    if (_fs_violation_streak >= kFsMaxStreak) {
        enterOccludedMemory();
        out_pose = ObjectPose{};
        out_pose.valid = false;
        out_pose.method = "watchdog_freespace_reset";
        return false;
    }

    // Periodically expand Object-Centric 3D Landmark Bank on novel high-confidence views
    if (!curr_gray.empty() && !_is_floor_standing && (_tracked_frames % 10 == 0) &&
        cand.confidence >= 0.72f && cand.rmse_m <= 0.009) {
        harvestCanonicalLandmarks(curr_gray, rgb, depth_z16, cand, intr, cb);
    }

    // Re-seed 2D keypoints whenever count drops below 25 or after a weak-axis 360° snap
    const bool weak_snapped = (curr_obs.valid && curr_obs.weak_axis_snapped);
    if (!curr_gray.empty() && !_is_floor_standing && (is_weak_recheck || weak_snapped || _kpts_2d.size() < 25)) {
        seedKeypoints2D(curr_gray, rgb, cand, intr, cb);
    }

    // 6. Observability-Aware Deadband + Per-Axis Adaptive EMA:
    //    - Vật đứng yên: khóa cứng chống rung nhiễu depth (±1 mm).
    //    - Vật di chuyển: trục Hessian mạnh bám tức thì (alpha -> 0.92), trục suy biến lọc mạnh hơn để triệt rung.
    //    - Khi trục yếu vừa snap 360°: mở chốt gr=1.0, ar=0.85 để xoay quai ra sau ngay trong 1-2 frame.
    const cv::Vec3d prev_track_t = _track_pose.t;
    const cv::Matx33d prev_track_R = _track_pose.R;
    const ObjectPose cand_verified_raw = cand;
    if (_track_pose.valid && !is_weak_recheck) {
        const cv::Vec3d dt_cam = cand.t - _track_pose.t;
        const cv::Vec3d dr_cam = so3Log(cand.R * _track_pose.R.t());
        const double disp_raw = cv::norm(dt_cam);
        const double ang_raw_deg = cv::norm(dr_cam) * 180.0 / kPi;

        const double disp_obs = curr_obs.valid
            ? observableDeltaNorm(dt_cam, curr_obs.trans_axes, curr_obs.trans_obs)
            : disp_raw;
        const double ang_obs_deg = (curr_obs.valid
            ? observableDeltaNorm(dr_cam, curr_obs.rot_axes, curr_obs.rot_obs)
            : cv::norm(dr_cam)) * 180.0 / kPi;

        if (!weak_snapped && disp_obs < 0.0014 && ang_obs_deg < 0.85 && disp_raw < 0.0035 && ang_raw_deg < 2.5) {
            // Vùng chết (deadband) khi vật đứng yên: giữ nguyên tư thế đã khóa để loại bỏ rung ±1 mm từ cảm biến depth
            cand.t = _track_pose.t;
            cand.R = _track_pose.R;
        } else {
            const double motion_w = std::clamp((disp_obs - 0.0018) / 0.011, 0.0, 1.0);
            const double base_alpha_t = 0.14 + 0.78 * motion_w;
            const double rot_w = std::clamp((ang_obs_deg - 1.0) / 7.5, 0.0, 1.0);
            const double base_alpha_r = 0.12 + 0.76 * std::max(motion_w, rot_w);

            if (curr_obs.valid) {
                cv::Vec3d dt_filt(0.0, 0.0, 0.0);
                cv::Vec3d dr_filt(0.0, 0.0, 0.0);
                for (int k = 0; k < 3; ++k) {
                    const double gt = 0.35 + 0.65 * std::clamp(curr_obs.trans_obs[k] / kTauObs, 0.0, 1.0);
                    double gr = 0.25 + 0.75 * std::clamp(curr_obs.rot_obs[k] / kTauObs, 0.0, 1.0);
                    double ar = base_alpha_r;
                    if (k == 2 && weak_snapped) {
                        gr = 1.0;
                        ar = 1.0;
                    }
                    dt_filt += ((base_alpha_t * gt) * dt_cam.dot(curr_obs.trans_axes[k])) * curr_obs.trans_axes[k];
                    dr_filt += ((ar * gr) * dr_cam.dot(curr_obs.rot_axes[k])) * curr_obs.rot_axes[k];
                }
                cand.t = _track_pose.t + dt_filt;
                if (cv::norm(dr_filt) > 1e-6 && (ang_raw_deg < 45.0 || weak_snapped)) {
                    cand.R = so3Exp(dr_filt) * _track_pose.R;
                }
            } else {
                cand.t = _track_pose.t + base_alpha_t * dt_cam;
                if (cv::norm(dr_cam) > 1e-6 && ang_raw_deg < 45.0) {
                    cand.R = so3Exp(base_alpha_r * dr_cam) * _track_pose.R;
                }
            }
        }
        if (cb.finalizeGeometry) {
            cb.finalizeGeometry(cand, intr, w, h);
        }
        if (cb.evaluatePose && !cb.evaluatePose(out_local_fg, depth_z16, sil_cost, cand, intr)) {
            cand = cand_verified_raw;
            if (cb.finalizeGeometry) {
                cb.finalizeGeometry(cand, intr, w, h);
            }
        }
    }

    if (_track_pose.valid && !_is_floor_standing) {
        cv::Vec3d raw_v = cand.t - prev_track_t;
        const double vn = cv::norm(raw_v);
        if (vn > 0.055) raw_v *= (0.055 / vn);

        cv::Vec3d raw_w = so3Log(cand.R * prev_track_R.t());
        const double wn = cv::norm(raw_w);
        if (wn > 0.35) raw_w *= (0.35 / wn);

        const cv::Vec3d gated_v = curr_obs.valid
            ? gateVectorByObservability(raw_v, curr_obs.trans_axes, curr_obs.trans_obs)
            : raw_v;
        const cv::Vec3d gated_w = curr_obs.valid
            ? gateVectorByObservability(raw_w, curr_obs.rot_axes, curr_obs.rot_obs)
            : cv::Vec3d(0.0, 0.0, 0.0);

        _vel_trans_cam = 0.65 * gated_v + 0.35 * _vel_trans_cam;
        _vel_omega_cam = 0.60 * gated_w + 0.40 * _vel_omega_cam;

        // Xóa thành phần vận tốc góc dọc trục yếu ở frame snap để tránh đà quay quá lố ở frame kế tiếp
        if (weak_snapped) {
            const cv::Vec3d& ax = curr_obs.rot_axes[2];
            _vel_omega_cam -= (_vel_omega_cam.dot(ax)) * ax;
        }
    } else {
        _vel_trans_cam = cv::Vec3d(0.0, 0.0, 0.0);
        _vel_omega_cam = cv::Vec3d(0.0, 0.0, 0.0);
    }

    _last_obs = curr_obs;
    _last_depth_cov = eta_depth;
    if (curr_obs.valid) {
        cand.observability_valid = true;
        cand.weak_rot_axis_count = curr_obs.weak_rot_count;
        cand.weak_trans_axis_count = curr_obs.weak_trans_count;
        cand.rot_cond_ratio = curr_obs.rot_cond_ratio;
        cand.trans_cond_ratio = curr_obs.trans_cond_ratio;
    }
    _state = TrackState::TRACKING;
    _track_pose = cand;
    _lost_streak = 0;
    ++_tracked_frames;

    if (curr_obs.valid && (_tracked_frames % 30 == 1) && std::getenv("TMCAD_OBS_LOG") != nullptr) {
        std::cout << "[OBS] f=" << _tracked_frames
                  << " mu_r=(" << std::fixed << std::setprecision(2)
                  << curr_obs.rot_obs[0] << "," << curr_obs.rot_obs[1] << "," << curr_obs.rot_obs[2] << ")"
                  << " mu_t=(" << curr_obs.trans_obs[0] << "," << curr_obs.trans_obs[1] << "," << curr_obs.trans_obs[2] << ")"
                  << " weak_r=" << curr_obs.weak_rot_count
                  << " weak_t=" << curr_obs.weak_trans_count
                  << " C_norm=" << curr_obs.normal_consistency
                  << " inliers=" << curr_obs.total_inliers
                  << " eta_d=" << eta_depth << "\n";
    }

    out_pose = std::move(cand);
    return true;
}

bool TemporalPoseTracker::tryRelocalizeFromMemory(const cv::Mat& rgb,
                                                  const cv::Mat& depth_z16,
                                                  const CameraIntrinsics& intr,
                                                  const PoseRefinerCallbacks& cb,
                                                  ObjectPose& out_pose,
                                                  std::vector<cv::Vec3f>& out_local_fg)
{
    out_local_fg.clear();
    if (!hasOccludedMemory() || rgb.empty() || depth_z16.empty() || _is_floor_standing) {
        return false;
    }
    ++_occluded_frames;

    cv::Mat gray;
    if (rgb.channels() == 3) cv::cvtColor(rgb, gray, cv::COLOR_BGR2GRAY);
    else gray = rgb;

    cv::Matx33d R_reloc = _frozen_reid_pose.valid ? _frozen_reid_pose.R : cv::Matx33d::eye();
    cv::Vec3d t_reloc = _frozen_reid_pose.valid ? _frozen_reid_pose.t : cv::Vec3d(0.0, 0.0, 0.6);
    int f2m_inl = 0;

    // 1. Fast ROI search near frozen pre-occlusion location first, then full-frame search if object moved!
    bool matched = false;
    if (_frozen_reid_pose.valid && _frozen_reid_pose.bbox_2d.width > 12.0f) {
        const int pad = std::max(80, static_cast<int>(_frozen_reid_pose.bbox_2d.width * 0.9f));
        const cv::Rect local_roi(
            static_cast<int>(_frozen_reid_pose.bbox_2d.x) - pad,
            static_cast<int>(_frozen_reid_pose.bbox_2d.y) - pad,
            static_cast<int>(_frozen_reid_pose.bbox_2d.width) + 2 * pad,
            static_cast<int>(_frozen_reid_pose.bbox_2d.height) + 2 * pad);
        matched = _landmark_bank.relocalizeOrAnchorPose(gray, depth_z16, intr, R_reloc, t_reloc, &f2m_inl, local_roi) &&
                  (f2m_inl >= 7);
    }
    if (!matched && (_occluded_frames % 2 == 1)) {
        matched = _landmark_bank.relocalizeOrAnchorPose(gray, depth_z16, intr, R_reloc, t_reloc, &f2m_inl) &&
                  (f2m_inl >= 8);
    }
    if (!matched) return false;

    // 2. Extract local 3D foreground inside re-localized CAD OBB & verify with ICP + M3T + Free-Space Gate
    const int w = depth_z16.cols;
    const int h = depth_z16.rows;
    const double fx = (intr.fx > 100.0) ? intr.fx : 608.215;
    const double fy = (intr.fy > 100.0) ? intr.fy : 608.128;
    const double cx = (intr.ppx > 10.0) ? intr.ppx : ((intr.cx > 10.0) ? intr.cx : 0.5 * w);
    const double cy = (intr.ppy > 10.0) ? intr.ppy : ((intr.cy > 10.0) ? intr.cy : 0.5 * h);
    const double scale = (intr.depth_scale > 0.0) ? intr.depth_scale : 0.001;

    const double pad_m = std::clamp(0.20 * _cad_diag_m, 0.025, 0.060);
    const cv::Vec3d obb_min = _cad_min - cv::Vec3d(pad_m, pad_m, pad_m);
    const cv::Vec3d obb_max = _cad_max + cv::Vec3d(pad_m, pad_m, pad_m);
    const cv::Vec3d c_cam = R_reloc * (0.5 * (_cad_min + _cad_max)) + t_reloc;
    if (c_cam[2] < 0.14 || c_cam[2] > 2.50) return false;

    const int r_px = std::max(48, static_cast<int>(0.85 * _cad_diag_m * fx / c_cam[2]));
    const int u_mid = static_cast<int>(c_cam[0] * fx / c_cam[2] + cx);
    const int v_mid = static_cast<int>(c_cam[1] * fy / c_cam[2] + cy);
    const int x0 = std::clamp(u_mid - r_px, 0, w - 1);
    const int x1 = std::clamp(u_mid + r_px, 1, w);
    const int y0 = std::clamp(v_mid - r_px, 0, h - 1);
    const int y1 = std::clamp(v_mid + r_px, 1, h);

    const cv::Matx33d R_inv = R_reloc.t();
    out_local_fg.reserve(1024);
    for (int v = y0; v < y1; v += 2) {
        const uint16_t* drow = depth_z16.ptr<uint16_t>(v);
        for (int u = x0; u < x1; u += 2) {
            if (drow[u] == 0) continue;
            const double z = drow[u] * scale;
            const cv::Vec3d p((u - cx) * z / fx, (v - cy) * z / fy, z);
            const cv::Vec3d pl = R_inv * (p - t_reloc);
            if (pl[0] >= obb_min[0] && pl[0] <= obb_max[0] &&
                pl[1] >= obb_min[1] && pl[1] <= obb_max[1] &&
                pl[2] >= obb_min[2] && pl[2] <= obb_max[2]) {
                out_local_fg.emplace_back(static_cast<float>(p[0]), static_cast<float>(p[1]), static_cast<float>(p[2]));
            }
        }
    }
    if (out_local_fg.size() < 24) return false;

    ObjectPose cand = _frozen_reid_pose;
    cand.valid = true;
    cand.R = R_reloc;
    cand.t = t_reloc;
    cand.method = "P2P_REID_RECOVERY";
    cand.valid_depth_pts = static_cast<int>(out_local_fg.size());

    IcpObservability6DoF obs;
    if (cb.runLocalIcp) {
        cb.runLocalIcp(rgb, depth_z16, out_local_fg, cand, intr, &obs);
    }
    if (_contour_opt.hasAppearanceModel() && cb.cad_surface_pts && !cb.cad_surface_pts->empty()) {
        _contour_opt.refinePoseContourOnly(rgb, *cb.cad_surface_pts, cand.R, cand.t, intr, 3);
    }
    if (cb.finalizeGeometry) {
        cb.finalizeGeometry(cand, intr, w, h);
    }
    if (cb.evaluatePose && !cb.evaluatePose(out_local_fg, depth_z16, 0.0, cand, intr)) {
        return false;
    }
    if (cb.computeFreeSpaceViolation && cb.computeFreeSpaceViolation(depth_z16, cand, intr) >= 0.25) {
        return false;
    }

    // Instant recovery succeeded! Restore active tracking slot without global search!
    _state = TrackState::TRACKING;
    _track_pose = cand;
    _frozen_reid_pose = cand;
    _lost_streak = 0;
    _weak_frames = 0;
    _fs_violation_streak = 0;
    _occluded_frames = 0;
    _vel_trans_cam = cv::Vec3d(0.0, 0.0, 0.0);
    _vel_omega_cam = cv::Vec3d(0.0, 0.0, 0.0);
    _f2m_locked = true;
    seedKeypoints2D(gray, rgb, _track_pose, intr, cb);
    out_pose = std::move(cand);
    return true;
}

void TemporalPoseTracker::updateFromGlobal(ObjectPose& global_pose,
                                           const cv::Mat& rgb,
                                           const cv::Vec4d& floor_plane,
                                           bool floor_detected,
                                           const CameraIntrinsics& intr,
                                           const PoseRefinerCallbacks& cb,
                                           const cv::Mat& fg_mask_2d,
                                           const cv::Mat& depth_z16)
{
    if (!_enabled) return;

    if (global_pose.valid) {
        if (_state == TrackState::TRACKING || _state == TrackState::HOLD) {
            // Làm mượt khi Global Re-check quay lại gần vị trí đang track để tránh giật box
            if (_track_pose.valid) {
                const double dt_g = cv::norm(global_pose.t - _track_pose.t);
                const cv::Matx33d R_rel = _track_pose.R.t() * global_pose.R;
                cv::Vec3d rvec(0.0, 0.0, 0.0);
                cv::Rodrigues(cv::Mat(R_rel), rvec);
                const double ang_rad = cv::norm(rvec);
                const double ang_deg = ang_rad * 180.0 / 3.14159265358979323846;
                if (dt_g < 0.035 && ang_deg < 12.0) {
                    const double a = (dt_g < 0.002 && ang_deg < 1.2) ? 0.15 : 0.35;
                    global_pose.t = (1.0 - a) * _track_pose.t + a * global_pose.t;
                    if (ang_rad > 1e-6) {
                        cv::Mat R_step_m;
                        cv::Rodrigues(rvec * a, R_step_m);
                        cv::Matx33d R_step;
                        R_step_m.copyTo(R_step);
                        global_pose.R = _track_pose.R * R_step;
                    }
                    if (cb.finalizeGeometry && !rgb.empty()) {
                        cb.finalizeGeometry(global_pose, intr, rgb.cols, rgb.rows);
                    }
                }
            }
            _track_pose = global_pose;
            _state = TrackState::TRACKING;
            _lost_streak = 0;
            _weak_frames = 0;
        } else {
            bool consistent = false;
            if (_prev_global_pose.valid) {
                const double dt = cv::norm(global_pose.t - _prev_global_pose.t);
                const double dtheta = symmetryAwareRotationDiffDeg(_prev_global_pose.R, global_pose.R);
                consistent = (dt <= std::max(0.12, 0.60 * _cad_diag_m) && dtheta <= 25.0);
            }
            _confirm_streak = consistent ? (_confirm_streak + 1) : 1;
            _prev_global_pose = global_pose;
            const bool strong_first = (global_pose.confidence >= 0.78f &&
                                       global_pose.rmse_m <= 0.006 &&
                                       global_pose.inliers_count >= 50);
            if (_confirm_streak >= 2 || strong_first) {
                _state = TrackState::TRACKING;
                _track_pose = global_pose;
                _vel_trans_cam = cv::Vec3d(0.0, 0.0, 0.0);
                _vel_omega_cam = cv::Vec3d(0.0, 0.0, 0.0);
                _last_obs = IcpObservability6DoF{};
                _last_depth_cov = 1.0;
                _fs_violation_streak = 0;
                _last_fs_violation = 0.0;
                _lost_streak = 0;
                _weak_frames = 0;
                _tracked_frames = 0;
            }
        }
        if (floor_detected) {
            _has_floor = true;
            _floor_plane = floor_plane;
        }
        if (_state == TrackState::TRACKING && !rgb.empty() && !_is_floor_standing) {
            if (!_color_model_valid || !fg_mask_2d.empty()) {
                buildColorAppearanceModel(rgb, fg_mask_2d, _track_pose, intr, cb);
            }
            cv::Mat gray;
            if (rgb.channels() == 3) cv::cvtColor(rgb, gray, cv::COLOR_BGR2GRAY);
            else gray = rgb;
            if (!depth_z16.empty()) {
                harvestCanonicalLandmarks(gray, rgb, depth_z16, _track_pose, intr, cb);
            }
            if (_kpts_2d.size() < 25) {
                seedKeypoints2D(gray, rgb, _track_pose, intr, cb);
            }
            _frozen_reid_pose = _track_pose;
            _occluded_frames = 0;
        }
    } else if (_state == TrackState::TRACKING || _state == TrackState::HOLD) {
        ++_lost_streak;
        if (_lost_streak <= 3 && _track_pose.valid) {
            _state = TrackState::HOLD;
            global_pose = _track_pose;
            global_pose.is_hold = true;
            global_pose.hold_age_frames = _lost_streak;
            global_pose.rmse_m = 0.0;
            global_pose.inliers_count = 0;
            global_pose.inlier_ratio = 0.0;
            global_pose.confidence = 0.0f;
            global_pose.method = "TRACKED/HOLD";
        } else {
            enterOccludedMemory();
        }
    } else {
        _confirm_streak = 0;
        _prev_global_pose = ObjectPose{};
    }
}

} // namespace tmcad

