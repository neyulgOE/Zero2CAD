#include "z2c/engine/ModelFreeTracker.h"

#include <opencv2/calib3d.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/video/tracking.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <queue>

namespace z2c {

namespace {

cv::Vec3d rotToEulerDeg(const cv::Matx33d& R) {
    const double sy = std::sqrt(R(0, 0) * R(0, 0) + R(1, 0) * R(1, 0));
    double rx, ry, rz;
    if (sy > 1e-6) {
        rx = std::atan2(R(2, 1), R(2, 2));
        ry = std::atan2(-R(2, 0), sy);
        rz = std::atan2(R(1, 0), R(0, 0));
    } else {
        rx = std::atan2(-R(1, 2), R(1, 1));
        ry = std::atan2(-R(2, 0), sy);
        rz = 0.0;
    }
    constexpr double kRad2Deg = 180.0 / 3.14159265358979323846;
    return cv::Vec3d(rx * kRad2Deg, ry * kRad2Deg, rz * kRad2Deg);
}

void orthonormalizeRotation(cv::Matx33d& R) {
    cv::Mat U, S, Vt;
    cv::SVDecomp(cv::Mat(R), S, U, Vt);
    cv::Mat Rn = U * Vt;
    if (cv::determinant(Rn) < 0.0) {
        U.col(2) *= -1.0;
        Rn = U * Vt;
    }
    R = cv::Matx33d(reinterpret_cast<const double*>(Rn.ptr<double>(0)));
}

} // namespace

ModelFreeTracker::ModelFreeTracker(int instance_id)
    : _instance_id(instance_id),
      _cfg(),
      _landmark_bank(256),
      _tsdf(128, 0.002) {}

ModelFreeTracker::ModelFreeTracker(int instance_id, const Config& cfg)
    : _instance_id(instance_id),
      _cfg(cfg),
      _landmark_bank(256),
      _tsdf(cfg.tsdf_resolution, cfg.default_voxel_m) {}

void ModelFreeTracker::reset() {
    _state = ModelFreeState::UNINITIALIZED;
    _frame_counter = 0;
    _fused_keyframes = 0;
    _lost_streak = 0;
    _R_co = cv::Matx33d::eye();
    _t_co = cv::Vec3d(0.0, 0.0, 0.5);
    _vel_t = cv::Vec3d(0.0, 0.0, 0.0);
    _vel_w = cv::Vec3d(0.0, 0.0, 0.0);
    _fused_view_dirs_obj.clear();
    _model_pts.clear();
    _model_normals.clear();
    _prev_gray.release();
    _flow_pts_2d.clear();
    _flow_pts_obj.clear();
    _landmark_bank.clear();
    _contour_opt.reset();
    _tsdf.reset(_cfg.tsdf_resolution, _cfg.default_voxel_m);
    _last_obs = IcpObservability6DoF{};
    _last_fg_mask.release();
}

cv::Mat ModelFreeTracker::segmentObjectRegion(const cv::Mat& bgr,
                                              const cv::Mat& depth_z16,
                                              const CameraIntrinsics& intr,
                                              const cv::Point& seed_uv,
                                              const cv::Rect& hint_box) const {
    const int W = depth_z16.cols;
    const int H = depth_z16.rows;
    cv::Mat mask = cv::Mat::zeros(H, W, CV_8UC1);
    if (W < 16 || H < 16 || !intr.valid()) return mask;

    cv::Rect roi = hint_box.empty()
                       ? cv::Rect(std::max(0, seed_uv.x - W / 3),
                                  std::max(0, seed_uv.y - H / 3),
                                  std::min(W, 2 * W / 3),
                                  std::min(H, 2 * H / 3))
                       : (hint_box & cv::Rect(0, 0, W, H));
    if (roi.width < 12 || roi.height < 12) return mask;

    // Find valid seed depth in 9x9 window around seed_uv
    cv::Point best_seed = seed_uv;
    double seed_z = 0.0;
    for (int r = 0; r <= 8 && seed_z <= 0.0; ++r) {
        for (int dy = -r; dy <= r && seed_z <= 0.0; ++dy) {
            for (int dx = -r; dx <= r && seed_z <= 0.0; ++dx) {
                const int ux = std::clamp(seed_uv.x + dx, roi.x, roi.x + roi.width - 1);
                const int vy = std::clamp(seed_uv.y + dy, roi.y, roi.y + roi.height - 1);
                const uint16_t raw = depth_z16.at<uint16_t>(vy, ux);
                if (raw > 0) {
                    const double zm = intr.compensateDepthM(raw * intr.depth_scale);
                    if (zm >= 0.12 && zm <= 2.40) {
                        seed_z = zm;
                        best_seed = cv::Point(ux, vy);
                    }
                }
            }
        }
    }
    if (seed_z <= 0.0) return mask;

    // Optional dominant table-plane estimation on outer border of ROI so region growing stops cleanly at tabletop
    cv::Vec4d support_plane(0, 0, 0, 0);
    bool has_plane = false;
    {
        std::vector<cv::Vec3d> border_pts;
        for (int y = roi.y; y < roi.y + roi.height; y += 4) {
            for (int x = roi.x; x < roi.x + roi.width; x += 4) {
                if (std::abs(x - best_seed.x) < 20 && std::abs(y - best_seed.y) < 20) continue;
                const uint16_t d = depth_z16.at<uint16_t>(y, x);
                if (d == 0) continue;
                const double zm = intr.compensateDepthM(d * intr.depth_scale);
                if (zm < 0.15 || zm > 2.50) continue;
                border_pts.emplace_back((x - intr.principalX()) * zm / intr.fx,
                                        (y - intr.principalY()) * zm / intr.fy,
                                        zm);
            }
        }
        if (border_pts.size() >= 40) {
            int best_inliers = 0;
            const size_t n_bp = border_pts.size();
            for (int it = 0; it < 45; ++it) {
                const auto& p0 = border_pts[(it * 13) % n_bp];
                const auto& p1 = border_pts[(it * 29 + 7) % n_bp];
                const auto& p2 = border_pts[(it * 47 + 19) % n_bp];
                cv::Vec3d n = (p1 - p0).cross(p2 - p0);
                const double nl = cv::norm(n);
                if (nl < 1e-5) continue;
                n *= (1.0 / nl);
                const double d_pl = -n.dot(p0);
                // Seed point itself must lie >= 8mm above the candidate support plane!
                const cv::Vec3d p_seed((best_seed.x - intr.principalX()) * seed_z / intr.fx,
                                       (best_seed.y - intr.principalY()) * seed_z / intr.fy,
                                       seed_z);
                if (std::abs(n.dot(p_seed) + d_pl) < 0.008) continue;

                int inl = 0;
                for (const auto& bp : border_pts) {
                    if (std::abs(n.dot(bp) + d_pl) < 0.006) ++inl;
                }
                if (inl > best_inliers && inl >= static_cast<int>(0.32 * n_bp)) {
                    best_inliers = inl;
                    support_plane = cv::Vec4d(n[0], n[1], n[2], d_pl);
                    has_plane = true;
                }
            }
        }
    }

    // Joint Depth-Continuity + Color-Bounded BFS Region Growing from best_seed
    const cv::Vec3b seed_bgr = bgr.empty() ? cv::Vec3b(128, 128, 128) : bgr.at<cv::Vec3b>(best_seed.y, best_seed.x);
    std::queue<cv::Point> q;
    q.push(best_seed);
    mask.at<uint8_t>(best_seed.y, best_seed.x) = 255;

    static const int kDx[4] = {-1, 1, 0, 0};
    static const int kDy[4] = {0, 0, -1, 1};

    while (!q.empty()) {
        const cv::Point cur = q.front();
        q.pop();
        const double z_cur = intr.compensateDepthM(depth_z16.at<uint16_t>(cur.y, cur.x) * intr.depth_scale);
        const cv::Vec3b c_cur = bgr.empty() ? seed_bgr : bgr.at<cv::Vec3b>(cur.y, cur.x);

        for (int k = 0; k < 4; ++k) {
            const int nx = cur.x + kDx[k];
            const int ny = cur.y + kDy[k];
            if (nx < roi.x || nx >= roi.x + roi.width || ny < roi.y || ny >= roi.y + roi.height) continue;
            if (mask.at<uint8_t>(ny, nx) > 0) continue;

            const uint16_t raw_n = depth_z16.at<uint16_t>(ny, nx);
            if (raw_n == 0) continue;
            const double z_n = intr.compensateDepthM(raw_n * intr.depth_scale);
            if (std::abs(z_n - z_cur) > 0.014 || std::abs(z_n - seed_z) > 0.22) continue;

            if (has_plane) {
                const cv::Vec3d pn((nx - intr.principalX()) * z_n / intr.fx,
                                   (ny - intr.principalY()) * z_n / intr.fy,
                                   z_n);
                const double dist_pl = std::abs(support_plane[0] * pn[0] +
                                                support_plane[1] * pn[1] +
                                                support_plane[2] * pn[2] + support_plane[3]);
                if (dist_pl < 0.006) continue;
            }

            if (!bgr.empty()) {
                const cv::Vec3b c_n = bgr.at<cv::Vec3b>(ny, nx);
                const int c_step = std::abs(int(c_n[0]) - int(c_cur[0])) +
                                   std::abs(int(c_n[1]) - int(c_cur[1])) +
                                   std::abs(int(c_n[2]) - int(c_cur[2]));
                if (c_step > 135 && std::abs(z_n - z_cur) > 0.005) continue;
            }

            mask.at<uint8_t>(ny, nx) = 255;
            q.emplace(nx, ny);
        }
    }

    cv::morphologyEx(mask, mask, cv::MORPH_CLOSE,
                     cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(5, 5)));
    return mask;
}

bool ModelFreeTracker::initFromClick(const RgbdFrame& frame, const cv::Point& click_uv, const std::string& label) {
    if (!frame.valid()) return false;
    cv::Mat mask = segmentObjectRegion(frame.rgb, frame.depth_z16, frame.intrinsics, click_uv, cv::Rect());
    return initFromMask(frame, mask, label);
}

bool ModelFreeTracker::initFromBox(const RgbdFrame& frame, const cv::Rect& roi_box, const std::string& label) {
    if (!frame.valid() || roi_box.width < 12 || roi_box.height < 12) return false;
    const cv::Point center(roi_box.x + roi_box.width / 2, roi_box.y + roi_box.height / 2);
    cv::Mat mask = segmentObjectRegion(frame.rgb, frame.depth_z16, frame.intrinsics, center, roi_box);
    return initFromMask(frame, mask, label);
}

bool ModelFreeTracker::initFromMask(const RgbdFrame& frame, const cv::Mat& fg_mask_u8, const std::string& label) {
    reset();
    if (!frame.valid() || fg_mask_u8.empty()) return false;

    const auto& intr = frame.intrinsics;
    std::vector<cv::Vec3d> pts_cam;
    pts_cam.reserve(8192);

    for (int y = 0; y < fg_mask_u8.rows; ++y) {
        const auto* mr = fg_mask_u8.ptr<uint8_t>(y);
        const auto* dr = frame.depth_z16.ptr<uint16_t>(y);
        for (int x = 0; x < fg_mask_u8.cols; ++x) {
            if (mr[x] == 0 || dr[x] == 0) continue;
            const double zm = intr.compensateDepthM(dr[x] * intr.depth_scale);
            if (zm >= 0.12 && zm <= 2.50) {
                pts_cam.emplace_back((x - intr.principalX()) * zm / intr.fx,
                                     (y - intr.principalY()) * zm / intr.fy,
                                     zm);
            }
        }
    }
    if (pts_cam.size() < 40) return false;

    // Robust median centroid in camera space for canonical initial object origin
    std::vector<double> xs, ys, zs;
    xs.reserve(pts_cam.size()); ys.reserve(pts_cam.size()); zs.reserve(pts_cam.size());
    for (const auto& p : pts_cam) {
        xs.push_back(p[0]); ys.push_back(p[1]); zs.push_back(p[2]);
    }
    auto med = [](std::vector<double>& v) {
        std::nth_element(v.begin(), v.begin() + v.size() / 2, v.end());
        return v[v.size() / 2];
    };
    _t_co = cv::Vec3d(med(xs), med(ys), med(zs));
    _R_co = cv::Matx33d::eye();
    _label = label;

    // Estimate initial span to scale Object-Centric TSDF voxel size cleanly (volume = 2.4x initial span)
    cv::Vec3d mn(1e9, 1e9, 1e9), mx(-1e9, -1e9, -1e9);
    for (const auto& p : pts_cam) {
        const cv::Vec3d po = p - _t_co;
        if (cv::norm(po) > 0.35) continue;
        for (int k = 0; k < 3; ++k) {
            mn[k] = std::min(mn[k], po[k]);
            mx[k] = std::max(mx[k], po[k]);
        }
    }
    const double init_span = std::max({0.06, mx[0] - mn[0], mx[1] - mn[1], mx[2] - mn[2]});
    const double adaptive_voxel = std::clamp((init_span * 2.4) / _cfg.tsdf_resolution, 0.0012, 0.006);
    _tsdf.reset(_cfg.tsdf_resolution, adaptive_voxel);

    // Fuse frame 0 into TSDF and extract initial surface point cloud
    _tsdf.integrateFrame(frame.rgb, frame.depth_z16, fg_mask_u8, intr, _R_co, _t_co);
    _tsdf.extractSurfaceCloud(_model_pts, _model_normals, &_bbox_min_obj, &_bbox_max_obj, 1);
    if (_model_pts.empty()) {
        // Fallback direct point cloud if 1-frame TSDF zero-crossing needs >=2 weight
        _bbox_min_obj = mn;
        _bbox_max_obj = mx;
        const size_t step = std::max<size_t>(1, pts_cam.size() / 1500);
        for (size_t i = 0; i < pts_cam.size(); i += step) {
            const cv::Vec3d po = pts_cam[i] - _t_co;
            _model_pts.emplace_back(static_cast<float>(po[0]), static_cast<float>(po[1]), static_cast<float>(po[2]));
            _model_normals.emplace_back(0.0f, 0.0f, -1.0f);
        }
    }
    _obj_diag_m = std::max(0.05, cv::norm(_bbox_max_obj - _bbox_min_obj));

    if (!frame.rgb.empty()) {
        _contour_opt.updateAppearanceModel(frame.rgb, fg_mask_u8);
        cv::Mat gray;
        cv::cvtColor(frame.rgb, gray, cv::COLOR_BGR2GRAY);
        _landmark_bank.harvestKeypoints(gray, frame.depth_z16, fg_mask_u8, intr, _R_co, _t_co, 0);
        seedOpticalFlowPoints(gray, frame.depth_z16, fg_mask_u8, intr, _R_co, _t_co);
        _prev_gray = gray;
    }

    _fused_view_dirs_obj.push_back(cv::Vec3d(0.0, 0.0, -1.0));
    _fused_keyframes = 1;
    _last_fg_mask = fg_mask_u8.clone();
    _state = ModelFreeState::TRACKING;
    return true;
}

cv::Mat ModelFreeTracker::segmentForegroundNearPose(const cv::Mat& bgr,
                                                    const cv::Mat& depth_z16,
                                                    const CameraIntrinsics& intr,
                                                    const cv::Matx33d& R,
                                                    const cv::Vec3d& t) const {
    const int W = depth_z16.cols;
    const int H = depth_z16.rows;
    cv::Mat mask = cv::Mat::zeros(H, W, CV_8UC1);
    const double radius_m = std::max(0.05, 0.68 * _obj_diag_m);
    const double radius_sq = radius_m * radius_m;

    const cv::Vec3d c_obj = 0.5 * (_bbox_min_obj + _bbox_max_obj);
    const cv::Vec3d c_cam = R * c_obj + t;
    if (c_cam[2] <= 0.10) return mask;

    const double px_rad = std::max(32.0, radius_m * intr.fx / c_cam[2] * 1.25);
    const int u0 = std::max(0, static_cast<int>(c_cam[0] * intr.fx / c_cam[2] + intr.principalX() - px_rad));
    const int u1 = std::min(W, static_cast<int>(c_cam[0] * intr.fx / c_cam[2] + intr.principalX() + px_rad));
    const int v0 = std::max(0, static_cast<int>(c_cam[1] * intr.fy / c_cam[2] + intr.principalY() - px_rad));
    const int v1 = std::min(H, static_cast<int>(c_cam[1] * intr.fy / c_cam[2] + intr.principalY() + px_rad));

    const cv::Matx33d R_oc = R.t();
    for (int y = v0; y < v1; ++y) {
        const auto* dr = depth_z16.ptr<uint16_t>(y);
        auto* mr = mask.ptr<uint8_t>(y);
        for (int x = u0; x < u1; ++x) {
            if (dr[x] == 0) continue;
            const double zm = intr.compensateDepthM(dr[x] * intr.depth_scale);
            const cv::Vec3d pc((x - intr.principalX()) * zm / intr.fx,
                               (y - intr.principalY()) * zm / intr.fy,
                               zm);
            const cv::Vec3d d_center = pc - c_cam;
            if (d_center.dot(d_center) > radius_sq) continue;

            const cv::Vec3d po = R_oc * (pc - t);
            const double margin = 0.020;
            if (po[0] >= _bbox_min_obj[0] - margin && po[0] <= _bbox_max_obj[0] + margin &&
                po[1] >= _bbox_min_obj[1] - margin && po[1] <= _bbox_max_obj[1] + margin &&
                po[2] >= _bbox_min_obj[2] - margin && po[2] <= _bbox_max_obj[2] + margin) {
                mr[x] = 255;
            }
        }
    }
    (void)bgr;
    return mask;
}

void ModelFreeTracker::seedOpticalFlowPoints(const cv::Mat& gray,
                                             const cv::Mat& depth_z16,
                                             const cv::Mat& fg_mask_u8,
                                             const CameraIntrinsics& intr,
                                             const cv::Matx33d& R,
                                             const cv::Vec3d& t) {
    _flow_pts_2d.clear();
    _flow_pts_obj.clear();
    if (gray.empty() || depth_z16.empty() || fg_mask_u8.empty()) return;

    std::vector<cv::Point2f> corners;
    cv::goodFeaturesToTrack(gray, corners, 96, 0.015, 7.0, fg_mask_u8);
    if (corners.empty()) return;

    const cv::Matx33d R_oc = R.t();
    for (const auto& pt : corners) {
        const int u = static_cast<int>(std::round(pt.x));
        const int v = static_cast<int>(std::round(pt.y));
        if (u < 1 || u >= depth_z16.cols - 1 || v < 1 || v >= depth_z16.rows - 1) continue;
        const uint16_t raw = depth_z16.at<uint16_t>(v, u);
        if (raw == 0) continue;
        const double zm = intr.compensateDepthM(raw * intr.depth_scale);
        if (zm < 0.12 || zm > 2.50) continue;

        const cv::Vec3d pc((pt.x - intr.principalX()) * zm / intr.fx,
                           (pt.y - intr.principalY()) * zm / intr.fy,
                           zm);
        const cv::Vec3d po = R_oc * (pc - t);
        _flow_pts_2d.push_back(pt);
        _flow_pts_obj.emplace_back(static_cast<float>(po[0]),
                                   static_cast<float>(po[1]),
                                   static_cast<float>(po[2]));
    }
}

bool ModelFreeTracker::trackPyrLKAndPnP(const cv::Mat& gray,
                                        const CameraIntrinsics& intr,
                                        cv::Matx33d& io_R,
                                        cv::Vec3d& io_t,
                                        int* out_inliers) {
    if (_prev_gray.empty() || gray.empty() || _flow_pts_2d.size() < 8) return false;

    std::vector<cv::Point2f> next_pts, back_pts;
    std::vector<uint8_t> st_fwd, st_bwd;
    std::vector<float> err;

    cv::calcOpticalFlowPyrLK(_prev_gray, gray, _flow_pts_2d, next_pts, st_fwd, err,
                             cv::Size(15, 15), 3);
    cv::calcOpticalFlowPyrLK(gray, _prev_gray, next_pts, back_pts, st_bwd, err,
                             cv::Size(15, 15), 3);

    std::vector<cv::Point2f> good_2d;
    std::vector<cv::Point3f> good_3d;
    for (size_t i = 0; i < _flow_pts_2d.size(); ++i) {
        if (!st_fwd[i] || !st_bwd[i]) continue;
        if (cv::norm(_flow_pts_2d[i] - back_pts[i]) > 1.5f) continue;
        if (next_pts[i].x < 2 || next_pts[i].x >= gray.cols - 2 ||
            next_pts[i].y < 2 || next_pts[i].y >= gray.rows - 2) continue;
        good_2d.push_back(next_pts[i]);
        good_3d.push_back(_flow_pts_obj[i]);
    }

    _flow_pts_2d = good_2d;
    _flow_pts_obj = good_3d;
    if (good_2d.size() < 6) return false;

    const cv::Mat K = (cv::Mat_<double>(3, 3) <<
        intr.fx, 0.0, intr.principalX(),
        0.0, intr.fy, intr.principalY(),
        0.0, 0.0, 1.0);

    cv::Mat rvec, tvec = (cv::Mat_<double>(3, 1) << io_t[0], io_t[1], io_t[2]);
    cv::Rodrigues(cv::Mat(io_R), rvec);
    cv::Mat inliers;
    const bool ok = cv::solvePnPRansac(good_3d, good_2d, K, cv::noArray(),
                                       rvec, tvec, true, 80, 3.0f, 0.99,
                                       inliers, cv::SOLVEPNP_ITERATIVE);
    if (!ok || inliers.rows < 6) return false;

    cv::Mat R_mat;
    cv::Rodrigues(rvec, R_mat);
    io_R = cv::Matx33d(reinterpret_cast<const double*>(R_mat.ptr<double>(0)));
    io_t = cv::Vec3d(tvec.at<double>(0), tvec.at<double>(1), tvec.at<double>(2));
    if (out_inliers) *out_inliers = inliers.rows;
    return true;
}

bool ModelFreeTracker::refineJointIcpAndContour(const cv::Mat& bgr,
                                                const cv::Mat& depth_z16,
                                                const cv::Mat& fg_mask_u8,
                                                const CameraIntrinsics& intr,
                                                cv::Matx33d& io_R,
                                                cv::Vec3d& io_t,
                                                double& out_rmse_m,
                                                int& out_inliers,
                                                IcpObservability6DoF& out_obs) const {
    if (_model_pts.empty() || depth_z16.empty() || !intr.valid()) return false;

    const int W = depth_z16.cols;
    const int H = depth_z16.rows;
    const double fx = intr.fx;
    const double fy = intr.fy;
    const double cx = intr.principalX();
    const double cy = intr.principalY();

    cv::Matx33d R = io_R;
    cv::Vec3d t = io_t;
    double rmse = 0.0;
    int inliers = 0;

    for (int iter = 0; iter < 5; ++iter) {
        const double tukey_c = std::max(0.008, 0.030 - iter * 0.005);
        cv::Matx<double, 6, 6> H_icp = cv::Matx<double, 6, 6>::zeros();
        cv::Vec<double, 6> b_icp = cv::Vec<double, 6>::all(0.0);

        const cv::Vec3d pivot_cam = t;
        double sq_sum = 0.0;
        int cnt = 0;

        const size_t step = std::max<size_t>(1, _model_pts.size() / 900);
        for (size_t i = 0; i < _model_pts.size(); i += step) {
            const cv::Vec3d po(_model_pts[i][0], _model_pts[i][1], _model_pts[i][2]);
            const cv::Vec3d no(_model_normals[i][0], _model_normals[i][1], _model_normals[i][2]);
            const cv::Vec3d q = R * po + t;
            if (q[2] <= 0.10) continue;

            cv::Vec3d n_cam = R * no;
            const double nl = cv::norm(n_cam);
            if (nl < 0.2) continue;
            n_cam *= (1.0 / nl);
            // Orient normal toward camera for signed surface check
            if (n_cam.dot(q) > 0.0) n_cam = -n_cam;

            const int u = static_cast<int>(std::round(q[0] * fx / q[2] + cx));
            const int v = static_cast<int>(std::round(q[1] * fy / q[2] + cy));
            if (u < 1 || u >= W - 1 || v < 1 || v >= H - 1) continue;
            if (!fg_mask_u8.empty() && fg_mask_u8.at<uint8_t>(v, u) == 0) continue;

            const uint16_t raw_z = depth_z16.at<uint16_t>(v, u);
            if (raw_z == 0) continue;
            const double zm = intr.compensateDepthM(raw_z * intr.depth_scale);
            const cv::Vec3d p_obs((u - cx) * zm / fx, (v - cy) * zm / fy, zm);

            const double r = (p_obs - q).dot(n_cam);
            const double abs_r = std::abs(r);
            if (abs_r >= tukey_c) continue;

            // GNC schedule: Huber on iter 0, Tukey biweight on iters 1..4
            double w = 1.0;
            if (iter == 0) {
                const double huber_k = 0.012;
                w = (abs_r <= huber_k) ? 1.0 : (huber_k / abs_r);
            } else {
                const double u_t = r / tukey_c;
                const double om = 1.0 - u_t * u_t;
                w = om * om;
            }

            const cv::Vec3d lever = (q - pivot_cam).cross(n_cam);
            const double J[6] = {lever[0], lever[1], lever[2], n_cam[0], n_cam[1], n_cam[2]};
            for (int ri = 0; ri < 6; ++ri) {
                b_icp[ri] += w * J[ri] * r;
                for (int ci = 0; ci < 6; ++ci) {
                    H_icp(ri, ci) += w * J[ri] * J[ci];
                }
            }
            sq_sum += r * r;
            ++cnt;
        }

        // Fuse DLR M3T 2D Contour Region optimization into degenerate / low-depth axes!
        ContourLinearSystem6D sys_m3t;
        if (!bgr.empty() && _contour_opt.hasAppearanceModel()) {
            sys_m3t = _contour_opt.computeSystem(bgr, _model_pts, R, t, pivot_cam, intr, 8, 96);
        }

        if (cnt < 10 && sys_m3t.valid_lines < 12) break;

        out_obs = analyzeHessianSchur6x6(H_icp, _obj_diag_m, cnt);
        const double depth_cov = std::clamp(static_cast<double>(cnt) / 180.0, 0.0, 1.0);
        const double w_m3t = (depth_cov < 0.65) ? 1.5 : 0.45;

        cv::Matx<double, 6, 6> H_joint = H_icp + w_m3t * sys_m3t.H;
        cv::Vec<double, 6> b_joint = b_icp + w_m3t * sys_m3t.b;

        // Selective degenerate-subspace Tikhonov damping along weak Schur axes
        for (int k = 0; k < 6; ++k) {
            H_joint(k, k) += (k < 3) ? 1e-4 : 2e-3;
        }

        cv::Vec<double, 6> dx;
        if (!cv::solve(H_joint, b_joint, dx, cv::DECOMP_CHOLESKY)) break;

        cv::Vec3d dw(dx[0], dx[1], dx[2]);
        cv::Vec3d dt(dx[3], dx[4], dx[5]);
        const double wn = cv::norm(dw);
        if (wn > 0.20) dw *= (0.20 / wn);
        const double tn = cv::norm(dt);
        if (tn > 0.03) dt *= (0.03 / tn);

        R = so3Exp(dw) * R;
        t = t + dt;
        orthonormalizeRotation(R);

        inliers = cnt;
        rmse = (cnt > 0) ? std::sqrt(sq_sum / static_cast<double>(cnt)) : 0.005;
        if (wn < 1e-3 && tn < 1.5e-4) break;
    }

    if (inliers < 10) return false;
    io_R = R;
    io_t = t;
    out_rmse_m = rmse;
    out_inliers = inliers;
    return true;
}

ObjectPose ModelFreeTracker::processFrame(const RgbdFrame& frame) {
    const auto t0 = std::chrono::steady_clock::now();
    ++_frame_counter;

    if (_state == ModelFreeState::UNINITIALIZED || !frame.valid()) {
        return ObjectPose{};
    }

    const auto& intr = frame.intrinsics;
    cv::Mat gray;
    if (!frame.rgb.empty()) {
        cv::cvtColor(frame.rgb, gray, cv::COLOR_BGR2GRAY);
    }

    // ── Case 1: OCCLUDED_MEMORY — Instant Point2Pose Re-Localization ─────────
    if (_state == ModelFreeState::OCCLUDED_MEMORY) {
        cv::Matx33d R_reloc = _R_co;
        cv::Vec3d t_reloc = _t_co;
        int f2m_inliers = 0;
        if (!gray.empty() &&
            _landmark_bank.relocalizeOrAnchorPose(gray, frame.depth_z16, intr, R_reloc, t_reloc, &f2m_inliers)) {
            cv::Mat fg = segmentForegroundNearPose(frame.rgb, frame.depth_z16, intr, R_reloc, t_reloc);
            double rmse = 0.0;
            int icp_inl = 0;
            IcpObservability6DoF obs;
            if (refineJointIcpAndContour(frame.rgb, frame.depth_z16, fg, intr, R_reloc, t_reloc, rmse, icp_inl, obs) &&
                rmse <= _cfg.max_icp_rmse_m * 1.4) {
                _R_co = R_reloc;
                _t_co = t_reloc;
                _vel_t = cv::Vec3d(0, 0, 0);
                _vel_w = cv::Vec3d(0, 0, 0);
                _lost_streak = 0;
                _state = ModelFreeState::TRACKING;
                _last_obs = obs;
                _last_fg_mask = fg;
                seedOpticalFlowPoints(gray, frame.depth_z16, fg, intr, _R_co, _t_co);
                _prev_gray = gray;

                _last_latency_ms = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - t0).count();
                return buildOutputPose(true, _R_co, _t_co, rmse, icp_inl, 0.86f, "P2P_RELOCALIZED", intr);
            }
        }
        _prev_gray = gray;
        _last_latency_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t0).count();
        return ObjectPose{};
    }

    // ── Case 2: Active Causal Hybrid Tracking (f2f + f2m + Joint ICP/M3T) ───
    cv::Matx33d R_pred = so3Exp(_vel_w) * _R_co;
    cv::Vec3d t_pred = _t_co + _vel_t;
    orthonormalizeRotation(R_pred);

    int flow_inliers = 0;
    const bool ok_flow = trackPyrLKAndPnP(gray, intr, R_pred, t_pred, &flow_inliers);

    // Periodic or drift-correcting f2m anchor check against Object-Centric Landmark Bank
    if (!ok_flow || (_frame_counter % 8 == 0 && _landmark_bank.size() >= 16)) {
        cv::Matx33d R_f2m = R_pred;
        cv::Vec3d t_f2m = t_pred;
        int f2m_inl = 0;
        const cv::Vec3d c_cam = R_pred * (0.5 * (_bbox_min_obj + _bbox_max_obj)) + t_pred;
        cv::Rect search_roi;
        if (c_cam[2] > 0.12) {
            const int r_px = static_cast<int>(std::max(80.0, _obj_diag_m * intr.fx / c_cam[2]));
            const int cu = static_cast<int>(c_cam[0] * intr.fx / c_cam[2] + intr.principalX());
            const int cv_y = static_cast<int>(c_cam[1] * intr.fy / c_cam[2] + intr.principalY());
            search_roi = cv::Rect(cu - r_px, cv_y - r_px, 2 * r_px, 2 * r_px);
        }
        if (_landmark_bank.relocalizeOrAnchorPose(gray, frame.depth_z16, intr, R_f2m, t_f2m, &f2m_inl, search_roi)) {
            if (!ok_flow || cv::norm(t_f2m - _t_co) < std::max(0.10, 0.8 * _obj_diag_m)) {
                R_pred = R_f2m;
                t_pred = t_f2m;
            }
        }
    }

    cv::Mat fg_mask = segmentForegroundNearPose(frame.rgb, frame.depth_z16, intr, R_pred, t_pred);
    double rmse_m = 0.0;
    int icp_inliers = 0;
    IcpObservability6DoF obs;
    const bool ok_icp = refineJointIcpAndContour(frame.rgb, frame.depth_z16, fg_mask, intr,
                                                 R_pred, t_pred, rmse_m, icp_inliers, obs);

    // Pose-Jump Guard
    const double jump_t = cv::norm(t_pred - _t_co);
    const double jump_r_deg = cv::norm(so3Log(R_pred * _R_co.t())) * (180.0 / 3.14159265358979323846);
    const bool jump_ok = (jump_t <= std::max(0.09, 0.65 * _obj_diag_m)) && (jump_r_deg <= 32.0);

    if (!ok_icp || !jump_ok || rmse_m > _cfg.max_icp_rmse_m) {
        ++_lost_streak;
        _prev_gray = gray;
        if (_lost_streak <= 3) {
            _state = ModelFreeState::HOLD;
            _last_latency_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t0).count();
            return buildOutputPose(true, _R_co, _t_co, 0.008, 12, 0.62f, "P2P_HOLD", intr);
        }
        // Enter OCCLUDED_MEMORY (freeze map, wait for instant f2m recovery when hand/occluder clears)
        _state = ModelFreeState::OCCLUDED_MEMORY;
        _vel_t = cv::Vec3d(0, 0, 0);
        _vel_w = cv::Vec3d(0, 0, 0);
        _last_latency_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t0).count();
        return ObjectPose{};
    }

    // Observability-gated SE(3) velocity update (zeros velocity along unobservable axes!)
    cv::Vec3d raw_vt = t_pred - _t_co;
    cv::Vec3d raw_vw = so3Log(R_pred * _R_co.t());
    if (obs.has_weak_rot_axis) {
        raw_vw -= raw_vw.dot(obs.weak_axis_cam) * obs.weak_axis_cam;
    }
    _vel_t = 0.55 * _vel_t + 0.35 * raw_vt;
    _vel_w = 0.50 * _vel_w + 0.30 * raw_vw;

    _R_co = R_pred;
    _t_co = t_pred;
    _lost_streak = 0;
    _state = ModelFreeState::TRACKING;
    _last_obs = obs;
    _last_fg_mask = fg_mask;

    // ── Schur Map-Growth Gate & Live Object-Centric TSDF Update ─────────────
    if (_cfg.enable_live_tsdf && rmse_m <= 0.010 && icp_inliers >= 32) {
        cv::Vec3d view_dir_obj = -(_R_co.t() * _t_co);
        const double vl = cv::norm(view_dir_obj);
        if (vl > 1e-6) view_dir_obj *= (1.0 / vl);

        double min_angle_deg = 180.0;
        for (const auto& vd : _fused_view_dirs_obj) {
            const double c = std::clamp(view_dir_obj.dot(vd), -1.0, 1.0);
            min_angle_deg = std::min(min_angle_deg, std::acos(c) * (180.0 / 3.14159265358979323846));
        }

        if (min_angle_deg >= _cfg.map_growth_angle_deg || _fused_keyframes < 3) {
            _tsdf.integrateFrame(frame.rgb, frame.depth_z16, fg_mask, intr, _R_co, _t_co);
            if (_cfg.enable_visual_hull && (_fused_keyframes % 3 == 0)) {
                _tsdf.carveVisualHull(fg_mask, intr, _R_co, _t_co, 4);
            }
            _tsdf.extractSurfaceCloud(_model_pts, _model_normals, &_bbox_min_obj, &_bbox_max_obj, 2);
            _obj_diag_m = std::max(0.05, cv::norm(_bbox_max_obj - _bbox_min_obj));

            if (!gray.empty()) {
                _landmark_bank.harvestKeypoints(gray, frame.depth_z16, fg_mask, intr, _R_co, _t_co, _frame_counter);
                _contour_opt.updateAppearanceModel(frame.rgb, fg_mask);
            }
            _fused_view_dirs_obj.push_back(view_dir_obj);
            ++_fused_keyframes;
        }
    }

    if (_flow_pts_2d.size() < 28 && !gray.empty()) {
        seedOpticalFlowPoints(gray, frame.depth_z16, fg_mask, intr, _R_co, _t_co);
    }
    _prev_gray = gray;

    const float conf = static_cast<float>(std::clamp(0.72 + 0.25 * (1.0 - rmse_m / _cfg.max_icp_rmse_m), 0.65, 0.98));
    _last_latency_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t0).count();
    return buildOutputPose(true, _R_co, _t_co, rmse_m, icp_inliers, conf, "P2P_TRACKING", intr);
}

ObjectPose ModelFreeTracker::buildOutputPose(bool valid,
                                             const cv::Matx33d& R,
                                             const cv::Vec3d& t,
                                             double rmse_m,
                                             int inliers,
                                             float conf,
                                             const std::string& method_tag,
                                             const CameraIntrinsics& intr) const {
    ObjectPose p;
    p.valid = valid;
    p.instance_id = _instance_id;
    p.is_model_free = true;
    p.surface_coverage_ratio = _tsdf.computeAngularCoverageRatio();
    p.model_name = _label;
    p.method = method_tag;
    p.R = R;
    p.t = t;
    p.t_glass = cv::Vec3d(t[0] + intr.glass_offset_x_m,
                          t[1] + intr.glass_offset_y_m,
                          t[2] + intr.glass_offset_z_m);
    const cv::Vec3d rpy = rotToEulerDeg(R);
    p.roll_deg = rpy[0];
    p.pitch_deg = rpy[1];
    p.yaw_deg = rpy[2];
    p.rmse_m = rmse_m;
    p.inliers_count = inliers;
    p.inlier_ratio = std::clamp(inliers / 120.0, 0.0, 1.0);
    p.confidence = conf;

    // Project 8 OBB corners
    const double x0 = _bbox_min_obj[0], y0 = _bbox_min_obj[1], z0 = _bbox_min_obj[2];
    const double x1 = _bbox_max_obj[0], y1 = _bbox_max_obj[1], z1 = _bbox_max_obj[2];
    const cv::Vec3d corners_obj[8] = {
        {x0, y0, z0}, {x1, y0, z0}, {x1, y1, z0}, {x0, y1, z0},
        {x0, y0, z1}, {x1, y0, z1}, {x1, y1, z1}, {x0, y1, z1}
    };
    float umin = 1e9f, vmin = 1e9f, umax = -1e9f, vmax = -1e9f;
    p.corners_2d.reserve(8);
    for (const auto& co : corners_obj) {
        const cv::Vec3d cc = R * co + t;
        const double zc = std::max(0.05, cc[2]);
        const float u = static_cast<float>(cc[0] * intr.fx / zc + intr.principalX());
        const float v = static_cast<float>(cc[1] * intr.fy / zc + intr.principalY());
        p.corners_2d.emplace_back(u, v);
        umin = std::min(umin, u); vmin = std::min(vmin, v);
        umax = std::max(umax, u); vmax = std::max(vmax, v);
    }
    if (umax > umin && vmax > vmin) {
        p.bbox_2d = cv::Rect2f(umin, vmin, umax - umin, vmax - vmin);
    }
    return p;
}

void ModelFreeTracker::drawOverlay(cv::Mat& vis_bgr, const ObjectPose& pose, const CameraIntrinsics& intr) const {
    if (vis_bgr.empty() || !pose.valid || pose.corners_2d.size() != 8) return;

    const cv::Scalar box_col(255, 196, 0); // Cyan-Gold for Model-Free Point2Pose objects
    static const int kEdges[12][2] = {
        {0,1},{1,2},{2,3},{3,0},
        {4,5},{5,6},{6,7},{7,4},
        {0,4},{1,5},{2,6},{3,7}
    };
    for (const auto& e : kEdges) {
        cv::line(vis_bgr, pose.corners_2d[e[0]], pose.corners_2d[e[1]], box_col, 2, cv::LINE_AA);
    }

    // Draw 3D coordinate triad at object center
    const double axis_len = std::max(0.04, 0.35 * _obj_diag_m);
    auto proj = [&](const cv::Vec3d& po) -> cv::Point {
        const cv::Vec3d pc = pose.R * po + pose.t;
        const double z = std::max(0.05, pc[2]);
        return cv::Point(static_cast<int>(std::round(pc[0] * intr.fx / z + intr.principalX())),
                         static_cast<int>(std::round(pc[1] * intr.fy / z + intr.principalY())));
    };
    const cv::Point o = proj(cv::Vec3d(0, 0, 0));
    cv::line(vis_bgr, o, proj(cv::Vec3d(axis_len, 0, 0)), cv::Scalar(60, 60, 255), 2, cv::LINE_AA);
    cv::line(vis_bgr, o, proj(cv::Vec3d(0, axis_len, 0)), cv::Scalar(60, 230, 60), 2, cv::LINE_AA);
    cv::line(vis_bgr, o, proj(cv::Vec3d(0, 0, axis_len)), cv::Scalar(255, 120, 40), 2, cv::LINE_AA);

    char hud[128];
    std::snprintf(hud, sizeof(hud), "[#%d %s] Cov:%.0f%% RMSE:%.1fmm (%s)",
                  pose.instance_id, pose.model_name.c_str(),
                  pose.surface_coverage_ratio * 100.0f,
                  pose.rmse_m * 1000.0,
                  pose.method.c_str());
    cv::putText(vis_bgr, hud,
                cv::Point(std::max(6, static_cast<int>(pose.bbox_2d.x)),
                          std::max(22, static_cast<int>(pose.bbox_2d.y) - 6)),
                cv::FONT_HERSHEY_SIMPLEX, 0.48, box_col, 2, cv::LINE_AA);
}

CanonicalMesh ModelFreeTracker::extractLiveMesh(bool color_by_coverage) const {
    return _tsdf.extractMesh(color_by_coverage, (_fused_keyframes >= 2) ? 2 : 1);
}

CanonicalMesh ModelFreeTracker::crystallizeToCanonicalMesh() const {
    CanonicalMesh m = _tsdf.extractMesh(false, (_fused_keyframes >= 2) ? 2 : 1);
    if (m.empty()) return m;
    m.name = _label;
    m.keepLargestConnectedComponent();
    m.normalizeToCanonicalMetric(false, 1.0);
    return m;
}

} // namespace z2c
