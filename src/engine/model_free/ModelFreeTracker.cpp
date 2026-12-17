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

// Fast YCrCb human skin detector to peel gripping fingers during In-Hand 360° scanning
inline bool isHumanSkinBgr(const cv::Vec3b& bgr) noexcept {
    const int b = bgr[0], g = bgr[1], r = bgr[2];
    if (r <= 65 || g <= 35 || b <= 20 || r <= g || r <= b || (r - std::min(g, b)) <= 12) {
        return false;
    }
    const int y  = (77 * r + 150 * g + 29 * b) >> 8;
    const int cr = (((r - y) * 183) >> 8) + 128;
    const int cb = (((b - y) * 144) >> 8) + 128;
    return (y >= 45) && (cr >= 134 && cr <= 176) && (cb >= 77 && cb <= 127);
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
    _mesh_revision = 0;
    _lost_streak = 0;
    _object_is_skin_toned = false;
    _has_support_plane = false;
    _support_plane = cv::Vec4d(0.0, 0.0, 0.0, 0.0);
    _init_obj_radius_m = 0.08;
    _prev_fused_t = cv::Vec3d(0.0, 0.0, 0.0);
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

bool ModelFreeTracker::detectSupportPlane(const cv::Mat& depth_z16,
                                            const CameraIntrinsics& intr,
                                            const cv::Rect& obj_roi,
                                            const cv::Vec3d& seed_cam,
                                            cv::Vec4d& out_plane) const {
    const int W = depth_z16.cols;
    const int H = depth_z16.rows;
    if (W < 32 || H < 32 || !intr.valid()) return false;

    const cv::Rect inner = obj_roi & cv::Rect(0, 0, W, H);
    const int pad_x = std::max(50, static_cast<int>(inner.width * 0.75));
    const int pad_y = std::max(45, static_cast<int>(inner.height * 0.75));
    const cv::Rect outer = cv::Rect(inner.x - pad_x, inner.y - pad_y,
                                    inner.width + 2 * pad_x, inner.height + 2 * pad_y) & cv::Rect(0, 0, W, H);

    std::vector<cv::Vec3d> bg_pts;
    bg_pts.reserve(1024);
    for (int y = outer.y; y < outer.y + outer.height; y += 5) {
        const auto* dr = depth_z16.ptr<uint16_t>(y);
        for (int x = outer.x; x < outer.x + outer.width; x += 5) {
            if (inner.contains(cv::Point(x, y))) continue;
            const uint16_t d = dr[x];
            if (d == 0) continue;
            const double zm = intr.compensateDepthM(d * intr.depth_scale);
            if (zm < 0.12 || zm > 2.40) continue;
            bg_pts.emplace_back((x - intr.principalX()) * zm / intr.fx,
                                (y - intr.principalY()) * zm / intr.fy,
                                zm);
        }
    }
    if (bg_pts.size() < 36) return false;

    int best_inliers = 0;
    cv::Vec4d best_plane(0, 0, 0, 0);
    const size_t n_pts = bg_pts.size();
    for (int it = 0; it < 60; ++it) {
        const auto& p0 = bg_pts[(it * 17) % n_pts];
        const auto& p1 = bg_pts[(it * 31 + 11) % n_pts];
        const auto& p2 = bg_pts[(it * 53 + 23) % n_pts];
        cv::Vec3d n = (p1 - p0).cross(p2 - p0);
        const double nl = cv::norm(n);
        if (nl < 1e-5) continue;
        n *= (1.0 / nl);
        double d_pl = -n.dot(p0);
        if (n.dot(seed_cam) + d_pl < 0.0) {
            n = -n;
            d_pl = -d_pl;
        }
        const double seed_height = n.dot(seed_cam) + d_pl;
        if (seed_height < 0.010) continue; // Object seed must rise >= 10 mm above support table

        int inl = 0;
        for (const auto& bp : bg_pts) {
            if (std::abs(n.dot(bp) + d_pl) < 0.0055) ++inl;
        }
        if (inl > best_inliers) {
            best_inliers = inl;
            best_plane = cv::Vec4d(n[0], n[1], n[2], d_pl);
        }
    }
    if (best_inliers < std::max<int>(30, static_cast<int>(0.26 * n_pts))) return false;
    out_plane = best_plane;
    return true;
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

    const bool has_box = !hint_box.empty();
    cv::Rect roi = has_box
                       ? (hint_box & cv::Rect(0, 0, W, H))
                       : cv::Rect(std::max(0, seed_uv.x - W / 3),
                                  std::max(0, seed_uv.y - H / 3),
                                  std::min(W, 2 * W / 3),
                                  std::min(H, 2 * H / 3)) & cv::Rect(0, 0, W, H);
    if (roi.width < 12 || roi.height < 12) return mask;

    cv::Point best_seed = seed_uv;
    double seed_z = 0.0;
    if (has_box) {
        // Scan inner 70% of drawn box and pick the closest depth cluster (p20) so background/table never wins!
        struct SeedCand { double z; int x; int y; };
        std::vector<SeedCand> cands;
        const int mx = std::max(2, static_cast<int>(roi.width * 0.15));
        const int my = std::max(2, static_cast<int>(roi.height * 0.15));
        const cv::Rect core = cv::Rect(roi.x + mx, roi.y + my,
                                       std::max(4, roi.width - 2 * mx),
                                       std::max(4, roi.height - 2 * my)) & roi;
        const int step = std::max(1, std::min(core.width, core.height) / 28);
        for (int pass = 0; pass < 2 && cands.empty(); ++pass) {
            for (int y = core.y; y < core.y + core.height; y += step) {
                const auto* dr = depth_z16.ptr<uint16_t>(y);
                const auto* cr = (!bgr.empty() && bgr.cols == W && bgr.rows == H) ? bgr.ptr<cv::Vec3b>(y) : nullptr;
                for (int x = core.x; x < core.x + core.width; x += step) {
                    if (dr[x] == 0) continue;
                    if (pass == 0 && cr && isHumanSkinBgr(cr[x])) continue;
                    const double zm = intr.compensateDepthM(dr[x] * intr.depth_scale);
                    if (zm >= 0.12 && zm <= 2.20) cands.push_back({zm, x, y});
                }
            }
        }
        if (!cands.empty()) {
            std::sort(cands.begin(), cands.end(), [](const SeedCand& a, const SeedCand& b) { return a.z < b.z; });
            const size_t idx_p20 = std::min(cands.size() - 1, cands.size() / 5);
            seed_z = cands[idx_p20].z;
            best_seed = cv::Point(cands[idx_p20].x, cands[idx_p20].y);
        }
    }
    if (seed_z <= 0.0) {
        for (int r = 0; r <= 8 && seed_z <= 0.0; ++r) {
            for (int dy = -r; dy <= r && seed_z <= 0.0; ++dy) {
                for (int dx = -r; dx <= r && seed_z <= 0.0; ++dx) {
                    const int ux = std::clamp(seed_uv.x + dx, roi.x, roi.x + roi.width - 1);
                    const int vy = std::clamp(seed_uv.y + dy, roi.y, roi.y + roi.height - 1);
                    const uint16_t raw = depth_z16.at<uint16_t>(vy, ux);
                    if (raw > 0) {
                        const double zm = intr.compensateDepthM(raw * intr.depth_scale);
                        if (zm >= 0.12 && zm <= 2.20) {
                            seed_z = zm;
                            best_seed = cv::Point(ux, vy);
                        }
                    }
                }
            }
        }
    }
    if (seed_z <= 0.0) return mask;

    const cv::Vec3d seed_cam((best_seed.x - intr.principalX()) * seed_z / intr.fx,
                             (best_seed.y - intr.principalY()) * seed_z / intr.fy,
                             seed_z);
    cv::Vec4d support_plane(0, 0, 0, 0);
    const cv::Rect plane_inner = has_box
                                     ? roi
                                     : (cv::Rect(best_seed.x - 55, best_seed.y - 55, 110, 110) & cv::Rect(0, 0, W, H));
    const bool has_plane = detectSupportPlane(depth_z16, intr, plane_inner, seed_cam, support_plane);
    _has_support_plane = has_plane;
    _support_plane = support_plane;

    const double est_span_m = has_box
                                  ? std::max(roi.width / intr.fx, roi.height / intr.fy) * seed_z
                                  : 0.11;
    const double max_z_dev = std::clamp(1.5 * est_span_m, 0.07, 0.14);
    const double max_rad_m = std::clamp(1.15 * est_span_m, 0.08, 0.24);
    const double max_rad_sq = max_rad_m * max_rad_m;

    // Joint Depth-Continuity + Support-Plane + Hand-Skin Guard BFS Region Growing from best_seed
    const cv::Vec3b seed_bgr = bgr.empty() ? cv::Vec3b(128, 128, 128) : bgr.at<cv::Vec3b>(best_seed.y, best_seed.x);
    const bool seed_skin = !bgr.empty() && isHumanSkinBgr(seed_bgr);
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
            if (std::abs(z_n - z_cur) > 0.010 || std::abs(z_n - seed_z) > max_z_dev) continue;

            const cv::Vec3d pn((nx - intr.principalX()) * z_n / intr.fx,
                               (ny - intr.principalY()) * z_n / intr.fy,
                               z_n);
            const cv::Vec3d diff_seed = pn - seed_cam;
            if (diff_seed.dot(diff_seed) > max_rad_sq) continue;

            if (has_plane) {
                const double dist_pl = support_plane[0] * pn[0] + support_plane[1] * pn[1] +
                                       support_plane[2] * pn[2] + support_plane[3];
                if (dist_pl < 0.007) continue;
            }

            if (!bgr.empty()) {
                const cv::Vec3b c_n = bgr.at<cv::Vec3b>(ny, nx);
                // Prevent BFS region growing from leaking onto gripping hand/fingers during In-Hand scan!
                if (!seed_skin && isHumanSkinBgr(c_n)) continue;
                const int c_step = std::abs(int(c_n[0]) - int(c_cur[0])) +
                                   std::abs(int(c_n[1]) - int(c_cur[1])) +
                                   std::abs(int(c_n[2]) - int(c_cur[2]));
                if (c_step > 135 && std::abs(z_n - z_cur) > 0.004) continue;
            }

            mask.at<uint8_t>(ny, nx) = 255;
            q.emplace(nx, ny);
        }
    }

    cv::morphologyEx(mask, mask, cv::MORPH_CLOSE,
                     cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(5, 5)));

    // Keep only the single connected component attached to best_seed
    cv::Mat labels, stats, centroids;
    const int n_comp = cv::connectedComponentsWithStats(mask, labels, stats, centroids, 8, CV_32S);
    if (n_comp > 2) {
        int keep_lbl = labels.at<int>(best_seed.y, best_seed.x);
        if (keep_lbl <= 0) {
            int best_area = 0;
            for (int c = 1; c < n_comp; ++c) {
                const int area = stats.at<int>(c, cv::CC_STAT_AREA);
                if (area > best_area) { best_area = area; keep_lbl = c; }
            }
        }
        if (keep_lbl > 0) {
            cv::Mat clean_mask = (labels == keep_lbl);
            clean_mask.convertTo(mask, CV_8UC1, 255.0);
        }
    }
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
    if (!frame.valid() || !frame.intrinsics.valid() || fg_mask_u8.empty() ||
        fg_mask_u8.type() != CV_8UC1 ||
        fg_mask_u8.cols != frame.depth_z16.cols ||
        fg_mask_u8.rows != frame.depth_z16.rows) {
        return false;
    }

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

    // Volumetric 3D center initialization: shift along camera Z into true interior of object!
    std::vector<double> xs, ys, zs;
    xs.reserve(pts_cam.size()); ys.reserve(pts_cam.size()); zs.reserve(pts_cam.size());
    for (const auto& p : pts_cam) {
        xs.push_back(p[0]); ys.push_back(p[1]); zs.push_back(p[2]);
    }
    std::sort(xs.begin(), xs.end());
    std::sort(ys.begin(), ys.end());
    std::sort(zs.begin(), zs.end());
    const size_t n_pts = pts_cam.size();
    const double x_med = xs[n_pts / 2];
    const double y_med = ys[n_pts / 2];
    const double z_front = zs[n_pts / 2];
    const double span_x = std::max(0.02, xs[(n_pts * 9) / 10] - xs[n_pts / 10]);
    const double span_y = std::max(0.02, ys[(n_pts * 9) / 10] - ys[n_pts / 10]);
    const double span_xy = std::min(span_x, span_y);
    const double depth_push = std::clamp(0.45 * span_xy, 0.015, 0.075);

    _t_co = cv::Vec3d(x_med, y_med, z_front + depth_push);
    _R_co = cv::Matx33d::eye();
    _label = label;
    _init_obj_radius_m = std::clamp(0.65 * std::max({span_x, span_y, 0.06}), 0.045, 0.22);
    _prev_fused_t = _t_co;

    // Scale Object-Centric TSDF voxel cleanly around volumetric center (volume = 2.4x object extent)
    const double init_span = std::max({0.06, span_x, span_y, 2.0 * depth_push});
    const double adaptive_voxel = std::clamp((init_span * 2.4) / _cfg.tsdf_resolution, 0.0012, 0.006);
    _tsdf.reset(_cfg.tsdf_resolution, adaptive_voxel);

    // Fuse frame 0 into TSDF and extract initial surface point cloud
    _tsdf.integrateFrame(frame.rgb, frame.depth_z16, fg_mask_u8, intr, _R_co, _t_co);
    _tsdf.extractSurfaceCloud(_model_pts, _model_normals, &_bbox_min_obj, &_bbox_max_obj, 1);
    if (_model_pts.empty()) {
        // Fallback direct point cloud if 1-frame TSDF zero-crossing needs >=2 weight
        _bbox_min_obj = cv::Vec3d(-0.5 * span_x, -0.5 * span_y, -depth_push);
        _bbox_max_obj = cv::Vec3d( 0.5 * span_x,  0.5 * span_y,  depth_push);
        const size_t step = std::max<size_t>(1, pts_cam.size() / 1500);
        for (size_t i = 0; i < pts_cam.size(); i += step) {
            const cv::Vec3d po = pts_cam[i] - _t_co;
            _model_pts.emplace_back(static_cast<float>(po[0]), static_cast<float>(po[1]), static_cast<float>(po[2]));
            _model_normals.emplace_back(0.0f, 0.0f, -1.0f);
        }
    }
    _obj_diag_m = std::clamp(cv::norm(_bbox_max_obj - _bbox_min_obj), 0.05, 2.6 * _init_obj_radius_m);

    if (!frame.rgb.empty()) {
        int skin_px = 0, fg_px = 0;
        for (int y = 0; y < fg_mask_u8.rows; y += 2) {
            const auto* mr = fg_mask_u8.ptr<uint8_t>(y);
            const auto* cr = frame.rgb.ptr<cv::Vec3b>(y);
            for (int x = 0; x < fg_mask_u8.cols; x += 2) {
                if (mr[x] > 0) {
                    ++fg_px;
                    if (isHumanSkinBgr(cr[x])) ++skin_px;
                }
            }
        }
        _object_is_skin_toned = (fg_px > 0 && skin_px * 100 >= fg_px * 45);
        _contour_opt.updateAppearanceModel(frame.rgb, fg_mask_u8);
        cv::Mat gray;
        cv::cvtColor(frame.rgb, gray, cv::COLOR_BGR2GRAY);
        _landmark_bank.harvestKeypoints(gray, frame.depth_z16, fg_mask_u8, intr, _R_co, _t_co, 0);
        seedOpticalFlowPoints(gray, frame.depth_z16, fg_mask_u8, intr, _R_co, _t_co);
        _prev_gray = gray;
    }

    _fused_view_dirs_obj.push_back(cv::Vec3d(0.0, 0.0, -1.0));
    _fused_keyframes = 1;
    _mesh_revision = 1;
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
    const double radius_m = std::clamp(std::min(0.68 * _obj_diag_m, 1.45 * _init_obj_radius_m), 0.045, 0.25);
    const double radius_sq = radius_m * radius_m;

    const cv::Vec3d c_obj = 0.5 * (_bbox_min_obj + _bbox_max_obj);
    const cv::Vec3d c_cam = R * c_obj + t;
    if (c_cam[2] <= 0.10) return mask;

    const double px_rad = std::max(28.0, radius_m * intr.fx / c_cam[2] * 1.25);
    const int u0 = std::max(0, static_cast<int>(c_cam[0] * intr.fx / c_cam[2] + intr.principalX() - px_rad));
    const int u1 = std::min(W, static_cast<int>(c_cam[0] * intr.fx / c_cam[2] + intr.principalX() + px_rad));
    const int v0 = std::max(0, static_cast<int>(c_cam[1] * intr.fy / c_cam[2] + intr.principalY() - px_rad));
    const int v1 = std::min(H, static_cast<int>(c_cam[1] * intr.fy / c_cam[2] + intr.principalY() + px_rad));

    const bool check_color = (!bgr.empty() && bgr.cols == W && bgr.rows == H);
    const cv::Matx33d R_oc = R.t();
    for (int y = v0; y < v1; ++y) {
        const auto* dr = depth_z16.ptr<uint16_t>(y);
        const auto* cr = check_color ? bgr.ptr<cv::Vec3b>(y) : nullptr;
        auto* mr = mask.ptr<uint8_t>(y);
        for (int x = u0; x < u1; ++x) {
            if (dr[x] == 0) continue;
            // Reject gripping fingers & low-posterior background contact during In-Hand 360° rotation!
            if (cr && !_object_is_skin_toned && isHumanSkinBgr(cr[x])) {
                if (!_contour_opt.hasAppearanceModel() || _contour_opt.lookupFgProb(cr[x]) < 0.58f) {
                    continue;
                }
            }
            const double zm = intr.compensateDepthM(dr[x] * intr.depth_scale);
            const cv::Vec3d pc((x - intr.principalX()) * zm / intr.fx,
                               (y - intr.principalY()) * zm / intr.fy,
                               zm);
            if (_has_support_plane) {
                const double dist_pl = _support_plane[0] * pc[0] + _support_plane[1] * pc[1] +
                                       _support_plane[2] * pc[2] + _support_plane[3];
                if (dist_pl < 0.007) continue;
            }
            const cv::Vec3d d_center = pc - c_cam;
            if (d_center.dot(d_center) > radius_sq) continue;

            const cv::Vec3d po = R_oc * (pc - t);
            const double margin = 0.015;
            if (po[0] >= _bbox_min_obj[0] - margin && po[0] <= _bbox_max_obj[0] + margin &&
                po[1] >= _bbox_min_obj[1] - margin && po[1] <= _bbox_max_obj[1] + margin &&
                po[2] >= _bbox_min_obj[2] - margin && po[2] <= _bbox_max_obj[2] + margin) {
                mr[x] = 255;
            }
        }
    }

    // Keep only the largest connected foreground component to reject stray desk/background fragments
    cv::Mat labels, stats, centroids;
    const int n_comp = cv::connectedComponentsWithStats(mask, labels, stats, centroids, 8, CV_32S);
    if (n_comp > 2) {
        int best_lbl = -1, best_area = 0;
        for (int c = 1; c < n_comp; ++c) {
            const int area = stats.at<int>(c, cv::CC_STAT_AREA);
            if (area > best_area) { best_area = area; best_lbl = c; }
        }
        if (best_lbl > 0 && best_area >= 40) {
            cv::Mat clean_mask = (labels == best_lbl);
            clean_mask.convertTo(mask, CV_8UC1, 255.0);
        }
    }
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
                                        const cv::Mat& depth_z16,
                                        const CameraIntrinsics& intr,
                                        cv::Matx33d& io_R,
                                        cv::Vec3d& io_t,
                                        int* out_inliers) {
    if (_prev_gray.empty() || gray.empty() || _flow_pts_2d.size() < 8 || !intr.valid()) return false;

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
        if (cv::norm(_flow_pts_2d[i] - back_pts[i]) > 1.2f) continue;
        if (next_pts[i].x < 2 || next_pts[i].x >= gray.cols - 2 ||
            next_pts[i].y < 2 || next_pts[i].y >= gray.rows - 2) continue;
        good_2d.push_back(next_pts[i]);
        good_3d.push_back(_flow_pts_obj[i]);
    }

    _flow_pts_2d = good_2d;
    _flow_pts_obj = good_3d;
    if (good_2d.size() < 6) return false;

    // Upgrade to 3D-3D Rigid RANSAC + Kabsch using live Depth (immune to planar PnP ambiguity!)
    if (!depth_z16.empty() && intr.valid()) {
        struct Pair3D { cv::Vec3d obj; cv::Vec3d cam; };
        std::vector<Pair3D> pairs;
        pairs.reserve(good_2d.size());
        for (size_t i = 0; i < good_2d.size(); ++i) {
            const int u = static_cast<int>(std::round(good_2d[i].x));
            const int v = static_cast<int>(std::round(good_2d[i].y));
            double zs[9];
            int z_cnt = 0;
            for (int dy = -1; dy <= 1; ++dy) {
                const int yy = std::clamp(v + dy, 0, depth_z16.rows - 1);
                const auto* dr = depth_z16.ptr<uint16_t>(yy);
                for (int dx = -1; dx <= 1; ++dx) {
                    const int xx = std::clamp(u + dx, 0, depth_z16.cols - 1);
                    if (dr[xx] > 0) {
                        const double zm = intr.compensateDepthM(dr[xx] * intr.depth_scale);
                        if (zm >= 0.12 && zm <= 2.40) zs[z_cnt++] = zm;
                    }
                }
            }
            if (z_cnt == 0) continue;
            std::sort(zs, zs + z_cnt);
            const double zm = zs[z_cnt / 2];
            const cv::Vec3d p_cam((good_2d[i].x - intr.principalX()) * zm / intr.fx,
                                  (good_2d[i].y - intr.principalY()) * zm / intr.fy,
                                  zm);
            if (_has_support_plane) {
                const double dist_pl = _support_plane[0] * p_cam[0] + _support_plane[1] * p_cam[1] +
                                       _support_plane[2] * p_cam[2] + _support_plane[3];
                if (dist_pl < 0.005) continue;
            }
            pairs.push_back({cv::Vec3d(good_3d[i].x, good_3d[i].y, good_3d[i].z), p_cam});
        }

        if (pairs.size() >= 6) {
            auto solveKabsch = [&](const std::vector<int>& idxs, cv::Matx33d& R_out, cv::Vec3d& t_out) -> bool {
                const size_t k = idxs.size();
                if (k < 3) return false;
                cv::Vec3d mu_o(0, 0, 0), mu_c(0, 0, 0);
                for (int idx : idxs) {
                    mu_o += pairs[idx].obj;
                    mu_c += pairs[idx].cam;
                }
                mu_o *= (1.0 / static_cast<double>(k));
                mu_c *= (1.0 / static_cast<double>(k));

                cv::Matx33d H_cov = cv::Matx33d::zeros();
                for (int idx : idxs) {
                    const cv::Vec3d ao = pairs[idx].obj - mu_o;
                    const cv::Vec3d bc = pairs[idx].cam - mu_c;
                    H_cov += cv::Matx33d(
                        ao[0] * bc[0], ao[0] * bc[1], ao[0] * bc[2],
                        ao[1] * bc[0], ao[1] * bc[1], ao[1] * bc[2],
                        ao[2] * bc[0], ao[2] * bc[1], ao[2] * bc[2]);
                }
                cv::Mat U, S, Vt;
                cv::SVDecomp(cv::Mat(H_cov), S, U, Vt);
                cv::Mat Rm = Vt.t() * U.t();
                if (cv::determinant(Rm) < 0.0) {
                    cv::Mat V = Vt.t();
                    V.col(2) *= -1.0;
                    Rm = V * U.t();
                }
                R_out = cv::Matx33d(reinterpret_cast<const double*>(Rm.ptr<double>(0)));
                t_out = mu_c - R_out * mu_o;
                return std::isfinite(t_out[0]) && std::isfinite(t_out[1]) && std::isfinite(t_out[2]);
            };

            const int M = static_cast<int>(pairs.size());
            std::vector<int> best_inliers;
            double best_err_sum = 1e9;
            cv::Matx33d best_R = io_R;
            cv::Vec3d best_t = io_t;

            for (int it = 0; it < 120; ++it) {
                const int i0 = (it * 7) % M;
                const int i1 = (it * 13 + 3) % M;
                const int i2 = (it * 29 + 5) % M;
                if (i0 == i1 || i1 == i2 || i0 == i2) continue;

                const double d01_o = cv::norm(pairs[i0].obj - pairs[i1].obj);
                const double d12_o = cv::norm(pairs[i1].obj - pairs[i2].obj);
                const double d20_o = cv::norm(pairs[i2].obj - pairs[i0].obj);
                if (d01_o < 0.008 || d12_o < 0.008 || d20_o < 0.008) continue;

                const double d01_c = cv::norm(pairs[i0].cam - pairs[i1].cam);
                const double d12_c = cv::norm(pairs[i1].cam - pairs[i2].cam);
                const double d20_c = cv::norm(pairs[i2].cam - pairs[i0].cam);
                if (std::abs(d01_o - d01_c) > 0.006 ||
                    std::abs(d12_o - d12_c) > 0.006 ||
                    std::abs(d20_o - d20_c) > 0.006) {
                    continue;
                }

                cv::Matx33d Rc;
                cv::Vec3d tc;
                if (!solveKabsch({i0, i1, i2}, Rc, tc)) continue;

                std::vector<int> inl;
                double err_sum = 0.0;
                for (int j = 0; j < M; ++j) {
                    const double e = cv::norm(Rc * pairs[j].obj + tc - pairs[j].cam);
                    if (e < 0.006) {
                        inl.push_back(j);
                        err_sum += e;
                    }
                }
                if (inl.size() > best_inliers.size() ||
                    (inl.size() == best_inliers.size() && err_sum < best_err_sum)) {
                    best_inliers = std::move(inl);
                    best_err_sum = err_sum;
                    best_R = Rc;
                    best_t = tc;
                }
            }

            if (best_inliers.size() >= 5 && solveKabsch(best_inliers, best_R, best_t)) {
                orthonormalizeRotation(best_R);
                if (cv::norm(best_t - io_t) < 0.16) {
                    io_R = best_R;
                    io_t = best_t;
                    if (out_inliers) *out_inliers = static_cast<int>(best_inliers.size());
                    return true;
                }
            }
        }
    }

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
    if (_model_pts.empty() || depth_z16.empty() || depth_z16.type() != CV_16UC1 || !intr.valid()) return false;
    if (!fg_mask_u8.empty() &&
        (fg_mask_u8.type() != CV_8UC1 || fg_mask_u8.size() != depth_z16.size())) {
        return false;
    }

    const int W = depth_z16.cols;
    const int H = depth_z16.rows;
    const double fx = intr.fx;
    const double fy = intr.fy;
    const double cx = intr.principalX();
    const double cy = intr.principalY();

    const cv::Matx33d R_prior = io_R;
    const cv::Vec3d t_prior = io_t;
    const cv::Vec3d c_obj = 0.5 * (_bbox_min_obj + _bbox_max_obj);

    cv::Matx33d R = io_R;
    cv::Vec3d t = io_t;
    double rmse = 0.0;
    int inliers = 0;

    for (int iter = 0; iter < 5; ++iter) {
        const double tukey_c = std::max(0.008, 0.030 - iter * 0.005);
        cv::Matx<double, 6, 6> H_icp = cv::Matx<double, 6, 6>::zeros();
        cv::Vec<double, 6> b_icp = cv::Vec<double, 6>::all(0.0);

        const cv::Vec3d pivot_cam = R * c_obj + t;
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
        const double w_m3t = (depth_cov < 0.50) ? 0.35 : 0.10;

        cv::Matx<double, 6, 6> H_joint = H_icp + w_m3t * sys_m3t.H;
        cv::Vec<double, 6> b_joint = b_icp + w_m3t * sys_m3t.b;

        // Soft MAP prior pulling unobservable / flat-face degenerate Schur axes toward PyrLK Kabsch prior!
        const cv::Vec3d dw_pr = so3Log(R_prior * R.t());
        const cv::Vec3d dt_pr = (t_prior - t) + (R_prior * c_obj - R * c_obj);
        for (int a = 0; a < 3; ++a) {
            if (out_obs.rot_obs[a] < 0.18) {
                const double lam = 1.2 * (0.20 - out_obs.rot_obs[a]) / 0.20 + 0.15;
                const cv::Vec3d& ax = out_obs.rot_axes[a];
                const double proj = ax.dot(dw_pr);
                for (int ri = 0; ri < 3; ++ri) {
                    b_joint[ri] += lam * ax[ri] * proj;
                    for (int ci = 0; ci < 3; ++ci) H_joint(ri, ci) += lam * ax[ri] * ax[ci];
                }
            }
            if (out_obs.trans_obs[a] < 0.18) {
                const double lam = 250.0 * (0.20 - out_obs.trans_obs[a]) / 0.20 + 40.0;
                const cv::Vec3d& ax = out_obs.trans_axes[a];
                const double proj = ax.dot(dt_pr);
                for (int ri = 0; ri < 3; ++ri) {
                    b_joint[3 + ri] += lam * ax[ri] * proj;
                    for (int ci = 0; ci < 3; ++ci) H_joint(3 + ri, 3 + ci) += lam * ax[ri] * ax[ci];
                }
            }
        }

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

        const cv::Matx33d dR = so3Exp(dw);
        R = dR * R;
        t = pivot_cam + dR * (t - pivot_cam) + dt;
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
    const bool ok_flow = trackPyrLKAndPnP(gray, frame.depth_z16, intr, R_pred, t_pred, &flow_inliers);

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
            if (!ok_flow || (f2m_inl >= 12 && cv::norm(t_f2m - t_pred) < 0.04)) {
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
            ObjectPose hold_p = buildOutputPose(true, _R_co, _t_co, 0.0, 0, 0.0f, "P2P_HOLD", intr);
            hold_p.is_hold = true;
            hold_p.hold_age_frames = _lost_streak;
            return hold_p;
        }
        // Enter OCCLUDED_MEMORY (freeze map, wait for instant f2m recovery when hand/occluder clears)
        _state = ModelFreeState::OCCLUDED_MEMORY;
        _vel_t = cv::Vec3d(0, 0, 0);
        _vel_w = cv::Vec3d(0, 0, 0);
        _last_latency_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t0).count();
        return ObjectPose{};
    }

    // Observability-gated SE(3) velocity update (damped + deadband at rest to eliminate drift!)
    cv::Vec3d raw_vt = t_pred - _t_co;
    cv::Vec3d raw_vw = so3Log(R_pred * _R_co.t());
    if (obs.has_weak_rot_axis) {
        raw_vw -= raw_vw.dot(obs.weak_axis_cam) * obs.weak_axis_cam;
    }
    if (cv::norm(raw_vt) < 0.002 && cv::norm(raw_vw) < 0.0175) {
        _vel_t *= 0.2;
        _vel_w *= 0.2;
    } else {
        _vel_t = 0.25 * _vel_t + 0.25 * raw_vt;
        _vel_w = 0.20 * _vel_w + 0.20 * raw_vw;
    }

    _R_co = R_pred;
    _t_co = t_pred;
    _lost_streak = 0;
    _state = ModelFreeState::TRACKING;
    _last_obs = obs;
    _last_fg_mask = fg_mask;

    // ── Strict Schur Map-Growth Gate & Live Object-Centric TSDF Update ───────
    if (_cfg.enable_live_tsdf && rmse_m <= 0.0055 && icp_inliers >= 40 &&
        jump_t < 0.025 && jump_r_deg < 10.0) {
        cv::Vec3d view_dir_obj = -(_R_co.t() * _t_co);
        const double vl = cv::norm(view_dir_obj);
        if (vl > 1e-6) view_dir_obj *= (1.0 / vl);

        double min_angle_deg = 180.0;
        for (const auto& vd : _fused_view_dirs_obj) {
            const double c = std::clamp(view_dir_obj.dot(vd), -1.0, 1.0);
            min_angle_deg = std::min(min_angle_deg, std::acos(c) * (180.0 / 3.14159265358979323846));
        }
        const double trans_parallax = cv::norm(_t_co - _prev_fused_t);

        if (min_angle_deg >= _cfg.map_growth_angle_deg || trans_parallax >= 0.035 || _fused_keyframes < 3) {
            _tsdf.integrateFrame(frame.rgb, frame.depth_z16, fg_mask, intr, _R_co, _t_co);
            if (_cfg.enable_visual_hull) {
                _tsdf.carveVisualHull(fg_mask, intr, _R_co, _t_co, 4, 2);
            }
            _tsdf.extractSurfaceCloud(_model_pts, _model_normals, &_bbox_min_obj, &_bbox_max_obj, 2);
            _obj_diag_m = std::clamp(cv::norm(_bbox_max_obj - _bbox_min_obj), 0.05, 2.6 * _init_obj_radius_m);

            if (!gray.empty()) {
                _landmark_bank.harvestKeypoints(gray, frame.depth_z16, fg_mask, intr, _R_co, _t_co, _frame_counter);
                _contour_opt.updateAppearanceModel(frame.rgb, fg_mask);
            }
            _fused_view_dirs_obj.push_back(view_dir_obj);
            _prev_fused_t = _t_co;
            ++_fused_keyframes;
            ++_mesh_revision;
        }
    }

    if (_flow_pts_2d.size() < 36 && !gray.empty()) {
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
