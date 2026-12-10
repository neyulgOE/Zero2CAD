#include "z2c/engine/SceneGraphManager.h"
#include <opencv2/calib3d.hpp>
#include <algorithm>
#include <cmath>

namespace z2c {

namespace {
constexpr double kPi = 3.14159265358979323846;

void applyDeadbandAndEma(const ObjectPose& prev, ObjectPose& cur) {
    if (cur.method == "warm_start_icp") return; // Already smoothed inside TemporalPoseTracker
    const double disp_m = cv::norm(cur.t - prev.t);
    const cv::Matx33d R_rel = prev.R.t() * cur.R;
    cv::Vec3d rvec(0.0, 0.0, 0.0);
    cv::Rodrigues(cv::Mat(R_rel), rvec);
    const double ang_rad = cv::norm(rvec);
    const double ang_deg = ang_rad * 180.0 / kPi;

    if (disp_m < 0.0025 && ang_deg < 1.5) {
        // Stationary deadband: eliminate pixel-level jitter completely
        cur.t = prev.t;
        cur.t_glass = prev.t_glass;
        cur.R = prev.R;
        cur.roll_deg = prev.roll_deg;
        cur.pitch_deg = prev.pitch_deg;
        cur.yaw_deg = prev.yaw_deg;
        cur.bbox_2d = prev.bbox_2d;
        cur.corners_2d = prev.corners_2d;
    } else if (ang_deg < 60.0 && disp_m < 0.25) {
        const double mw = std::clamp((disp_m - 0.0025) / 0.015, 0.0, 1.0);
        const double rw = std::clamp((ang_deg - 1.5) / 10.0, 0.0, 1.0);
        const double at = 0.25 + 0.65 * mw;
        const double ar = 0.22 + 0.68 * std::max(mw, rw);
        cur.t = (1.0 - at) * prev.t + at * cur.t;
        cur.t_glass = cur.t;
        if (ang_rad > 1e-6) {
            cv::Mat R_step_m;
            cv::Rodrigues(rvec * ar, R_step_m);
            cv::Matx33d R_step;
            R_step_m.copyTo(R_step);
            cur.R = prev.R * R_step;
        }
    }
}
} // namespace

bool SceneGraphManager::hasCadModel() const {
    std::lock_guard<std::mutex> lk(_mtx);
    return _cad_estimator.isInitialized();
}

std::string SceneGraphManager::cadModelName() const {
    std::lock_guard<std::mutex> lk(_mtx);
    return _cad_estimator.isInitialized() ? _cad_estimator.modelName() : std::string();
}

bool SceneGraphManager::loadCadModelOnnx(const std::string& onnx_path,
                                         bool enable_multi_instance,
                                         bool enable_temporal) {
    std::lock_guard<std::mutex> lk(_mtx);
    if (!_cad_estimator.loadModelOnnx(onnx_path)) return false;
    _multi_mode = enable_multi_instance;
    _temporal_enabled = enable_temporal;
    _cad_estimator.setMultiInstanceMode(enable_multi_instance, 4);
    _cad_estimator.setTemporalTrackingEnabled(enable_temporal);
    _has_last_accepted = false;
    _miss_streak = 0;
    _multi_slots.clear();
    _next_multi_id = 1;
    return true;
}

void SceneGraphManager::setMultiInstanceEnabled(bool en) {
    std::lock_guard<std::mutex> lk(_mtx);
    if (_multi_mode == en) return;
    _multi_mode = en;
    _cad_estimator.setMultiInstanceMode(en, 4);
    _multi_slots.clear();
    _next_multi_id = 1;
    _has_last_accepted = false;
}

void SceneGraphManager::setTemporalTrackingEnabled(bool en) {
    std::lock_guard<std::mutex> lk(_mtx);
    _temporal_enabled = en;
    _cad_estimator.setTemporalTrackingEnabled(en);
    if (!en) {
        _has_last_accepted = false;
        _miss_streak = 0;
        _multi_slots.clear();
    }
}

void SceneGraphManager::resetTrackingState() {
    std::lock_guard<std::mutex> lk(_mtx);
    _cad_estimator.resetTemporalTrack();
    _has_last_accepted = false;
    _miss_streak = 0;
    _multi_slots.clear();
    _next_multi_id = 1;
}

int SceneGraphManager::spawnModelFreeFromClick(const RgbdFrame& frame,
                                               const cv::Point& click_uv,
                                               const std::string& label) {
    std::lock_guard<std::mutex> lk(_mtx);
    auto tracker = std::make_unique<ModelFreeTracker>(_next_free_id++);
    if (!tracker->initFromClick(frame, click_uv, label)) return -1;
    const int id = tracker->instanceId();
    _free_trackers.push_back(std::move(tracker));
    return id;
}

int SceneGraphManager::spawnModelFreeFromBox(const RgbdFrame& frame,
                                             const cv::Rect& box,
                                             const std::string& label) {
    std::lock_guard<std::mutex> lk(_mtx);
    auto tracker = std::make_unique<ModelFreeTracker>(_next_free_id++);
    if (!tracker->initFromBox(frame, box, label)) return -1;
    const int id = tracker->instanceId();
    _free_trackers.push_back(std::move(tracker));
    return id;
}

void SceneGraphManager::removeModelFreeObject(int instance_id) {
    std::lock_guard<std::mutex> lk(_mtx);
    _free_trackers.erase(
        std::remove_if(_free_trackers.begin(), _free_trackers.end(),
                       [instance_id](const std::unique_ptr<ModelFreeTracker>& t) {
                           return t->instanceId() == instance_id;
                       }),
        _free_trackers.end());
}

void SceneGraphManager::clearModelFreeObjects() {
    std::lock_guard<std::mutex> lk(_mtx);
    _free_trackers.clear();
}

bool SceneGraphManager::hasActiveModelFreeObject() const {
    std::lock_guard<std::mutex> lk(_mtx);
    return !_free_trackers.empty();
}

CanonicalMesh SceneGraphManager::extractActiveModelFreeLiveMesh(bool color_by_coverage) const {
    std::lock_guard<std::mutex> lk(_mtx);
    if (_free_trackers.empty()) return CanonicalMesh{};
    return _free_trackers.back()->extractLiveMesh(color_by_coverage);
}

CanonicalMesh SceneGraphManager::crystallizeActiveModelFreeMesh() const {
    std::lock_guard<std::mutex> lk(_mtx);
    if (_free_trackers.empty()) return CanonicalMesh{};
    return _free_trackers.back()->crystallizeToCanonicalMesh();
}

SceneRenderSnapshot SceneGraphManager::captureRenderSnapshot(bool include_fg_mask,
                                                             bool include_live_mesh,
                                                             bool color_by_coverage,
                                                             uint64_t& io_last_mesh_rev,
                                                             bool& io_last_cov_mode) const {
    std::lock_guard<std::mutex> lk(_mtx);
    SceneRenderSnapshot snap;
    snap.cad_initialized = _cad_estimator.isInitialized();
    if (snap.cad_initialized) {
        snap.cad_model_name = _cad_estimator.modelName();
        snap.cad_is_floor_standing = _cad_estimator.isFloorStanding();
        snap.cad_bounding_diag_m = _cad_estimator.realBoundingDiagM();
        snap.cad_min = _cad_estimator.cadMin();
        snap.cad_max = _cad_estimator.cadMax();
        snap.cad_edges = _cad_estimator.cadFeatureEdges();
        snap.cad_surface_pts = _cad_estimator.cadSurfacePts();
        snap.last_valid_depth_pts = _cad_estimator.lastValidDepthPts();
    }

    snap.free_entities.reserve(_free_trackers.size());
    for (const auto& ft : _free_trackers) {
        FreeEntitySnapshot fe;
        fe.instance_id = ft->instanceId();
        fe.bbox_min = ft->bboxMinObj();
        fe.bbox_max = ft->bboxMaxObj();
        fe.state = ft->state();
        fe.fused_keyframes = ft->fusedKeyframesCount();
        fe.coverage_ratio = ft->surfaceCoverageRatio();
        fe.mesh_revision = ft->meshRevision();
        snap.free_entities.push_back(fe);

        if (include_fg_mask) {
            const cv::Mat& fg = ft->lastForegroundMask();
            if (!fg.empty()) {
                if (snap.combined_fg_mask.empty()) {
                    snap.combined_fg_mask = fg.clone();
                } else if (snap.combined_fg_mask.size() == fg.size()) {
                    cv::bitwise_or(snap.combined_fg_mask, fg, snap.combined_fg_mask);
                }
            }
        }
    }

    if (!_free_trackers.empty()) {
        snap.has_active_free = true;
        snap.active_free = snap.free_entities.back();
        const auto& aft = _free_trackers.back();
        if (include_live_mesh &&
            (aft->meshRevision() != io_last_mesh_rev || color_by_coverage != io_last_cov_mode)) {
            snap.live_mesh = aft->extractLiveMesh(color_by_coverage);
            snap.has_new_live_mesh = !snap.live_mesh.empty();
            io_last_mesh_rev = aft->meshRevision();
            io_last_cov_mode = color_by_coverage;
        }
    } else {
        io_last_mesh_rev = 0;
    }
    return snap;
}

std::vector<ObjectPose> SceneGraphManager::processFrame(const RgbdFrame& frame,
                                                        bool run_cad_branch,
                                                        const cv::Rect& roi_hint,
                                                        bool single_shot_mode,
                                                        bool include_hold_poses) {
    std::lock_guard<std::mutex> lk(_mtx);
    std::vector<ObjectPose> all_poses;
    if (!frame.valid()) return all_poses;

    if (run_cad_branch && _cad_estimator.isInitialized()) {
        const bool use_temporal = _temporal_enabled && !single_shot_mode;
        _cad_estimator.setTemporalTrackingEnabled(use_temporal && !_multi_mode);
        if (single_shot_mode) {
            _cad_estimator.resetTemporalTrack();
        }

        auto cad_poses = _cad_estimator.estimateMultiObjects(frame.rgb, frame.depth_z16, frame.intrinsics, roi_hint);

        const double cad_diag = _cad_estimator.realBoundingDiagM();
        const bool is_floor = _cad_estimator.isFloorStanding();
        const std::string model_name = _cad_estimator.modelName();
        const bool base_hold = (use_temporal && !_multi_mode && _has_last_accepted && _miss_streak < 2);

        // 1. Strict DetectionAcceptancePolicy gate (identical to TMCAD MainWindow)
        cad_poses.erase(
            std::remove_if(cad_poses.begin(), cad_poses.end(), [&](const ObjectPose& p) {
                const bool hold = (p.is_hold || p.method == "TRACKED/HOLD" || p.method == "warm_start_icp" || base_hold);
                return !DetectionAcceptancePolicy::isAccepted(p, cad_diag, is_floor, hold);
            }),
            cad_poses.end());

        // Strip inner-tracker coasted HOLD poses before state update so they never reset _miss_streak
        // or overwrite _last_accepted with zeroed fit telemetry.
        cad_poses.erase(
            std::remove_if(cad_poses.begin(), cad_poses.end(), [](const ObjectPose& p) {
                return p.is_hold || p.method == "TRACKED/HOLD";
            }),
            cad_poses.end());

        // 2. Temporal Jump/Tilt Guard & Deadband/EMA Stabilizer
        if (use_temporal && !_multi_mode) {
            if (!cad_poses.empty() && _has_last_accepted && _miss_streak < 2 &&
                cad_poses.front().confidence < 0.74f) {
                const double jump_m = cv::norm(cad_poses.front().t - _last_accepted.t);
                const double max_jump_m = std::max(0.38, 2.6 * cad_diag);
                const cv::Vec3d z_cur(cad_poses.front().R(0, 2), cad_poses.front().R(1, 2), cad_poses.front().R(2, 2));
                const cv::Vec3d z_prv(_last_accepted.R(0, 2), _last_accepted.R(1, 2), _last_accepted.R(2, 2));
                const double tilt_deg = std::acos(std::clamp(std::abs(z_cur.dot(z_prv)), 0.0, 1.0)) * 180.0 / kPi;
                if (jump_m > max_jump_m || tilt_deg > 72.0) {
                    cad_poses.clear();
                }
            }

            if (!cad_poses.empty()) {
                if (_has_last_accepted) {
                    applyDeadbandAndEma(_last_accepted, cad_poses.front());
                }
                _miss_streak = 0;
                _last_accepted = cad_poses.front();
                _last_accepted.instance_id = 1;
                _last_accepted.model_name = model_name;
                _has_last_accepted = true;
                cad_poses.resize(1);
                cad_poses[0] = _last_accepted;
            } else {
                ++_miss_streak;
                if (_has_last_accepted && _miss_streak <= 2) {
                    if (include_hold_poses) {
                        ObjectPose held = _last_accepted;
                        held.method = "TRACKED/HOLD";
                        held.is_hold = true;
                        held.hold_age_frames = _miss_streak;
                        held.rmse_m = 0.0;
                        held.inliers_count = 0;
                        held.inlier_ratio = 0.0;
                        held.confidence = 0.0f;
                        cad_poses.push_back(std::move(held));
                    }
                } else {
                    _has_last_accepted = false;
                }
            }
        } else if (use_temporal && _multi_mode) {
            const double assoc_dist = std::max(0.08, 0.65 * cad_diag);
            std::vector<bool> slot_matched(_multi_slots.size(), false);
            std::vector<bool> pose_matched(cad_poses.size(), false);

            for (size_t pi = 0; pi < cad_poses.size(); ++pi) {
                int best_si = -1;
                double best_d = assoc_dist;
                for (size_t si = 0; si < _multi_slots.size(); ++si) {
                    if (slot_matched[si]) continue;
                    const double d = cv::norm(cad_poses[pi].t - _multi_slots[si].pose.t);
                    if (d < best_d) {
                        best_d = d;
                        best_si = static_cast<int>(si);
                    }
                }
                if (best_si >= 0) {
                    slot_matched[best_si] = true;
                    pose_matched[pi] = true;
                    applyDeadbandAndEma(_multi_slots[best_si].pose, cad_poses[pi]);
                    _multi_slots[best_si].pose = cad_poses[pi];
                    _multi_slots[best_si].miss_streak = 0;
                }
            }
            for (size_t pi = 0; pi < cad_poses.size(); ++pi) {
                if (pose_matched[pi]) continue;
                StabilizedSlot ns;
                ns.id = _next_multi_id++;
                ns.pose = cad_poses[pi];
                ns.miss_streak = 0;
                _multi_slots.push_back(std::move(ns));
            }
            for (size_t si = 0; si < slot_matched.size(); ++si) {
                if (!slot_matched[si]) _multi_slots[si].miss_streak++;
            }
            _multi_slots.erase(
                std::remove_if(_multi_slots.begin(), _multi_slots.end(),
                               [](const StabilizedSlot& s) { return s.miss_streak > 2; }),
                _multi_slots.end());
            if (_multi_slots.empty()) _next_multi_id = 1;
            std::sort(_multi_slots.begin(), _multi_slots.end(),
                      [](const StabilizedSlot& a, const StabilizedSlot& b) { return a.id < b.id; });

            cad_poses.clear();
            for (const auto& s : _multi_slots) {
                if (s.miss_streak > 0 && !include_hold_poses) continue;
                ObjectPose out_p = s.pose;
                out_p.instance_id = s.id;
                out_p.model_name = model_name + " #" + std::to_string(s.id);
                if (s.miss_streak > 0) {
                    out_p.method = "TRACKED/HOLD";
                    out_p.is_hold = true;
                    out_p.hold_age_frames = s.miss_streak;
                    out_p.rmse_m = 0.0;
                    out_p.inliers_count = 0;
                    out_p.inlier_ratio = 0.0;
                    out_p.confidence = 0.0f;
                }
                cad_poses.push_back(std::move(out_p));
            }
        } else {
            for (size_t i = 0; i < cad_poses.size(); ++i) {
                cad_poses[i].instance_id = static_cast<int>(i + 1);
                if (cad_poses.size() == 1) cad_poses[i].model_name = model_name;
            }
        }

        for (auto& cp : cad_poses) {
            cp.is_model_free = false;
            cp.surface_coverage_ratio = 1.0f;
            all_poses.push_back(std::move(cp));
        }
    }

    for (auto& ft : _free_trackers) {
        ObjectPose fp = ft->processFrame(frame);
        if (fp.valid && (include_hold_poses || !fp.is_hold)) {
            all_poses.push_back(std::move(fp));
        }
    }
    return all_poses;
}

void SceneGraphManager::drawSceneOverlay(cv::Mat& vis_bgr,
                                         const std::vector<ObjectPose>& poses,
                                         const CameraIntrinsics& intr) const {
    if (vis_bgr.empty()) return;
    std::lock_guard<std::mutex> lk(_mtx);

    std::vector<ObjectPose> cad_poses;
    for (const auto& p : poses) {
        if (!p.is_model_free) cad_poses.push_back(p);
    }
    if (!cad_poses.empty() && _cad_estimator.isInitialized()) {
        _cad_estimator.drawMultiOverlay(vis_bgr, cad_poses, intr);
    }

    for (const auto& p : poses) {
        if (p.is_model_free) {
            for (const auto& ft : _free_trackers) {
                if (ft->instanceId() == p.instance_id) {
                    ft->drawOverlay(vis_bgr, p, intr);
                    break;
                }
            }
        }
    }
}

} // namespace z2c
