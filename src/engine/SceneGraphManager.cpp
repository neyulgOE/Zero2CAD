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
    _hit_streak = 0;
    _miss_streak = 0;
    _auto_roi = cv::Rect();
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
        _hit_streak = 0;
        _miss_streak = 0;
        _multi_slots.clear();
    }
}

void SceneGraphManager::resetTrackingState() {
    std::lock_guard<std::mutex> lk(_mtx);
    _cad_estimator.resetTemporalTrack();
    _has_last_accepted = false;
    _hit_streak = 0;
    _miss_streak = 0;
    _auto_roi = cv::Rect();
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

std::vector<ObjectPose> SceneGraphManager::processFrame(const RgbdFrame& frame,
                                                        bool run_cad_branch,
                                                        const cv::Rect& roi_hint,
                                                        bool single_shot_mode) {
    std::lock_guard<std::mutex> lk(_mtx);
    std::vector<ObjectPose> all_poses;
    if (!frame.valid()) return all_poses;

    if (run_cad_branch && _cad_estimator.isInitialized()) {
        const bool use_temporal = _temporal_enabled && !single_shot_mode;
        _cad_estimator.setTemporalTrackingEnabled(use_temporal && !_multi_mode);
        if (single_shot_mode) {
            _cad_estimator.resetTemporalTrack();
        }

        const bool use_auto_roi = (!use_temporal && roi_hint.empty() && !_multi_mode &&
                                   _has_last_accepted && !_auto_roi.empty());
        const cv::Rect eff_roi = use_auto_roi ? _auto_roi : roi_hint;

        auto cad_poses = _cad_estimator.estimateMultiObjects(frame.rgb, frame.depth_z16, frame.intrinsics, eff_roi);
        if (use_auto_roi && cad_poses.empty()) {
            cad_poses = _cad_estimator.estimateMultiObjects(frame.rgb, frame.depth_z16, frame.intrinsics, cv::Rect());
        }

        const double cad_diag = _cad_estimator.realBoundingDiagM();
        const bool is_floor = _cad_estimator.isFloorStanding();
        const std::string model_name = _cad_estimator.modelName();
        const bool base_hold = (use_temporal && !_multi_mode && _has_last_accepted && _miss_streak < 2);

        // 1. Strict DetectionAcceptancePolicy gate (identical to TMCAD MainWindow)
        cad_poses.erase(
            std::remove_if(cad_poses.begin(), cad_poses.end(), [&](const ObjectPose& p) {
                const bool hold = (p.method == "TRACKED/HOLD" || p.method == "warm_start_icp" || base_hold);
                return !DetectionAcceptancePolicy::isAccepted(p, cad_diag, is_floor, hold);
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
                _hit_streak = std::min(3, _hit_streak + 1);
                _miss_streak = 0;
                _last_accepted = cad_poses.front();
                _last_accepted.instance_id = 1;
                _last_accepted.model_name = model_name;
                _has_last_accepted = true;
                cad_poses.resize(1);
                cad_poses[0] = _last_accepted;
            } else {
                ++_miss_streak;
                if (_has_last_accepted && _miss_streak <= 1) {
                    ObjectPose held = _last_accepted;
                    held.method = "TRACKED/HOLD";
                    cad_poses.push_back(std::move(held));
                } else {
                    _has_last_accepted = false;
                    _hit_streak = 0;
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
                ObjectPose out_p = s.pose;
                out_p.instance_id = s.id;
                out_p.model_name = model_name + " #" + std::to_string(s.id);
                if (s.miss_streak > 0) out_p.method = "TRACKED/HOLD";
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
        if (fp.valid) {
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
