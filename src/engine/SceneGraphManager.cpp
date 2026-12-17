#include "z2c/engine/SceneGraphManager.h"
#include <opencv2/calib3d.hpp>
#include <algorithm>
#include <cmath>

namespace z2c {

namespace {
constexpr double kPi = 3.14159265358979323846;

uint64_t packTrackerMeshToken(int instance_id, uint64_t mesh_rev) noexcept {
    if (instance_id <= 0 || mesh_rev == 0) return 0;
    return (static_cast<uint64_t>(static_cast<uint32_t>(instance_id)) << 32) |
           (mesh_rev & 0xFFFFFFFFULL);
}

void applyDeadbandAndEma(const ObjectPose& prev, ObjectPose& cur) {
    if (cur.method == "warm_start_icp") return; // Already smoothed inside TemporalPoseTracker
    const double disp_m = cv::norm(cur.t - prev.t);
    const cv::Matx33d R_rel = prev.R.t() * cur.R;
    cv::Vec3d rvec(0.0, 0.0, 0.0);
    cv::Rodrigues(cv::Mat(R_rel), rvec);
    const double ang_rad = cv::norm(rvec);
    const double ang_deg = ang_rad * 180.0 / kPi;

    if (disp_m < 0.0025 && ang_deg < 1.5) {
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

void SceneGraphManager::drainPendingLocked() const {
    bool do_cad_reset = false;
    bool do_multi_sync = false;
    bool multi_val = false;
    bool do_temp_sync = false;
    bool temp_val = true;
    bool do_clear_free = false;
    std::vector<int> rm_ids;
    {
        std::lock_guard<std::mutex> slk(_state_mtx);
        do_cad_reset = _pending_cad_reset;
        _pending_cad_reset = false;
        do_multi_sync = _pending_multi_sync;
        multi_val = _multi_mode;
        _pending_multi_sync = false;
        do_temp_sync = _pending_temporal_sync;
        temp_val = _temporal_enabled;
        _pending_temporal_sync = false;
        do_clear_free = _pending_clear_free;
        _pending_clear_free = false;
        rm_ids.swap(_pending_remove_free_ids);
    }

    if (do_cad_reset) _cad_estimator.resetTemporalTrack();
    if (do_multi_sync) _cad_estimator.setMultiInstanceMode(multi_val, 4);
    if (do_temp_sync) _cad_estimator.setTemporalTrackingEnabled(temp_val);
    if (do_clear_free) {
        _free_trackers.clear();
    } else if (!rm_ids.empty()) {
        _free_trackers.erase(
            std::remove_if(_free_trackers.begin(), _free_trackers.end(),
                           [&rm_ids](const std::unique_ptr<ModelFreeTracker>& t) {
                               return std::find(rm_ids.begin(), rm_ids.end(), t->instanceId()) != rm_ids.end();
                           }),
            _free_trackers.end());
    }
}

void SceneGraphManager::refreshCachedSnapshotLocked(bool extract_live_mesh, bool color_by_coverage) const {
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

        const cv::Mat& fg = ft->lastForegroundMask();
        if (!fg.empty()) {
            if (snap.combined_fg_mask.empty()) {
                snap.combined_fg_mask = fg.clone();
            } else if (snap.combined_fg_mask.size() == fg.size()) {
                cv::bitwise_or(snap.combined_fg_mask, fg, snap.combined_fg_mask);
            }
        }
    }

    CanonicalMesh extracted_mesh;
    bool did_extract = false;
    int extracted_id = 0;
    uint64_t active_token = 0;
    if (!_free_trackers.empty()) {
        snap.has_active_free = true;
        snap.active_free = snap.free_entities.back();
        extracted_id = snap.active_free.instance_id;
        active_token = packTrackerMeshToken(extracted_id, snap.active_free.mesh_revision);
        if (extract_live_mesh) {
            uint64_t cached_token = 0;
            int cached_id = 0;
            {
                std::lock_guard<std::mutex> slk(_state_mtx);
                cached_token = color_by_coverage ? _cached_mesh_rev_cov : _cached_mesh_rev_plain;
                cached_id = color_by_coverage ? _cached_mesh_id_cov : _cached_mesh_id_plain;
            }
            if (active_token != cached_token || extracted_id != cached_id) {
                extracted_mesh = _free_trackers.back()->extractLiveMesh(color_by_coverage);
                did_extract = true;
            }
        }
    }

    std::lock_guard<std::mutex> slk(_state_mtx);
    if (_pending_clear_free) {
        snap.has_active_free = false;
        snap.free_entities.clear();
        snap.combined_fg_mask.release();
        _cached_mesh_plain = CanonicalMesh{};
        _cached_mesh_cov = CanonicalMesh{};
        _cached_mesh_id_plain = 0;
        _cached_mesh_id_cov = 0;
        _cached_mesh_rev_plain = 0;
        _cached_mesh_rev_cov = 0;
    } else {
        if (!_pending_remove_free_ids.empty()) {
            snap.free_entities.erase(
                std::remove_if(snap.free_entities.begin(), snap.free_entities.end(),
                               [this](const FreeEntitySnapshot& fe) {
                                   return std::find(_pending_remove_free_ids.begin(),
                                                    _pending_remove_free_ids.end(),
                                                    fe.instance_id) != _pending_remove_free_ids.end();
                               }),
                snap.free_entities.end());
            snap.has_active_free = !snap.free_entities.empty();
            if (snap.has_active_free) snap.active_free = snap.free_entities.back();
        }
        if (!snap.has_active_free) {
            _cached_mesh_plain = CanonicalMesh{};
            _cached_mesh_cov = CanonicalMesh{};
            _cached_mesh_id_plain = 0;
            _cached_mesh_id_cov = 0;
            _cached_mesh_rev_plain = 0;
            _cached_mesh_rev_cov = 0;
        } else {
            const int cur_id = snap.active_free.instance_id;
            if (_cached_mesh_id_plain != cur_id) {
                _cached_mesh_plain = CanonicalMesh{};
                _cached_mesh_id_plain = 0;
                _cached_mesh_rev_plain = 0;
            }
            if (_cached_mesh_id_cov != cur_id) {
                _cached_mesh_cov = CanonicalMesh{};
                _cached_mesh_id_cov = 0;
                _cached_mesh_rev_cov = 0;
            }
            if (did_extract && extracted_id == cur_id) {
                if (color_by_coverage) {
                    _cached_mesh_cov = std::move(extracted_mesh);
                    _cached_mesh_id_cov = cur_id;
                    _cached_mesh_rev_cov = active_token;
                } else {
                    _cached_mesh_plain = std::move(extracted_mesh);
                    _cached_mesh_id_plain = cur_id;
                    _cached_mesh_rev_plain = active_token;
                }
            }
        }
    }
    _cached_snap = std::move(snap);
}

bool SceneGraphManager::hasCadModel() const {
    std::lock_guard<std::mutex> slk(_state_mtx);
    return _cached_snap.cad_initialized;
}

std::string SceneGraphManager::cadModelName() const {
    std::lock_guard<std::mutex> slk(_state_mtx);
    return _cached_snap.cad_initialized ? _cached_snap.cad_model_name : std::string();
}

bool SceneGraphManager::loadCadModelOnnx(const std::string& onnx_path,
                                         bool enable_multi_instance,
                                         bool enable_temporal) {
    std::lock_guard<std::mutex> clk(_compute_mtx);
    drainPendingLocked();
    if (!_cad_estimator.loadModelOnnx(onnx_path)) return false;
    _cad_estimator.setMultiInstanceMode(enable_multi_instance, 4);
    _cad_estimator.setTemporalTrackingEnabled(enable_temporal);
    {
        std::lock_guard<std::mutex> slk(_state_mtx);
        _multi_mode = enable_multi_instance;
        _temporal_enabled = enable_temporal;
        _has_last_accepted = false;
        _miss_streak = 0;
        _multi_slots.clear();
        _next_multi_id = 1;
        _pending_cad_reset = false;
        _pending_multi_sync = false;
        _pending_temporal_sync = false;
        ++_cad_gen;
    }
    refreshCachedSnapshotLocked(false, false);
    return true;
}

void SceneGraphManager::setMultiInstanceEnabled(bool en) {
    std::unique_lock<std::mutex> clk(_compute_mtx, std::try_to_lock);
    bool changed = false;
    {
        std::lock_guard<std::mutex> slk(_state_mtx);
        if (_multi_mode == en) return;
        _multi_mode = en;
        _multi_slots.clear();
        _next_multi_id = 1;
        _has_last_accepted = false;
        ++_cad_gen;
        changed = true;
        if (!clk.owns_lock()) _pending_multi_sync = true;
    }
    if (changed && clk.owns_lock()) {
        _cad_estimator.setMultiInstanceMode(en, 4);
    }
}

void SceneGraphManager::setTemporalTrackingEnabled(bool en) {
    std::unique_lock<std::mutex> clk(_compute_mtx, std::try_to_lock);
    {
        std::lock_guard<std::mutex> slk(_state_mtx);
        _temporal_enabled = en;
        if (!en) {
            _has_last_accepted = false;
            _miss_streak = 0;
            _multi_slots.clear();
        }
        ++_cad_gen;
        if (!clk.owns_lock()) _pending_temporal_sync = true;
    }
    if (clk.owns_lock()) {
        _cad_estimator.setTemporalTrackingEnabled(en);
    }
}

void SceneGraphManager::resetTrackingState() {
    std::unique_lock<std::mutex> clk(_compute_mtx, std::try_to_lock);
    {
        std::lock_guard<std::mutex> slk(_state_mtx);
        _has_last_accepted = false;
        _miss_streak = 0;
        _multi_slots.clear();
        _next_multi_id = 1;
        ++_cad_gen;
        if (!clk.owns_lock()) _pending_cad_reset = true;
    }
    if (clk.owns_lock()) {
        _cad_estimator.resetTemporalTrack();
    }
}

int SceneGraphManager::spawnModelFreeFromClick(const RgbdFrame& frame,
                                               const cv::Point& click_uv,
                                               const std::string& label) {
    std::lock_guard<std::mutex> clk(_compute_mtx);
    drainPendingLocked();
    auto tracker = std::make_unique<ModelFreeTracker>(_next_free_id++);
    if (!tracker->initFromClick(frame, click_uv, label)) return -1;
    const int id = tracker->instanceId();
    _free_trackers.push_back(std::move(tracker));
    {
        std::lock_guard<std::mutex> slk(_state_mtx);
        ++_free_gen;
    }
    refreshCachedSnapshotLocked(false, false);
    return id;
}

int SceneGraphManager::spawnModelFreeFromBox(const RgbdFrame& frame,
                                             const cv::Rect& box,
                                             const std::string& label) {
    std::lock_guard<std::mutex> clk(_compute_mtx);
    drainPendingLocked();
    auto tracker = std::make_unique<ModelFreeTracker>(_next_free_id++);
    if (!tracker->initFromBox(frame, box, label)) return -1;
    const int id = tracker->instanceId();
    _free_trackers.push_back(std::move(tracker));
    {
        std::lock_guard<std::mutex> slk(_state_mtx);
        ++_free_gen;
    }
    refreshCachedSnapshotLocked(false, false);
    return id;
}

void SceneGraphManager::removeModelFreeObject(int instance_id) {
    std::unique_lock<std::mutex> clk(_compute_mtx, std::try_to_lock);
    {
        std::lock_guard<std::mutex> slk(_state_mtx);
        ++_free_gen;
        _cached_snap.free_entities.erase(
            std::remove_if(_cached_snap.free_entities.begin(), _cached_snap.free_entities.end(),
                           [instance_id](const FreeEntitySnapshot& fe) { return fe.instance_id == instance_id; }),
            _cached_snap.free_entities.end());
        _cached_snap.has_active_free = !_cached_snap.free_entities.empty();
        if (_cached_snap.has_active_free) _cached_snap.active_free = _cached_snap.free_entities.back();
        const int cur_active_id = _cached_snap.has_active_free ? _cached_snap.active_free.instance_id : 0;
        if (!_cached_snap.has_active_free || _cached_mesh_id_plain == instance_id || _cached_mesh_id_plain != cur_active_id) {
            _cached_mesh_plain = CanonicalMesh{};
            _cached_mesh_id_plain = 0;
            _cached_mesh_rev_plain = 0;
        }
        if (!_cached_snap.has_active_free || _cached_mesh_id_cov == instance_id || _cached_mesh_id_cov != cur_active_id) {
            _cached_mesh_cov = CanonicalMesh{};
            _cached_mesh_id_cov = 0;
            _cached_mesh_rev_cov = 0;
        }
        if (!clk.owns_lock()) _pending_remove_free_ids.push_back(instance_id);
    }
    if (clk.owns_lock()) {
        _free_trackers.erase(
            std::remove_if(_free_trackers.begin(), _free_trackers.end(),
                           [instance_id](const std::unique_ptr<ModelFreeTracker>& t) {
                               return t->instanceId() == instance_id;
                           }),
            _free_trackers.end());
        refreshCachedSnapshotLocked(false, false);
    }
}

void SceneGraphManager::clearModelFreeObjects() {
    std::unique_lock<std::mutex> clk(_compute_mtx, std::try_to_lock);
    {
        std::lock_guard<std::mutex> slk(_state_mtx);
        ++_free_gen;
        _cached_snap.has_active_free = false;
        _cached_snap.free_entities.clear();
        _cached_snap.combined_fg_mask.release();
        _cached_mesh_plain = CanonicalMesh{};
        _cached_mesh_cov = CanonicalMesh{};
        _cached_mesh_id_plain = 0;
        _cached_mesh_id_cov = 0;
        _cached_mesh_rev_plain = 0;
        _cached_mesh_rev_cov = 0;
        if (!clk.owns_lock()) {
            _pending_clear_free = true;
            _pending_remove_free_ids.clear();
        }
    }
    if (clk.owns_lock()) {
        _free_trackers.clear();
    }
}

bool SceneGraphManager::hasActiveModelFreeObject() const {
    std::lock_guard<std::mutex> slk(_state_mtx);
    return _cached_snap.has_active_free;
}

CanonicalMesh SceneGraphManager::extractActiveModelFreeLiveMesh(bool color_by_coverage) const {
    std::lock_guard<std::mutex> clk(_compute_mtx);
    drainPendingLocked();
    if (_free_trackers.empty()) return CanonicalMesh{};
    return _free_trackers.back()->extractLiveMesh(color_by_coverage);
}

CanonicalMesh SceneGraphManager::crystallizeActiveModelFreeMesh() const {
    std::lock_guard<std::mutex> clk(_compute_mtx);
    drainPendingLocked();
    if (_free_trackers.empty()) return CanonicalMesh{};
    return _free_trackers.back()->crystallizeToCanonicalMesh();
}

SceneRenderSnapshot SceneGraphManager::captureRenderSnapshot(bool include_fg_mask,
                                                             bool include_live_mesh,
                                                             bool color_by_coverage,
                                                             uint64_t& io_last_mesh_rev,
                                                             bool& io_last_cov_mode) const {
    std::unique_lock<std::mutex> clk(_compute_mtx, std::try_to_lock);
    if (clk.owns_lock()) {
        drainPendingLocked();
        refreshCachedSnapshotLocked(include_live_mesh, color_by_coverage);
    }

    std::lock_guard<std::mutex> slk(_state_mtx);
    SceneRenderSnapshot out = _cached_snap;
    if (!include_fg_mask) {
        out.combined_fg_mask.release();
    } else if (!_cached_snap.combined_fg_mask.empty()) {
        out.combined_fg_mask = _cached_snap.combined_fg_mask.clone();
    }

    if (out.has_active_free) {
        const uint64_t avail_rev = color_by_coverage ? _cached_mesh_rev_cov : _cached_mesh_rev_plain;
        const int avail_id = color_by_coverage ? _cached_mesh_id_cov : _cached_mesh_id_plain;
        const CanonicalMesh& mesh_ref = color_by_coverage ? _cached_mesh_cov : _cached_mesh_plain;
        if (include_live_mesh && avail_rev > 0 && avail_id == out.active_free.instance_id &&
            (avail_rev != io_last_mesh_rev || color_by_coverage != io_last_cov_mode)) {
            out.live_mesh = mesh_ref;
            out.has_new_live_mesh = !out.live_mesh.empty();
            io_last_mesh_rev = avail_rev;
            io_last_cov_mode = color_by_coverage;
        }
    } else {
        io_last_mesh_rev = 0;
    }
    return out;
}

std::vector<ObjectPose> SceneGraphManager::processFrame(const RgbdFrame& frame,
                                                        bool run_cad_branch,
                                                        const cv::Rect& roi_hint,
                                                        bool single_shot_mode,
                                                        bool include_hold_poses) {
    std::lock_guard<std::mutex> clk(_compute_mtx);
    drainPendingLocked();
    std::vector<ObjectPose> all_poses;
    if (!frame.valid()) return all_poses;

    uint64_t cad_gen_start = 0;
    uint64_t free_gen_start = 0;
    bool multi_mode_snap = false;
    bool temporal_snap = true;
    bool has_last_snap = false;
    int miss_streak_snap = 0;
    {
        std::lock_guard<std::mutex> slk(_state_mtx);
        cad_gen_start = _cad_gen;
        free_gen_start = _free_gen;
        multi_mode_snap = _multi_mode;
        temporal_snap = _temporal_enabled;
        has_last_snap = _has_last_accepted;
        miss_streak_snap = _miss_streak;
    }

    if (run_cad_branch && _cad_estimator.isInitialized()) {
        const bool use_temporal = temporal_snap && !single_shot_mode;
        _cad_estimator.setTemporalTrackingEnabled(use_temporal && !multi_mode_snap);
        if (single_shot_mode) {
            _cad_estimator.resetTemporalTrack();
        }

        // Heavy inference runs WITHOUT holding _state_mtx so UI queries/resets never block!
        auto cad_poses = _cad_estimator.estimateMultiObjects(frame.rgb, frame.depth_z16, frame.intrinsics, roi_hint);

        const double cad_diag = _cad_estimator.realBoundingDiagM();
        const bool is_floor = _cad_estimator.isFloorStanding();
        const std::string model_name = _cad_estimator.modelName();
        const bool base_hold = (use_temporal && !multi_mode_snap && has_last_snap && miss_streak_snap < 2);

        // 1. Strict DetectionAcceptancePolicy gate
        cad_poses.erase(
            std::remove_if(cad_poses.begin(), cad_poses.end(), [&](const ObjectPose& p) {
                const bool hold = (p.is_hold || p.method == "TRACKED/HOLD" || p.method == "warm_start_icp" || base_hold);
                return !DetectionAcceptancePolicy::isAccepted(p, cad_diag, is_floor, hold);
            }),
            cad_poses.end());

        cad_poses.erase(
            std::remove_if(cad_poses.begin(), cad_poses.end(), [](const ObjectPose& p) {
                return p.is_hold || p.method == "TRACKED/HOLD";
            }),
            cad_poses.end());

        // 2. Generation-checked commit into stabilizer state under _state_mtx
        std::lock_guard<std::mutex> slk(_state_mtx);
        if (_cad_gen == cad_gen_start) {
            if (use_temporal && !multi_mode_snap) {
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
            } else if (use_temporal && multi_mode_snap) {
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
    }

    // Model-Free tracking runs WITHOUT holding _state_mtx, then checks _free_gen before publishing
    std::vector<ObjectPose> free_poses;
    free_poses.reserve(_free_trackers.size());
    for (auto& ft : _free_trackers) {
        ObjectPose fp = ft->processFrame(frame);
        if (fp.valid && (include_hold_poses || !fp.is_hold)) {
            free_poses.push_back(std::move(fp));
        }
    }

    bool free_still_valid = false;
    {
        std::lock_guard<std::mutex> slk(_state_mtx);
        free_still_valid = (_free_gen == free_gen_start);
    }
    if (free_still_valid) {
        for (auto& fp : free_poses) all_poses.push_back(std::move(fp));
    }

    drainPendingLocked();
    refreshCachedSnapshotLocked(false, false);
    return all_poses;
}

void SceneGraphManager::drawSceneOverlay(cv::Mat& vis_bgr,
                                         const std::vector<ObjectPose>& poses,
                                         const CameraIntrinsics& intr) const {
    if (vis_bgr.empty()) return;
    std::lock_guard<std::mutex> clk(_compute_mtx);
    drainPendingLocked();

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
