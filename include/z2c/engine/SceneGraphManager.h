#pragma once

#include "UniversalPoseEstimator.h"
#include "z2c/engine/ModelFreeTracker.h"
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace z2c {

// Unified Hybrid 6DoF Scene Graph Manager:
// Combines Model-Based Black-Box ONNX (with DetectionAcceptancePolicy + Jump/Tilt Guard + Deadband/EMA)
// AND Model-Free Point2Pose Unknown Object Trackers in a single thread-safe engine.
class SceneGraphManager {
public:
    SceneGraphManager() = default;

    // Model-Based CAD slot management (default multi_instance = false for clean single-target lock)
    bool loadCadModelOnnx(const std::string& onnx_path,
                          bool enable_multi_instance = false,
                          bool enable_temporal = true);
    void setMultiInstanceEnabled(bool en);
    void setTemporalTrackingEnabled(bool en);
    void resetTrackingState();

    bool hasCadModel() const noexcept { return _cad_estimator.isInitialized(); }
    tmcad::UniversalPoseEstimator& cadEstimator() noexcept { return _cad_estimator; }
    const tmcad::UniversalPoseEstimator& cadEstimator() const noexcept { return _cad_estimator; }
    std::mutex& mutex() noexcept { return _mtx; }

    // Model-Free unknown object slot management (Point2Pose mode)
    int spawnModelFreeFromClick(const RgbdFrame& frame, const cv::Point& click_uv, const std::string& label = "unknown_obj");
    int spawnModelFreeFromBox(const RgbdFrame& frame, const cv::Rect& box, const std::string& label = "unknown_obj");
    void removeModelFreeObject(int instance_id);
    void clearModelFreeObjects();

    const std::vector<std::unique_ptr<ModelFreeTracker>>& modelFreeTrackers() const noexcept {
        return _free_trackers;
    }
    ModelFreeTracker* activeModelFreeTracker() noexcept {
        return _free_trackers.empty() ? nullptr : _free_trackers.back().get();
    }

    // Unified frame step returning strictly validated & stabilized 6DoF poses
    std::vector<ObjectPose> processFrame(const RgbdFrame& frame,
                                         bool run_cad_branch = true,
                                         const cv::Rect& roi_hint = cv::Rect(),
                                         bool single_shot_mode = false);

    // Fallback OpenCV HUD rendering (for CLI / export)
    void drawSceneOverlay(cv::Mat& vis_bgr, const std::vector<ObjectPose>& poses, const CameraIntrinsics& intr) const;

private:
    struct StabilizedSlot {
        int id = 1;
        ObjectPose pose;
        int miss_streak = 0;
    };

    mutable std::mutex _mtx;
    tmcad::UniversalPoseEstimator _cad_estimator;
    bool _multi_mode = false;
    bool _temporal_enabled = true;

    // Single-instance temporal stabilizer state
    bool _has_last_accepted = false;
    ObjectPose _last_accepted;
    int _hit_streak = 0;
    int _miss_streak = 0;
    cv::Rect _auto_roi;

    // Multi-instance 3D slot stabilizer state
    std::vector<StabilizedSlot> _multi_slots;
    int _next_multi_id = 1;

    // Model-Free Point2Pose trackers
    std::vector<std::unique_ptr<ModelFreeTracker>> _free_trackers;
    int _next_free_id = 101;
};

} // namespace z2c
