#pragma once

#include "UniversalPoseEstimator.h"
#include "z2c/engine/ModelFreeTracker.h"
#include <memory>
#include <string>
#include <vector>

namespace z2c {

// Unified Hybrid 6DoF Scene Graph Manager:
// Tracks known CAD objects (Zero-Click Sub-2mm Model-Based) AND unknown clicked/boxed objects
// (Model-Free Point2Pose + Live TSDF) side-by-side in the same RGB-D stream!
class SceneGraphManager {
public:
    SceneGraphManager() = default;

    // Model-Based CAD slot management
    bool loadCadModelOnnx(const std::string& onnx_path, bool enable_multi_instance = true, bool enable_temporal = true);
    bool hasCadModel() const noexcept { return _cad_estimator.isInitialized(); }
    tmcad::UniversalPoseEstimator& cadEstimator() noexcept { return _cad_estimator; }
    const tmcad::UniversalPoseEstimator& cadEstimator() const noexcept { return _cad_estimator; }

    // Model-Free unknown object slot management (Point2Pose mode)
    int spawnModelFreeFromClick(const RgbdFrame& frame, const cv::Point& click_uv, const std::string& label = "unknown_obj");
    int spawnModelFreeFromBox(const RgbdFrame& frame, const cv::Rect& box, const std::string& label = "unknown_obj");
    void clearModelFreeObjects();

    const std::vector<std::unique_ptr<ModelFreeTracker>>& modelFreeTrackers() const noexcept {
        return _free_trackers;
    }
    ModelFreeTracker* activeModelFreeTracker() noexcept {
        return _free_trackers.empty() ? nullptr : _free_trackers.back().get();
    }

    // Unified frame step returning all active Known CAD + Unknown Model-Free 6DoF poses
    std::vector<ObjectPose> processFrame(const RgbdFrame& frame, bool run_cad_branch = true);

    // Unified HUD rendering for both CAD wireframes and Model-Free OBBs
    void drawSceneOverlay(cv::Mat& vis_bgr, const std::vector<ObjectPose>& poses, const CameraIntrinsics& intr) const;

private:
    tmcad::UniversalPoseEstimator _cad_estimator;
    std::vector<std::unique_ptr<ModelFreeTracker>> _free_trackers;
    int _next_free_id = 101;
};

} // namespace z2c
