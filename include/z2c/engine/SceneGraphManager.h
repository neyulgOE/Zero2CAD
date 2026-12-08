#pragma once

#include "UniversalPoseEstimator.h"
#include "z2c/engine/ModelFreeTracker.h"
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace z2c {

struct FreeEntitySnapshot {
    int instance_id = 0;
    cv::Vec3d bbox_min{-0.055, -0.055, -0.055};
    cv::Vec3d bbox_max{ 0.055,  0.055,  0.055};
    ModelFreeState state = ModelFreeState::UNINITIALIZED;
    int fused_keyframes = 0;
    float coverage_ratio = 0.0f;
    uint64_t mesh_revision = 0;
};

// Thread-safe immutable snapshot produced by worker thread so Qt GUI renders at 60 FPS with ZERO data races!
struct SceneRenderSnapshot {
    bool cad_initialized = false;
    std::string cad_model_name;
    bool cad_is_floor_standing = false;
    double cad_bounding_diag_m = 0.2;
    cv::Vec3d cad_min{-0.05, -0.05, -0.05};
    cv::Vec3d cad_max{ 0.05,  0.05,  0.05};
    std::vector<FeatureEdge3D> cad_edges;
    std::vector<cv::Vec3f> cad_surface_pts;
    int last_valid_depth_pts = 0;

    bool has_active_free = false;
    FreeEntitySnapshot active_free;
    std::vector<FreeEntitySnapshot> free_entities;
    cv::Mat combined_fg_mask;

    bool has_new_live_mesh = false;
    CanonicalMesh live_mesh;
};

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
    std::mutex& mutex() const noexcept { return _mtx; }

    // Model-Free unknown object slot management (Point2Pose mode)
    int spawnModelFreeFromClick(const RgbdFrame& frame, const cv::Point& click_uv, const std::string& label = "unknown_obj");
    int spawnModelFreeFromBox(const RgbdFrame& frame, const cv::Rect& box, const std::string& label = "unknown_obj");
    void removeModelFreeObject(int instance_id);
    void clearModelFreeObjects();

    bool hasActiveModelFreeObject() const;
    CanonicalMesh extractActiveModelFreeLiveMesh(bool color_by_coverage) const;
    CanonicalMesh crystallizeActiveModelFreeMesh() const;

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

    // Captures a lock-protected snapshot of scene metadata + optional live TSDF mesh off-UI-thread
    SceneRenderSnapshot captureRenderSnapshot(bool include_fg_mask,
                                              bool include_live_mesh,
                                              bool color_by_coverage,
                                              uint64_t& io_last_mesh_rev,
                                              bool& io_last_cov_mode) const;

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
