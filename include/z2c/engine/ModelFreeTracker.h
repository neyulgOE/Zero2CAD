#pragma once

#include "z2c/hal/CanonicalMesh.h"
#include "z2c/hal/RgbdFrame.h"
#include "z2c/primitives/KeypointLandmarkBank.h"
#include "z2c/primitives/M3TContourOptimizer.h"
#include "z2c/primitives/ObjectTsdfVolume.h"
#include "z2c/primitives/Schur6D.h"

#include <opencv2/core.hpp>
#include <string>
#include <vector>

namespace z2c {

enum class ModelFreeState {
    UNINITIALIZED = 0,
    TRACKING = 1,
    HOLD = 2,
    OCCLUDED_MEMORY = 3 // Preserves Landmark Bank & TSDF while waiting for instant re-appearance
};

// Native C++17 implementation of Point2Pose principles:
// Causal, zero-prior 6DoF object tracking, long-range occlusion recovery, Schur Map-Growth Gate,
// and real-time Object-Centric TSDF 6-face 3D reconstruction in < 15 ms on CPU (0 GB VRAM).
class ModelFreeTracker {
public:
    struct Config {
        int tsdf_resolution = 128;         // 128^3 = 18.9 MB (18.0 MiB) flat RAM (8B voxel + 1B carve counter)
        double default_voxel_m = 0.002;    // Auto-adapts to object initial extent
        bool enable_live_tsdf = true;      // Grow 3D mesh online during tracking (In-Hand 6-Face Scan)
        bool enable_visual_hull = true;    // Carve background ghost voxels
        double map_growth_angle_deg = 7.0; // Minimum parallax to fuse new keyframe into TSDF
        double max_icp_rmse_m = 0.015;
    };

    explicit ModelFreeTracker(int instance_id = 1);
    explicit ModelFreeTracker(int instance_id, const Config& cfg);

    void reset();

    // Initialize from a single 2D click (u, v) on RGB-D frame
    bool initFromClick(const RgbdFrame& frame, const cv::Point& click_uv, const std::string& label = "unknown_obj");

    // Initialize from a 2D bounding box or precomputed binary mask
    bool initFromBox(const RgbdFrame& frame, const cv::Rect& roi_box, const std::string& label = "unknown_obj");
    bool initFromMask(const RgbdFrame& frame, const cv::Mat& fg_mask_u8, const std::string& label = "unknown_obj");

    // Process next streaming RGB-D frame causally
    ObjectPose processFrame(const RgbdFrame& frame);

    // Draw live 3D Oriented Bounding Box, coordinate axes, and tracked keypoints
    void drawOverlay(cv::Mat& vis_bgr, const ObjectPose& pose, const CameraIntrinsics& intr) const;

    // Extract current reconstructed 3D mesh (with optional Green/Amber angular coverage heatmap)
    CanonicalMesh extractLiveMesh(bool color_by_coverage = false) const;

    // Crystallize into a clean, canonicalized metric CAD mesh (Area-Weighted Centroid at origin)
    CanonicalMesh crystallizeToCanonicalMesh() const;

    ModelFreeState state() const noexcept { return _state; }
    int instanceId() const noexcept { return _instance_id; }
    const std::string& label() const noexcept { return _label; }
    float surfaceCoverageRatio() const noexcept { return _tsdf.computeAngularCoverageRatio(); }
    size_t landmarkCount() const noexcept { return _landmark_bank.size(); }
    int fusedKeyframesCount() const noexcept { return _fused_keyframes; }
    uint64_t meshRevision() const noexcept { return _mesh_revision; }
    double lastLatencyMs() const noexcept { return _last_latency_ms; }
    const IcpObservability6DoF& lastObservability() const noexcept { return _last_obs; }
    const cv::Mat& lastForegroundMask() const noexcept { return _last_fg_mask; }
    const cv::Vec3d& bboxMinObj() const noexcept { return _bbox_min_obj; }
    const cv::Vec3d& bboxMaxObj() const noexcept { return _bbox_max_obj; }

    void setLiveTsdfEnabled(bool enable) noexcept { _cfg.enable_live_tsdf = enable; }
    bool liveTsdfEnabled() const noexcept { return _cfg.enable_live_tsdf; }

private:
    bool detectSupportPlane(const cv::Mat& depth_z16,
                            const CameraIntrinsics& intr,
                            const cv::Rect& obj_roi,
                            const cv::Vec3d& seed_cam,
                            cv::Vec4d& out_plane) const;

    cv::Mat segmentObjectRegion(const cv::Mat& bgr,
                                const cv::Mat& depth_z16,
                                const CameraIntrinsics& intr,
                                const cv::Point& seed_uv,
                                const cv::Rect& hint_box) const;

    cv::Mat segmentForegroundNearPose(const cv::Mat& bgr,
                                      const cv::Mat& depth_z16,
                                      const CameraIntrinsics& intr,
                                      const cv::Matx33d& R,
                                      const cv::Vec3d& t) const;

    bool trackPyrLKAndPnP(const cv::Mat& gray,
                          const cv::Mat& depth_z16,
                          const CameraIntrinsics& intr,
                          cv::Matx33d& io_R,
                          cv::Vec3d& io_t,
                          int* out_inliers);

    void seedOpticalFlowPoints(const cv::Mat& gray,
                               const cv::Mat& depth_z16,
                               const cv::Mat& fg_mask_u8,
                               const CameraIntrinsics& intr,
                               const cv::Matx33d& R,
                               const cv::Vec3d& t);

    bool refineJointIcpAndContour(const cv::Mat& bgr,
                                  const cv::Mat& depth_z16,
                                  const cv::Mat& fg_mask_u8,
                                  const CameraIntrinsics& intr,
                                  cv::Matx33d& io_R,
                                  cv::Vec3d& io_t,
                                  double& out_rmse_m,
                                  int& out_inliers,
                                  IcpObservability6DoF& out_obs) const;

    ObjectPose buildOutputPose(bool valid,
                               const cv::Matx33d& R,
                               const cv::Vec3d& t,
                               double rmse_m,
                               int inliers,
                               float conf,
                               const std::string& method_tag,
                               const CameraIntrinsics& intr) const;

    int _instance_id = 1;
    std::string _label{"unknown_obj"};
    Config _cfg;
    ModelFreeState _state = ModelFreeState::UNINITIALIZED;

    int _frame_counter = 0;
    int _fused_keyframes = 0;
    uint64_t _mesh_revision = 0;
    int _lost_streak = 0;
    double _last_latency_ms = 0.0;
    bool _object_is_skin_toned = false;
    mutable bool _has_support_plane = false;
    mutable cv::Vec4d _support_plane{0.0, 0.0, 0.0, 0.0};
    double _init_obj_radius_m = 0.08;
    cv::Vec3d _prev_fused_t{0.0, 0.0, 0.0};

    cv::Matx33d _R_co = cv::Matx33d::eye();
    cv::Vec3d _t_co{0.0, 0.0, 0.5};
    cv::Vec3d _vel_t{0.0, 0.0, 0.0};
    cv::Vec3d _vel_w{0.0, 0.0, 0.0};

    // Keyframe angular history to gate Map-Growth on genuinely novel viewpoints
    std::vector<cv::Vec3d> _fused_view_dirs_obj;

    // Dynamic object-frame geometry extracted from TSDF
    std::vector<cv::Vec3f> _model_pts;
    std::vector<cv::Vec3f> _model_normals;
    cv::Vec3d _bbox_min_obj{-0.06, -0.06, -0.06};
    cv::Vec3d _bbox_max_obj{ 0.06,  0.06,  0.06};
    double _obj_diag_m = 0.15;

    // Short-term f2f PyrLK state
    cv::Mat _prev_gray;
    std::vector<cv::Point2f> _flow_pts_2d;
    std::vector<cv::Point3f> _flow_pts_obj;

    // Persistent Point2Pose primitives
    KeypointLandmarkBank _landmark_bank;
    M3TContourOptimizer _contour_opt;
    ObjectTsdfVolume _tsdf;
    IcpObservability6DoF _last_obs;
    cv::Mat _last_fg_mask;
};

} // namespace z2c
