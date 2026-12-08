#pragma once

#include <opencv2/core.hpp>
#include <functional>
#include <vector>
#include "ObjectPose.h"
#include "CameraIntrinsics.h"
#include "PoseObservability.h"
#include "z2c/primitives/KeypointLandmarkBank.h"
#include "z2c/primitives/M3TContourOptimizer.h"

namespace tmcad {

enum class TrackState {
    SEARCHING,
    TRACKING,
    HOLD,
    LOST
};

struct PoseRefinerCallbacks {
    std::function<void(const cv::Mat&, const cv::Mat&, const std::vector<cv::Vec3f>&, ObjectPose&, const CameraIntrinsics&, IcpObservability6DoF*)> runLocalIcp;
    std::function<double(const cv::Mat&, const cv::Mat&, const cv::Vec4d&, bool, ObjectPose&, const CameraIntrinsics&)> runLocalSilhouette;
    std::function<bool(const std::vector<cv::Vec3f>&, const cv::Mat&, double, ObjectPose&, const CameraIntrinsics&)> evaluatePose;
    std::function<double(const cv::Mat&, const ObjectPose&, const CameraIntrinsics&)> computeDepthCoverage;
    std::function<double(const cv::Mat&, const ObjectPose&, const CameraIntrinsics&)> computeFreeSpaceViolation;
    std::function<void(const ObjectPose&, const CameraIntrinsics&, int, int, std::vector<cv::Vec3d>&)> getVisibleCadPoints;
    std::function<void(ObjectPose&, const CameraIntrinsics&, int, int)> finalizeGeometry;
    const std::vector<cv::Vec3f>* cad_surface_pts{nullptr};
};

class TemporalPoseTracker {
public:
    TemporalPoseTracker() = default;

    void configure(double cad_diag_m,
                   const cv::Vec3d& cad_min,
                   const cv::Vec3d& cad_max,
                   bool is_floor_standing,
                   const std::vector<cv::Matx33d>& symmetry_matrices);

    void setEnabled(bool enable) noexcept {
        _enabled = enable;
        if (!enable) reset();
    }
    bool isEnabled() const noexcept { return _enabled; }

    void reset() noexcept;

    TrackState state() const noexcept { return _state; }
    bool isTrackingActive() const noexcept {
        return _enabled && (_state == TrackState::TRACKING || _state == TrackState::HOLD) && _track_pose.valid;
    }
    bool hasOccludedMemory() const noexcept {
        return _enabled && _state == TrackState::LOST && _landmark_bank.size() >= 8 && _occluded_frames < 300;
    }
    size_t landmarkCount() const noexcept { return _landmark_bank.size(); }
    bool hasTextureAnchorLock() const noexcept { return _f2m_locked && _landmark_bank.size() >= 14; }
    const ObjectPose& currentPose() const noexcept { return _track_pose; }

    bool trackFrame(const cv::Mat& rgb,
                    const cv::Mat& depth_z16,
                    const CameraIntrinsics& intr,
                    const PoseRefinerCallbacks& cb,
                    ObjectPose& out_pose,
                    std::vector<cv::Vec3f>& out_local_fg);

    // Long-range (< 2.5 ms) Point2Pose Occlusion Re-ID using frozen Object-Centric 256-bit Landmark Bank + M3T + ICP
    bool tryRelocalizeFromMemory(const cv::Mat& rgb,
                                 const cv::Mat& depth_z16,
                                 const CameraIntrinsics& intr,
                                 const PoseRefinerCallbacks& cb,
                                 ObjectPose& out_pose,
                                 std::vector<cv::Vec3f>& out_local_fg);

    void updateFromGlobal(ObjectPose& global_pose,
                          const cv::Mat& rgb,
                          const cv::Vec4d& floor_plane,
                          bool floor_detected,
                          const CameraIntrinsics& intr,
                          const PoseRefinerCallbacks& cb,
                          const cv::Mat& fg_mask_2d = cv::Mat(),
                          const cv::Mat& depth_z16 = cv::Mat());

    double symmetryAwareRotationDiffDeg(const cv::Matx33d& R_prev, const cv::Matx33d& R_curr) const;

private:
    void enterOccludedMemory() noexcept;
    void harvestCanonicalLandmarks(const cv::Mat& gray,
                                   const cv::Mat& rgb,
                                   const cv::Mat& depth_z16,
                                   const ObjectPose& pose,
                                   const CameraIntrinsics& intr,
                                   const PoseRefinerCallbacks& cb);
    bool passesPoseJumpGuard(const ObjectPose& cand, const IcpObservability6DoF* obs = nullptr) const;

    void buildColorAppearanceModel(const cv::Mat& rgb,
                                   const cv::Mat& fg_mask_2d,
                                   const ObjectPose& pose,
                                   const CameraIntrinsics& intr,
                                   const PoseRefinerCallbacks& cb);

    void seedKeypoints2D(const cv::Mat& gray,
                         const cv::Mat& rgb,
                         const ObjectPose& pose,
                         const CameraIntrinsics& intr,
                         const PoseRefinerCallbacks& cb);

    bool trackKeypointsPyrLKAndPnP(const cv::Mat& curr_gray,
                                   const CameraIntrinsics& intr,
                                   cv::Matx33d& out_R,
                                   cv::Vec3d& out_t);

    bool _enabled{false};
    TrackState _state{TrackState::SEARCHING};
    int _confirm_streak{0};
    int _lost_streak{0};
    int _weak_frames{0};
    int _tracked_frames{0};

    double _cad_diag_m{0.20};
    cv::Vec3d _cad_min{-0.1, -0.1, -0.1};
    cv::Vec3d _cad_max{ 0.1,  0.1,  0.1};
    bool _is_floor_standing{false};
    std::vector<cv::Matx33d> _symmetry_matrices;

    bool _has_floor{false};
    cv::Vec4d _floor_plane{0.0, -1.0, 0.0, 0.0};
    ObjectPose _track_pose;
    ObjectPose _prev_global_pose;
    cv::Vec3d _vel_trans_cam{0.0, 0.0, 0.0};
    cv::Vec3d _vel_omega_cam{0.0, 0.0, 0.0};
    IcpObservability6DoF _last_obs;
    double _last_depth_cov{1.0};
    int _fs_violation_streak{0};
    double _last_fs_violation{0.0};

    cv::Mat _prev_gray;
    std::vector<cv::Point2f> _kpts_2d;
    std::vector<cv::Point3f> _kpts_3d_cad;

    std::vector<uint8_t> _color_post_lut;
    bool _color_model_valid{false};

    // Point2Pose Hybrid f2m Landmark Bank + DLR M3T Region Contour + Long-Range Occlusion Re-ID Memory
    z2c::KeypointLandmarkBank _landmark_bank{256};
    z2c::M3TContourOptimizer _contour_opt;
    ObjectPose _frozen_reid_pose;
    int _occluded_frames{0};
    bool _f2m_locked{false};
};

} // namespace tmcad
