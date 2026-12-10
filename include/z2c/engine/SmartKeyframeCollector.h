#pragma once

#include "z2c/hal/RgbdFrame.h"
#include <mutex>
#include <opencv2/core.hpp>
#include <string>
#include <vector>

namespace z2c {

struct SmartFrameStatus {
    bool object_detected = false;
    bool has_table_plane = false;
    bool hand_detected = false;
    bool lifted_in_hand = false;
    bool is_steady = false;
    bool axisymmetric_low_texture = false;
    bool is_fixed_tripod = false;
    bool has_open_top_rim = false;
    bool just_snapped = false;
    bool manual_rejected = false;
    int active_pass = 1; // 1 = Top & Sides, 2 = Flipped Bottom
    bool capturing = false;
    int pass1_count = 0;
    int pass2_count = 0;
    int total_count = 0;
    int steady_streak = 0;
    int steady_target = 6;
    double sharpness = 0.0;
    double motion_diff = 0.0;
    double hand_ratio = 0.0;
    double novelty_score = 0.0;
    double median_depth_m = 0.0;
    int valid_depth_pts = 0;
    double depth_fill_ratio = 0.0;
    bool frame_quality_ok = false;
    int distinct_views_p1 = 0;
    int distinct_views_p2 = 0;
    int cavity_views_p1 = 0;
    int total_valid_3d_pts = 0;
    int readiness_pct = 0;
    bool ready_to_build = false;
    std::string gate_reason;
    std::string frame_quality_text;
    cv::Vec4d plane_abcd{0.0, 0.0, 1.0, 0.0};
    cv::Vec3d centroid_cam{0.0, 0.0, 0.0};
    cv::Vec3d obb_half_extents{0.04, 0.04, 0.04};
    cv::Matx33d obb_R_cam = cv::Matx33d::eye();
    cv::Mat fg_mask; // CV_8U (255 = foreground object, 0 = background/table/hand)
};

// Zero-Click Smart Keyframe + Two-Pass Collector (100% CPU, 0 MB VRAM, < 4 ms/frame):
//  - Automatically isolates the central 3D object above a RANSAC tabletop (or floating in-hand)
//  - Separates entering arms/hands from foreground objects cleanly without skin-color erasure
//  - Estimates a non-flat volumetric 3D OBB preview in camera coordinates
//  - Auto-snaps crisp, blur-free RGB-D keyframes via decoupled foreground/background 3D motion,
//    zero-centered appearance descriptors, and 3D depth-normal shape signatures
//  - Saves rgb/, depth_raw/, init_masks/, intrinsics.json, and smart_manifest.json
class SmartKeyframeCollector {
public:
    SmartKeyframeCollector() = default;

    void startCapture(int pass_id, const std::string& session_dir, const CameraIntrinsics& intr);
    void pauseCapture();
    void switchPass(int pass_id);
    void requestManualSnap();
    bool undoLastSnap();
    void reset();

    // Optional user click/box hint; empty rect restores pure zero-click central detection
    void setOptionalFocusRoi(const cv::Rect& roi);

    std::string sessionDir() const;
    int totalSnapped() const;
    int passCount(int pass_id) const;
    bool isCapturing() const;
    int activePass() const;
    std::string pass2GuidanceHint(bool manual_mode) const;

    SmartFrameStatus processFrame(const RgbdFrame& frame);

private:
    struct SnappedMeta {
        int id = 0;
        int pass_id = 1;
        std::string filename;
        bool has_table = false;
        cv::Vec4d plane_abcd{0.0, 0.0, 1.0, 0.0};
        bool hand_detected = false;
        double hand_ratio = 0.0;
        double sharpness = 0.0;
        cv::Vec3d centroid_cam{0.0, 0.0, 0.0};
        cv::Vec3d obb_half_extents{0.04, 0.04, 0.04};
        cv::Matx33d obb_R_cam = cv::Matx33d::eye();
        cv::Mat app_sig;  // 1xN float32 L2-normalized zero-centered Lab + multi-slice HSV hist
        cv::Mat geom_sig; // 1xN float32 L2-normalized relative-depth + surface-normal + aspect sig
        int valid_depth_pts = 0;
        bool counts_as_distinct = true;
        double cam_elev_deg = 0.0;
        bool bg_moved = false;
        bool open_rim_cand = false;
        bool sees_deep_cavity = false;
    };

    struct SegmentationResult {
        bool detected = false;
        bool has_table = false;
        bool hand_detected = false;
        bool lifted_in_hand = false;
        double hand_ratio = 0.0;
        double median_depth_m = 0.0;
        int valid_depth_pts = 0;
        double depth_fill_ratio = 0.0;
        cv::Vec4d plane_abcd{0.0, 0.0, 1.0, 0.0};
        cv::Vec3d vis_centroid_cam{0.0, 0.0, 0.0};
        cv::Vec3d centroid_cam{0.0, 0.0, 0.0};
        cv::Vec3d obb_half_extents{0.04, 0.04, 0.04};
        cv::Matx33d obb_R_cam = cv::Matx33d::eye();
        cv::Rect bbox_full;
        cv::Mat fg_mask_full;
    };

    struct MotionNoveltyResult {
        bool fg_kabsch_ok = false;
        int fg_inliers = 0;
        double fg_rot_deg = 0.0;
        double fg_trans_m = 0.0;
        bool fg_turnover = false;
        bool bg_kabsch_ok = false;
        int bg_inliers = 0;
        double bg_rot_deg = 0.0;
        double bg_trans_m = 0.0;
        bool coaster_kabsch_ok = false;
        double coaster_rot_deg = 0.0;
    };

    SegmentationResult segmentZeroClick(const RgbdFrame& frame) const;
    bool detectTablePlaneHalf(const cv::Mat& pts_3d,
                              const cv::Mat& valid_mask,
                              cv::Vec4d& out_abcd) const;
    cv::Mat computeAppearanceSig(const cv::Mat& bgr,
                                 const cv::Mat& fg_mask,
                                 const cv::Rect& bbox) const;
    cv::Mat computeGeometrySig(const cv::Mat& depth_z16,
                               const cv::Mat& fg_mask,
                               const cv::Rect& bbox,
                               const cv::Vec3d& obb_half_extents,
                               double depth_scale) const;
    MotionNoveltyResult estimateMotionVsLastSnap(const cv::Mat& gray,
                                                 const cv::Mat& depth_z16,
                                                 const cv::Mat& fg_mask,
                                                 const CameraIntrinsics& intr,
                                                 bool has_table,
                                                 const cv::Vec4d& curr_plane,
                                                 double median_depth_m,
                                                 const cv::Vec3d& obj_vis_centroid) const;
    bool detectAxisymmetricLowTexture(const cv::Mat& gray,
                                      const cv::Mat& depth_z16,
                                      const SegmentationResult& seg,
                                      const CameraIntrinsics& intr) const;
    void inspectTopCavityGeometry(const cv::Mat& depth_z16,
                                  const SegmentationResult& seg,
                                  const CameraIntrinsics& intr,
                                  double depth_scale,
                                  bool& out_open_rim,
                                  bool& out_deep_cavity) const;
    void saveKeyframeLocked(const RgbdFrame& frame,
                            const SegmentationResult& seg,
                            const cv::Mat& app_sig,
                            const cv::Mat& geom_sig,
                            double sharpness,
                            bool counts_as_distinct,
                            SmartFrameStatus& out_st);
    void recomputeReadinessLocked();
    void restoreLastSnapInPassLocked();
    void writeIntrinsicsLocked(const CameraIntrinsics& intr) const;
    void writeManifestLocked() const;

    mutable std::mutex _mtx;
    bool _capturing = false;
    int _active_pass = 1;
    std::string _session_dir;
    bool _intrinsics_written = false;
    CameraIntrinsics _intrinsics;
    cv::Rect _focus_roi;

    // Temporal stillness & sharpness baseline
    cv::Mat _prev_small_gray;
    cv::Vec3d _prev_vis_centroid{0.0, 0.0, 0.0};
    bool _has_prev_frame = false;
    int _steady_streak = 0;
    int _frames_since_snap = 100;
    double _rolling_sharpness = 40.0;
    int _manual_snap_retries = 0;
    bool _pass2_waiting_for_flip = false;

    // Last snapped frame state within active pass for fast 3D-3D novelty gating
    cv::Mat _last_snap_gray;
    cv::Mat _last_snap_depth;
    cv::Mat _last_snap_mask;
    bool _last_snap_has_table = false;
    cv::Vec4d _last_snap_plane{0.0, 0.0, 1.0, 0.0};
    double _last_snap_median_z = 0.35;
    cv::Matx33d _last_snap_obb_R = cv::Matx33d::eye();
    cv::Vec3d _last_snap_extents{0.04, 0.04, 0.04};
    int _last_snap_pass = 0;

    std::vector<SnappedMeta> _snaps;
    int _pass1_count = 0;
    int _pass2_count = 0;
    int _distinct_p1 = 0;
    int _distinct_p2 = 0;
    int _unique_valid_pts_p1 = 0;
    int _unique_valid_pts_p2 = 0;
    bool _has_stable_table = false;
    cv::Vec4d _stable_table_plane{0.0, 0.0, 1.0, 0.0};
    double _ref_obj_height_m = 0.0;
    double _ref_obj_max_xy_m = 0.0;
    int _ref_obj_mask_px = 0;
    bool _ever_axisym_p1 = false;
    double _last_bg_rot_deg = 0.0;
    bool _is_fixed_tripod = false;
    bool _has_open_top_rim = false;
    int _cavity_views_p1 = 0;
};

} // namespace z2c
