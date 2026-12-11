#pragma once

#include <opencv2/core.hpp>
#include <onnxruntime_cxx_api.h>
#include <vector>
#include <string>
#include <future>
#include <chrono>
#include "RgbdFrame.h"
#include "ObjectPose.h"
#include "TemporalPoseTracker.h"
#include "CADSceneSegmenter.h"
#include "CADMaskMatcher.h"
#include "z2c/primitives/KissCompatibilityGraph.h"
#include "z2c/primitives/M3TContourOptimizer.h"

namespace tmcad {

class UniversalPoseEstimator {
public:
    UniversalPoseEstimator();
    ~UniversalPoseEstimator();

    bool initialize(const std::string& onnx_or_model_dir = "");
    bool isInitialized() const noexcept { return _initialized; }

    bool loadModelOnnx(const std::string& onnx_path);
    bool loadUniversalProfile(const std::string& profile_json_path);
    bool loadUniversalCadProfile(const std::string& profile_json_path) {
        return loadUniversalProfile(profile_json_path);
    }

    // Configure an in-memory CAD model & run descriptor-seeded 6DoF estimation (for testing & benchmarking)
    bool configureSyntheticCad(const std::string& model_name,
                               const std::vector<cv::Vec3f>& mesh_pts,
                               const std::vector<cv::Vec3f>& mesh_normals,
                               const std::vector<cv::Vec3f>& cad_centroids,
                               const std::vector<float>& cad_descriptors,
                               size_t desc_dim,
                               int symmetry_code = 0,
                               bool is_floor_standing = false);

    ObjectPose estimateFromDescriptors(const std::vector<cv::Vec3f>& obs_pts,
                                       const std::vector<float>& obs_desc,
                                       const cv::Mat& depth_z16,
                                       const CameraIntrinsics& intr,
                                       bool run_icp = true,
                                       const cv::Vec4d& floor_plane = cv::Vec4d(0.0, 0.0, 0.0, 0.0),
                                       bool has_floor = false) const;

    ObjectPose estimate(const cv::Mat& rgb,
                        const cv::Mat& depth_z16,
                        const CameraIntrinsics& intr,
                        const cv::Rect& roi_hint = cv::Rect());

    ObjectPose estimate(const cv::Mat& rgb,
                        const cv::Mat& depth_z16,
                        double depth_scale,
                        const CameraIntrinsics& intr,
                        const cv::Rect& roi_hint = cv::Rect()) {
        CameraIntrinsics intr_copy = intr;
        if (depth_scale > 0.0) intr_copy.depth_scale = depth_scale;
        return estimate(rgb, depth_z16, intr_copy, roi_hint);
    }

    ObjectPose estimateSnapshot(const cv::Mat& rgb,
                                const cv::Mat& depth_z16,
                                double depth_scale,
                                const CameraIntrinsics& intr,
                                const cv::Rect& roi_hint = cv::Rect()) {
        CameraIntrinsics intr_copy = intr;
        if (depth_scale > 0.0) intr_copy.depth_scale = depth_scale;
        return estimate(rgb, depth_z16, intr_copy, roi_hint);
    }

    void pollAndScheduleMeshRefinement(const cv::Mat& depth_z16,
                                       double depth_scale,
                                       const CameraIntrinsics& intr,
                                       ObjectPose& io_pose) {
        (void)depth_z16; (void)depth_scale; (void)intr; (void)io_pose;
    }

    std::vector<ObjectPose> estimateMultiObjects(const cv::Mat& rgb,
                                                 const cv::Mat& depth_z16,
                                                 const CameraIntrinsics& intr,
                                                 const cv::Rect& roi_hint = cv::Rect());

    void drawOverlay(cv::Mat& img,
                     const ObjectPose& pose,
                     const CameraIntrinsics& intr) const;

    void drawMultiOverlay(cv::Mat& img,
                          const std::vector<ObjectPose>& poses,
                          const CameraIntrinsics& intr) const;

    void transformPoseCameraFrame(ObjectPose& pose,
                                  const cv::Matx33d& target_from_source_R,
                                  const cv::Vec3d& target_from_source_t,
                                  const CameraIntrinsics& target_intr,
                                  int target_width,
                                  int target_height) const;

    bool isInTargetWorkspace(const cv::Vec3d& t) const;
    bool isCandidateRotationValid(const cv::Matx33d& R_candidate) const;

    void setMultiInstanceMode(bool enable, int max_instances = 4);
    bool multiInstanceMode() const noexcept { return _multi_instance_enabled; }

    void setTemporalTrackingEnabled(bool enable) noexcept {
        _tracker.setEnabled(enable);
        for (auto& slot : _multi_trackers) {
            slot.tracker.setEnabled(enable);
        }
    }
    bool temporalTrackingEnabled() const noexcept { return _tracker.isEnabled(); }
    void resetTemporalTrack() noexcept {
        _tracker.reset();
        _multi_trackers.clear();
        _multi_discovery_counter = 0;
        _global_search_cooldown = 0;
        _baseline_rmse_m = 0.0;
        _rmse_drift_streak = 0;
        _weak_recheck_cooldown = 0;
        _global_m3t.reset();
    }

    const std::string& modelName() const noexcept { return _model_name; }
    const std::string& loadedOnnxPath() const noexcept { return _loaded_onnx_path; }
    bool isFloorStanding() const noexcept { return _is_floor_standing; }
    int symmetryCode() const noexcept { return _symmetry_code; }
    double realBoundingDiagM() const noexcept { return _real_bounding_diag_m; }
    const cv::Vec3d& cadMin() const noexcept { return _cad_min; }
    const cv::Vec3d& cadMax() const noexcept { return _cad_max; }
    const std::vector<FeatureEdge3D>& cadFeatureEdges() const noexcept { return _cad_feature_edges; }
    const std::vector<cv::Vec3f>& cadSurfacePts() const noexcept { return _mesh_pts; }

    int lastValidDepthPts() const noexcept { return _last_valid_depth_pts; }
    bool lastFloorLocked() const noexcept { return _last_floor_locked; }
    double lastFloorPitchDeg() const noexcept { return _last_floor_pitch_deg; }
    bool lastSparseDepthFallback() const noexcept { return _last_sparse_depth_fallback; }
    double lastAiLatencyMs() const noexcept { return _last_ai_latency_ms; }
    double lastSolveLatencyMs() const noexcept { return _last_solve_latency_ms; }
    double lastTotalLatencyMs() const noexcept { return _last_total_latency_ms; }
    const std::vector<cv::Vec3f>& lastSegmentedPoints() const noexcept { return _last_segmented_points; }
    const cv::Mat& lastFgMask2D() const noexcept { return _last_fg_mask_2d; }
    float computeMaskSilhouetteIoU(const ObjectPose& pose,
                                   const cv::Mat& fg_mask_2d,
                                   const CameraIntrinsics& intr) const;

private:
    bool unpackBlackBoxOnnx();
    bool unpackBlackBoxOnnxMetadata();
    bool runInference(const std::vector<cv::Vec3f>& obs_pts, std::vector<float>& out_obs_desc) const;

    ObjectPose estimateSingleCluster(const std::vector<cv::Vec3f>& sampled_pts,
                                     const std::vector<cv::Vec3f>& dense_pts,
                                     const cv::Vec4d& floor_plane,
                                     bool floor_detected,
                                     double floor_pitch_deg,
                                     const cv::Mat& rgb,
                                     const CameraIntrinsics& intr,
                                     int img_w,
                                     int img_h,
                                     double* out_ai_ms = nullptr,
                                     const cv::Mat& depth_z16 = cv::Mat()) const;

    ObjectPose solveRansacKabsch(const std::vector<cv::Vec3f>& obs_pts,
                                 const std::vector<float>& obs_desc,
                                 const cv::Vec4d& floor_plane,
                                 bool has_floor) const;

    void refineMultiScaleMeshICP(const std::vector<cv::Vec3f>& scene_pts,
                                 ObjectPose& pose,
                                 const CameraIntrinsics& intr,
                                 const cv::Mat& depth_z16 = cv::Mat(),
                                 const cv::Vec4d* floor_plane = nullptr,
                                 bool has_floor = false) const;

    void runTranslationAndYawOnlyIcp(const std::vector<cv::Vec3f>& scene_pts,
                                     ObjectPose& pose,
                                     const cv::Vec4d& floor_plane,
                                     int max_iters = 6) const;

    void refinePoseUniversalCrease2D3D(ObjectPose& pose,
                                       const cv::Mat& rgb,
                                       const CameraIntrinsics& intr) const;

    bool rescorePoseUnclipped(ObjectPose& pose,
                              const std::vector<cv::Vec3f>& full_fg_pts,
                              const cv::Mat& depth_z16,
                              const CameraIntrinsics& intr,
                              int img_w,
                              int img_h,
                              bool strict_clutter_gate = false) const;

    cv::Rect2f projectCadBoundingBox(const cv::Matx33d& R,
                                     const cv::Vec3d& t,
                                     const CameraIntrinsics& intr,
                                     int img_w,
                                     int img_h,
                                     std::vector<cv::Point2f>* out_corners = nullptr) const;

    static cv::Vec3d rotationMatrixToEulerDeg(const cv::Matx33d& R, bool fold_c2_yaw = false);

private:
    PoseRefinerCallbacks makeTrackerCallbacks() const;
    double computePoseFreeSpaceViolation(const cv::Mat& depth_z16,
                                         const ObjectPose& pose,
                                         const CameraIntrinsics& intr) const;
    bool refineWeakAxisFull360(ObjectPose& pose,
                               const cv::Vec3d& weak_axis_cam,
                               const std::vector<cv::Vec3f>& scene_pts,
                               const cv::Mat& depth_z16,
                               const cv::Mat& fg_mask_2d,
                               const CameraIntrinsics& intr,
                               bool is_tracking = true,
                               double* out_lobe_after = nullptr) const;
    void detectSo2RotationalSymmetry();
    void applySo2SpinStabilization(cv::Matx33d& R, cv::Vec3d& t) const;
    void resolveColorSymmetryOrientation(ObjectPose& pose,
                                         const cv::Mat& rgb,
                                         const cv::Mat& depth_z16,
                                         const CameraIntrinsics& intr) const;

    std::vector<ObjectPose> proposeDepthHoleSeeds(const cv::Mat& rgb,
                                                  const cv::Mat& depth_z16,
                                                  const CameraIntrinsics& intr,
                                                  const cv::Vec4d& floor_plane,
                                                  bool has_floor,
                                                  const cv::Rect& roi_hint) const;
    Ort::Env _ort_env;
    Ort::MemoryInfo _ort_mem_info;
    std::unique_ptr<Ort::Session> _ort_session;
    bool _ort_loaded{false};
    bool _initialized{false};

    std::string _model_name{"GENERIC_CAD"};
    std::string _loaded_onnx_path;
    std::string _topology_type{"COMPLEX_SOLID"};
    bool _is_floor_standing{false};
    bool _enable_2d_frame_anchor{false};
    bool _meta_unpacked{false};
    bool _multi_instance_enabled{true};
    int _max_instances{4};
    int _symmetry_code{0};
    bool _is_so2_rot_symmetric{false};
    int _so2_sym_axis{2};
    cv::Vec3d _cad_body_pivot{0.0, 0.0, 0.0};
    std::vector<size_t> _protrusion_indices;
    cv::Vec3d _cad_protrusion_center{0.0, 0.0, 0.0};
    double _cad_body_radius_m{0.04};

    TemporalPoseTracker _tracker;
    struct MultiTrackSlot {
        int slot_id{0};
        TemporalPoseTracker tracker;
        int miss_frames{0};
    };
    std::vector<MultiTrackSlot> _multi_trackers;
    int _next_multi_slot_id{1};
    int _multi_discovery_counter{0};
    std::vector<cv::Matx33d> _tracker_symmetry_matrices;

    int _last_valid_depth_pts{0};
    bool _last_floor_locked{false};
    double _last_floor_pitch_deg{0.0};
    bool _last_sparse_depth_fallback{false};
    double _last_ai_latency_ms{0.0};
    double _last_solve_latency_ms{0.0};
    double _last_total_latency_ms{0.0};
    std::vector<cv::Vec3f> _last_segmented_points;
    cv::Mat _last_fg_mask_2d;

    size_t _num_obs_points{1024};
    size_t _num_cad_samples{0};
    size_t _desc_dim{128};

    double _real_bounding_diag_m{1.0};
    cv::Vec3d _cad_min{-0.220, -0.415, -0.3385};
    cv::Vec3d _cad_max{ 0.220,  0.415,  0.1665};
    double _half_w{0.220};
    double _half_l{0.415};
    double _bot_z{-0.3385};
    double _top_z{ 0.1665};

    std::vector<float> _cad_descriptors;
    std::vector<cv::Vec3f> _cad_centroids;
    std::vector<cv::Vec3f> _mesh_pts;
    std::vector<cv::Vec3f> _mesh_normals;
    std::vector<cv::Vec3f> _mesh_colors_rgb;
    bool _has_surface_colors{false};
    std::vector<FeatureEdge3D> _cad_feature_edges;
    std::vector<cv::Vec3f> _cad_top_polygon;
    std::vector<cv::Vec3f> _cad_foot_centers;
    std::vector<cv::Matx33d> _symmetry_matrices;

    CADSceneSegmenter _scene_segmenter;
    CADMaskMatcher _mask_matcher;
    mutable z2c::M3TContourOptimizer _global_m3t;
    mutable int _global_search_cooldown{0};
    mutable double _baseline_rmse_m{0.0};
    mutable int _rmse_drift_streak{0};
    mutable int _weak_recheck_cooldown{0};
};

} // namespace tmcad
