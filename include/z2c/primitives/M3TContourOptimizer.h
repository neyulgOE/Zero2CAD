#pragma once

#include "z2c/hal/CameraIntrinsics.h"
#include "z2c/primitives/Schur6D.h"
#include <opencv2/core.hpp>
#include <cstdint>
#include <vector>

namespace z2c {

struct ContourLinearSystem6D {
    cv::Matx<double, 6, 6> H = cv::Matx<double, 6, 6>::zeros();
    cv::Vec<double, 6> b = cv::Vec<double, 6>::all(0.0);
    int valid_lines = 0;
    double mean_abs_residual_px = 0.0;
};

// DLR M3T / SRT3D-inspired 2D Region Contour Correspondence Line Optimizer (< 1.5 ms CPU).
// Projects 3D object points onto 2D, extracts outer silhouette contour normals, evaluates local
// foreground/background color posterior transitions along 1D normal segments, and returns a 6x6
// Gauss-Newton system directly compatible with Schur 6DoF ICP!
class M3TContourOptimizer {
public:
    M3TContourOptimizer() = default;

    // Build / update 16x32x32 RGB color posterior LUT from foreground mask vs surrounding ring
    void updateAppearanceModel(const cv::Mat& bgr, const cv::Mat& fg_mask_u8);
    bool hasAppearanceModel() const noexcept { return _model_ready; }
    void reset() noexcept { _model_ready = false; }

    // Linearize 1 iteration of 2D region contour energy around (R, t) with pivot c_w = R*c_obj + t
    ContourLinearSystem6D computeSystem(const cv::Mat& bgr,
                                        const std::vector<cv::Vec3f>& surface_pts_obj,
                                        const cv::Matx33d& R,
                                        const cv::Vec3d& t,
                                        const cv::Vec3d& pivot_cam,
                                        const CameraIntrinsics& intr,
                                        int line_half_len_px = 10,
                                        int max_contour_lines = 140) const;

    // Standalone 2D contour pose refinement on SE(3) (useful when Depth is 100% missing/transparent)
    int refinePoseContourOnly(const cv::Mat& bgr,
                              const std::vector<cv::Vec3f>& surface_pts_obj,
                              cv::Matx33d& io_R,
                              cv::Vec3d& io_t,
                              const CameraIntrinsics& intr,
                              int iterations = 4) const;

    inline float lookupFgProb(const cv::Vec3b& px) const noexcept {
        if (!_model_ready) return 0.5f;
        const int b = px[0] >> 3; // 0..31
        const int g = px[1] >> 3; // 0..31
        const int r = px[2] >> 4; // 0..15
        return _fg_prob_lut[(r << 10) | (g << 5) | b];
    }

private:

    std::vector<float> _fg_prob_lut; // 16 * 32 * 32 = 16,384 floats (64 KB L1/L2 cache-resident!)
    bool _model_ready = false;
};

} // namespace z2c
