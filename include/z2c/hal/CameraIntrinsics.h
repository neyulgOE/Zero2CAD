#pragma once

#include <cmath>

namespace z2c {

// Unified camera intrinsics & quadratic active-stereo depth bias compensation (Intel RealSense D400 series).
struct CameraIntrinsics {
    int width = 0;
    int height = 0;
    double fx = 0.0;
    double fy = 0.0;
    double cx = 0.0;
    double cy = 0.0;
    double ppx = 0.0;
    double ppy = 0.0;
    double depth_scale = 0.001; // meters per depth unit (0.001 => 1 unit = 1 mm)

    // Optional quadratic metric calibration: z_corr = z + bias_c2 * z^2 + bias_c1 * z
    double bias_c1 = 0.0;
    double bias_c2 = 0.0;

    // Mechanical housing offset from Left IR optical center to camera front glass centerline (D435 = +17.5mm X)
    double glass_offset_x_m = 0.0175;
    double glass_offset_y_m = 0.0;
    double glass_offset_z_m = 0.0;

    CameraIntrinsics() = default;
    CameraIntrinsics(int w, int h, double fx_, double fy_, double cx_, double cy_, double depth_scale_ = 0.001)
        : width(w), height(h), fx(fx_), fy(fy_), cx(cx_), cy(cy_), ppx(cx_), ppy(cy_), depth_scale(depth_scale_) {}

    bool valid() const noexcept {
        return width > 0 && height > 0 &&
               std::isfinite(fx) && std::isfinite(fy) &&
               fx > 0.0 && fy > 0.0 &&
               std::isfinite(cx) && std::isfinite(cy) &&
               std::isfinite(ppx) && std::isfinite(ppy) &&
               std::isfinite(depth_scale) && depth_scale > 0.0;
    }

    double principalX() const noexcept {
        return (cx > 0.0) ? cx : ppx;
    }

    double principalY() const noexcept {
        return (cy > 0.0) ? cy : ppy;
    }

    double compensateDepthM(double raw_z_m) const noexcept {
        if (raw_z_m <= 0.0 || !std::isfinite(raw_z_m)) return 0.0;
        return raw_z_m + bias_c2 * raw_z_m * raw_z_m + bias_c1 * raw_z_m;
    }

    CameraIntrinsics scaledTo(int target_w, int target_h) const noexcept {
        CameraIntrinsics out = *this;
        if (target_w <= 0 || target_h <= 0) return out;
        if (width > 0 && height > 0 && (width != target_w || height != target_h)) {
            const double sx = static_cast<double>(target_w) / static_cast<double>(width);
            const double sy = static_cast<double>(target_h) / static_cast<double>(height);
            out.fx *= sx;
            out.fy *= sy;
            out.cx *= sx;
            out.cy *= sy;
            out.ppx *= sx;
            out.ppy *= sy;
        }
        out.width = target_w;
        out.height = target_h;
        return out;
    }
};

} // namespace z2c

// Backward-compatible global alias for legacy TMCAD modules
using CameraIntrinsics = z2c::CameraIntrinsics;
