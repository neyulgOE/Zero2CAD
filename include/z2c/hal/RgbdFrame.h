#pragma once

#include "z2c/hal/CameraIntrinsics.h"
#include <cstdint>
#include <opencv2/core.hpp>
#include <vector>

namespace z2c {

struct ImuSample {
    uint64_t timestamp_ns = 0;
    bool is_accel = true; // true = accelerometer (m/s^2), false = gyroscope (rad/s)
    cv::Vec3d data{0.0, 0.0, 0.0};
};

struct RgbdFrame {
    cv::Mat depth_z16; // CV_16UC1 aligned to RGB
    cv::Mat rgb;       // CV_8UC3 (BGR8 convention across OpenCV pipeline)
    CameraIntrinsics intrinsics;

    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t color_stride_bytes = 0;
    uint32_t depth_stride_bytes = 0;

    double depth_scale = 0.001;
    double rgb_timestamp_ms = 0.0;
    double depth_timestamp_ms = 0.0;

    std::vector<ImuSample> imu_samples;

    bool valid() const noexcept {
        return width > 0 &&
               height > 0 &&
               !depth_z16.empty() &&
               depth_z16.type() == CV_16UC1 &&
               depth_z16.cols == static_cast<int>(width) &&
               depth_z16.rows == static_cast<int>(height) &&
               (rgb.empty() ||
                (rgb.type() == CV_8UC3 &&
                 rgb.cols == depth_z16.cols &&
                 rgb.rows == depth_z16.rows)) &&
               (!intrinsics.valid() ||
                (intrinsics.width == depth_z16.cols &&
                 intrinsics.height == depth_z16.rows)) &&
               std::isfinite(depth_scale) &&
               depth_scale > 0.0;
    }
};

} // namespace z2c

using RgbdFrame = z2c::RgbdFrame;
