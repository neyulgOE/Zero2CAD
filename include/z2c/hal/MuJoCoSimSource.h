#pragma once

#include "z2c/hal/ISensorSource.h"
#include <memory>
#include <string>

namespace z2c {

// Headless Offscreen 60-FPS MuJoCo Virtual RealSense Camera Source (Zero Open3D C++ Dependency!)
// Renders realistic studio lighting, worktable, optional occluder, and ground-truth 6DoF optical pose.
class MuJoCoSimSource final : public ISensorSource {
public:
    MuJoCoSimSource(int width = 848, int height = 480);
    ~MuJoCoSimSource() override;

    bool open() override;
    void close() override;
    bool isOpen() const override;
    CameraIntrinsics intrinsics() const override;
    bool grabFrame(RgbdFrame& out_frame) override;
    std::string deviceName() const override;

    bool hasGroundTruthPose() const override { return true; }
    void getGroundTruthPose(cv::Matx33d& out_R, cv::Vec3d& out_t) const override;

    // Load any CAD mesh (.ply / .stl / .obj); auto-normalizes units & computes Area-Weighted Centroid offset
    bool loadTargetMesh(const std::string& mesh_path, const std::string& tex_path = "");

    // Live interactive camera & object pose controls (no scene reload required!)
    void setCameraOrbitPose(double height_m, double distance_m, double azimuth_deg, double pan_x_m = 0.0);
    void getCameraOrbitPose(double& out_height_m, double& out_distance_m, double& out_azimuth_deg, double& out_pan_x_m) const;

    void setTargetRotationRpyDeg(double roll_deg, double pitch_deg, double yaw_deg);
    void setTargetOffsetXY(double x_m, double y_m);
    void setOcclusionPercent(double pct); // 0..100%

    bool isFloorStandingObject() const;
    std::string lastErrorMessage() const;

private:
    struct Impl;
    std::unique_ptr<Impl> _impl;
};

} // namespace z2c
