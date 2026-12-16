#pragma once

#include "z2c/hal/CameraIntrinsics.h"
#include "z2c/hal/CanonicalMesh.h"
#include <opencv2/core.hpp>
#include <cstdint>
#include <vector>

namespace z2c {

// Flat Object-Centric Narrow-Band TSDF Volume (128^3 = 18.9 MB / 18.0 MiB RAM at 9 bytes/voxel: 8B TSDF + 1B carve counter, 0 GB VRAM!).
// Tracks an 8-bit viewing-octant mask per voxel to report real-time 6-face angular coverage (0..100%)
// and colorize under-scanned regions during In-Hand 360° Live Scanning.
class ObjectTsdfVolume {
public:
    struct Voxel {
        int16_t tsdf = 32767;   // Fixed-point [-1.0, +1.0] * 32767
        uint16_t weight = 0;    // Clamped integration weight
        uint8_t r = 180;
        uint8_t g = 190;
        uint8_t b = 200;
        uint8_t octant_mask = 0; // Bit k=0..7 set when observed from octant k in object space
    };
    static_assert(sizeof(Voxel) == 8, "Voxel must remain tightly packed to 8 bytes");

    ObjectTsdfVolume(int resolution = 128, double voxel_size_m = 0.002);

    void reset(int resolution = 128, double voxel_size_m = 0.002);

    int resolution() const noexcept { return _res; }
    double voxelSizeM() const noexcept { return _voxel_size_m; }
    double volumeExtentM() const noexcept { return _res * _voxel_size_m; }
    size_t memoryBytes() const noexcept {
        return _voxels.size() * sizeof(Voxel) + _carve_counts.size() * sizeof(uint8_t);
    }

    // Integrates a masked RGB-D observation given T_cam_from_obj = (R, t) in ~1.2 ms on multi-core CPU.
    int integrateFrame(const cv::Mat& bgr,
                       const cv::Mat& depth_z16,
                       const cv::Mat& fg_mask_u8,
                       const CameraIntrinsics& intr,
                       const cv::Matx33d& R_cam_from_obj,
                       const cv::Vec3d& t_cam_from_obj);

    // Carves away ghost voxels projecting outside dilated 2D foreground silhouette
    int carveVisualHull(const cv::Mat& fg_mask_u8,
                        const CameraIntrinsics& intr,
                        const cv::Matx33d& R_cam_from_obj,
                        const cv::Vec3d& t_cam_from_obj,
                        int bg_margin_px = 3,
                        int min_out_views = 1);

    // Extracts triangle surface via Marching Cubes / Surface Nets.
    // If color_by_coverage=true, colors multi-angle verified regions emerald green and single-view areas amber.
    CanonicalMesh extractMesh(bool color_by_coverage = false, uint16_t min_weight = 2) const;

    // Extracts dynamic 3D Oriented/Axis-Aligned Bounding Box in object frame + surface point cloud for ICP
    bool extractSurfaceCloud(std::vector<cv::Vec3f>& out_pts,
                             std::vector<cv::Vec3f>& out_normals,
                             cv::Vec3d* out_min = nullptr,
                             cv::Vec3d* out_max = nullptr,
                             uint16_t min_weight = 2) const;

    // Fraction of 8 3D viewing octants satisfactorily observed across surface voxels [0.0 .. 1.0]
    float computeAngularCoverageRatio() const noexcept;
    uint8_t observedOctantMask() const noexcept { return _global_octant_mask; }

private:
    inline size_t idx(int x, int y, int z) const noexcept {
        return (static_cast<size_t>(z) * _res + static_cast<size_t>(y)) * _res + static_cast<size_t>(x);
    }
    inline cv::Vec3d voxelCenterObj(int x, int y, int z) const noexcept {
        return cv::Vec3d((x + 0.5) * _voxel_size_m - _half_extent_m,
                         (y + 0.5) * _voxel_size_m - _half_extent_m,
                         (z + 0.5) * _voxel_size_m - _half_extent_m);
    }

    int _res = 128;
    double _voxel_size_m = 0.002;
    double _half_extent_m = 0.128;
    double _trunc_dist_m = 0.008;
    uint8_t _global_octant_mask = 0;
    int _act_min_x = 128, _act_min_y = 128, _act_min_z = 128;
    int _act_max_x = -1,  _act_max_y = -1,  _act_max_z = -1;
    std::vector<Voxel> _voxels;
    std::vector<uint8_t> _carve_counts;
};

} // namespace z2c
