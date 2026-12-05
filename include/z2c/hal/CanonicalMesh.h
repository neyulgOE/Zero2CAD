#pragma once

#include <cstdint>
#include <opencv2/core.hpp>
#include <string>
#include <vector>

namespace z2c {

// Pure C++17 triangle mesh container (replaces 331MB Open3D C++ dependency in runtime & Studio).
// Supports ASCII/Binary PLY, Wavefront OBJ, and ASCII/Binary STL with Area-Weighted Surface Centroid normalization.
struct CanonicalMesh {
    std::vector<cv::Vec3d> vertices;
    std::vector<cv::Vec3d> vertex_normals;
    std::vector<cv::Vec3b> vertex_colors; // RGB
    std::vector<cv::Vec3i> triangles;
    std::vector<cv::Vec3d> triangle_normals;

    std::string name{"GENERIC_CAD"};
    double source_unit_scale = 1.0; // e.g., 0.001 if raw file was authored in mm
    double bounding_diag_m = 0.0;
    cv::Vec3d bbox_min{0.0, 0.0, 0.0};
    cv::Vec3d bbox_max{0.0, 0.0, 0.0};

    bool empty() const noexcept { return vertices.empty() || triangles.empty(); }
    size_t vertexCount() const noexcept { return vertices.size(); }
    size_t triangleCount() const noexcept { return triangles.size(); }

    void clear();
    void computeNormals();
    void updateBounds();

    // Area-Weighted Surface Centroid (invariant to non-uniform CAD vs Marching Cubes tessellation)
    cv::Vec3d computeAreaWeightedCentroid() const;

    // Translates mesh so Area-Weighted Surface Centroid sits strictly at (0, 0, 0) and scales to meters.
    void normalizeToCanonicalMetric(bool auto_detect_mm = true, double explicit_scale = -1.0);

    // Topological cleanup: keeps largest connected component & removes degenerate triangles
    int keepLargestConnectedComponent();

    // Uniform surface point + normal sampling (deterministic area-weighted stratified sampling)
    void sampleSurfacePoints(size_t target_count,
                             std::vector<cv::Vec3f>& out_pts,
                             std::vector<cv::Vec3f>& out_normals) const;

    // File I/O (PLY binary/ascii, OBJ, STL binary/ascii)
    bool loadFromFile(const std::string& path);
    bool saveBinaryPly(const std::string& path) const;
    bool saveObj(const std::string& path) const;
    bool saveBinaryStl(const std::string& path, size_t max_triangles = 0) const;

    // Apply rigid rotation (Euler RPY deg) + optional re-centering
    void applyEulerRotationDeg(double roll_deg, double pitch_deg, double yaw_deg, bool recenter = true);

    static double detectUnitScaleFromSidecar(const std::string& mesh_path);
};

} // namespace z2c
