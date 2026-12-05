#pragma once

#include "z2c/hal/CanonicalMesh.h"
#include <opencv2/core.hpp>
#include <string>
#include <vector>

namespace z2c {

struct TrianglePrimitive13D {
    int id = 0;
    cv::Vec3i v_idx{0, 0, 0};
    cv::Vec3d centroid{0.0, 0.0, 0.0};
    cv::Vec3d normal{0.0, 0.0, 1.0};
    double area = 0.0;
    cv::Vec3d edge_lengths{0.0, 0.0, 0.0};
    cv::Vec3d angles_rad{0.0, 0.0, 0.0};
    int region_id = -1;
};

struct CADHierarchySummary {
    std::string cad_name;
    int num_triangles = 0;
    int num_edges = 0;
    int num_regions = 0;
    int patch_k = 32;
    std::string symmetry_type = "None"; // None, Discrete_C2_Z, Discrete_C4_Z, Continuous_Z
    double bounding_diag_m = 0.0;
    bool is_floor_standing = false;
};

// Pure C++17 4-Tier Canonical CAD Hierarchy Builder (zero Open3D C++ dependency).
// Compiles any CanonicalMesh (industrial STL/OBJ/PLY or crystallized scan) into canonical assets.
class CADHierarchyBuilder {
public:
    struct Result {
        bool valid = false;
        CADHierarchySummary summary;
        std::vector<TrianglePrimitive13D> triangles;
        std::vector<int> patch_indices; // M * K
        std::vector<int> patch_hops;    // M * K
        std::vector<int> region_ids;    // M
    };

    static Result build(const CanonicalMesh& canonical_mesh,
                        double dihedral_region_deg = 15.0,
                        int patch_k = 32);

    // Exports <out_dir>/<cad_name>_mesh.ply, <cad_name>_symmetry.json, and <cad_name>_profile.json
    static bool exportCanonicalBundle(const CanonicalMesh& raw_or_clean_mesh,
                                      const std::string& out_dir,
                                      const std::string& cad_name,
                                      CADHierarchySummary* out_summary = nullptr);
};

} // namespace z2c
