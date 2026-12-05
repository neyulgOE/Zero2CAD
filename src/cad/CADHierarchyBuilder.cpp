#include "z2c/cad/CADHierarchyBuilder.h"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <map>
#include <queue>
#include <unordered_map>

namespace fs = std::filesystem;

namespace z2c {

namespace {

std::string detectMeshSymmetry(const CanonicalMesh& mesh) {
    if (mesh.vertices.empty()) return "None";

    std::vector<cv::Vec3f> pts, nrms;
    mesh.sampleSurfacePoints(512, pts, nrms);
    if (pts.size() < 64) return "None";

    auto meanNearestDistAfterZRot = [&](double deg) -> double {
        const double rad = deg * 3.14159265358979323846 / 180.0;
        const double c = std::cos(rad);
        const double s = std::sin(rad);
        double sum = 0.0;
        for (const auto& p : pts) {
            const float rx = static_cast<float>(c * p[0] - s * p[1]);
            const float ry = static_cast<float>(s * p[0] + c * p[1]);
            const float rz = p[2];
            float best_d2 = 1e9f;
            for (const auto& q : pts) {
                const float dx = rx - q[0];
                const float dy = ry - q[1];
                const float dz = rz - q[2];
                const float d2 = dx * dx + dy * dy + dz * dz;
                if (d2 < best_d2) best_d2 = d2;
            }
            sum += std::sqrt(best_d2);
        }
        return sum / static_cast<double>(pts.size());
    };

    const double tol = std::max(0.002, 0.025 * mesh.bounding_diag_m);
    const double d37 = meanNearestDistAfterZRot(37.0);
    const double d90 = meanNearestDistAfterZRot(90.0);
    const double d180 = meanNearestDistAfterZRot(180.0);

    if (d37 <= tol && d90 <= tol && d180 <= tol) return "Continuous_Z";
    if (d90 <= tol && d180 <= tol) return "Discrete_C4_Z";
    if (d180 <= tol) return "Discrete_C2_Z";
    return "None";
}

} // namespace

CADHierarchyBuilder::Result CADHierarchyBuilder::build(const CanonicalMesh& mesh,
                                                       double dihedral_region_deg,
                                                       int patch_k) {
    Result res;
    const int M = static_cast<int>(mesh.triangles.size());
    if (M <= 0 || mesh.vertices.empty()) return res;

    const int K = std::max(4, patch_k);
    res.triangles.resize(M);

    // Tier 1: 13D Triangle Primitives
    for (int i = 0; i < M; ++i) {
        const auto& tri = mesh.triangles[i];
        const cv::Vec3d& v0 = mesh.vertices[tri[0]];
        const cv::Vec3d& v1 = mesh.vertices[tri[1]];
        const cv::Vec3d& v2 = mesh.vertices[tri[2]];

        const cv::Vec3d e0 = v1 - v0;
        const cv::Vec3d e1 = v2 - v1;
        const cv::Vec3d e2 = v0 - v2;
        const double l0 = std::max(1e-9, cv::norm(e0));
        const double l1 = std::max(1e-9, cv::norm(e1));
        const double l2 = std::max(1e-9, cv::norm(e2));

        cv::Vec3d fn = e0.cross(v2 - v0);
        const double fn_len = cv::norm(fn);
        const double area = 0.5 * fn_len;
        const cv::Vec3d normal = (fn_len > 1e-12) ? (fn * (1.0 / fn_len)) : cv::Vec3d(0.0, 0.0, 1.0);

        const double a0 = std::acos(std::clamp((-e2).dot(e0) / (l2 * l0), -1.0, 1.0));
        const double a1 = std::acos(std::clamp((-e0).dot(e1) / (l0 * l1), -1.0, 1.0));
        const double a2 = std::max(0.0, 3.14159265358979323846 - a0 - a1);

        auto& tp = res.triangles[i];
        tp.id = i;
        tp.v_idx = tri;
        tp.centroid = (v0 + v1 + v2) * (1.0 / 3.0);
        tp.normal = normal;
        tp.area = area;
        tp.edge_lengths = cv::Vec3d(l0, l1, l2);
        tp.angles_rad = cv::Vec3d(a0, a1, a2);
    }

    // Tier 2: Triangle Adjacency Graph via shared undirected edges
    std::map<std::pair<int, int>, std::vector<int>> edge_to_tris;
    for (int i = 0; i < M; ++i) {
        const auto& t = mesh.triangles[i];
        const int vs[3] = {t[0], t[1], t[2]};
        for (int e = 0; e < 3; ++e) {
            int a = vs[e], b = vs[(e + 1) % 3];
            if (a > b) std::swap(a, b);
            edge_to_tris[{a, b}].push_back(i);
        }
    }

    std::vector<std::vector<int>> tri_adj(M);
    int num_edges = 0;
    for (const auto& kv : edge_to_tris) {
        const auto& ts = kv.second;
        for (size_t a = 0; a < ts.size(); ++a) {
            for (size_t b = a + 1; b < ts.size(); ++b) {
                tri_adj[ts[a]].push_back(ts[b]);
                tri_adj[ts[b]].push_back(ts[a]);
                ++num_edges;
            }
        }
    }

    // Tier 3: Topological BFS K-ring Patches (O(M * K))
    res.patch_indices.assign(static_cast<size_t>(M) * K, 0);
    res.patch_hops.assign(static_cast<size_t>(M) * K, 0);
    std::vector<int> visited_stamp(M, -1);

    for (int seed = 0; seed < M; ++seed) {
        std::queue<std::pair<int, int>> q;
        q.push({seed, 0});
        visited_stamp[seed] = seed;
        int count = 0;

        while (!q.empty() && count < K) {
            const auto [u, hop] = q.front();
            q.pop();
            res.patch_indices[static_cast<size_t>(seed) * K + count] = u;
            res.patch_hops[static_cast<size_t>(seed) * K + count] = hop;
            ++count;

            for (int nb : tri_adj[u]) {
                if (visited_stamp[nb] != seed) {
                    visited_stamp[nb] = seed;
                    q.push({nb, hop + 1});
                }
            }
        }
        while (count < K) {
            res.patch_indices[static_cast<size_t>(seed) * K + count] = seed;
            res.patch_hops[static_cast<size_t>(seed) * K + count] = 0;
            ++count;
        }
    }

    // Tier 4: Dihedral Homogeneous Surface Region Segmentation
    const double cos_thresh = std::cos(dihedral_region_deg * 3.14159265358979323846 / 180.0);
    res.region_ids.assign(M, -1);
    int num_regions = 0;

    for (int i = 0; i < M; ++i) {
        if (res.region_ids[i] != -1) continue;
        std::queue<int> q;
        q.push(i);
        res.region_ids[i] = num_regions;
        res.triangles[i].region_id = num_regions;

        while (!q.empty()) {
            const int u = q.front();
            q.pop();
            for (int nb : tri_adj[u]) {
                if (res.region_ids[nb] != -1) continue;
                if (res.triangles[u].normal.dot(res.triangles[nb].normal) >= cos_thresh) {
                    res.region_ids[nb] = num_regions;
                    res.triangles[nb].region_id = num_regions;
                    q.push(nb);
                }
            }
        }
        ++num_regions;
    }

    res.summary.cad_name = mesh.name;
    res.summary.num_triangles = M;
    res.summary.num_edges = num_edges;
    res.summary.num_regions = num_regions;
    res.summary.patch_k = K;
    res.summary.bounding_diag_m = mesh.bounding_diag_m;
    res.summary.is_floor_standing = (mesh.bounding_diag_m >= 0.55);
    res.summary.symmetry_type = detectMeshSymmetry(mesh);
    res.valid = true;
    return res;
}

bool CADHierarchyBuilder::exportCanonicalBundle(const CanonicalMesh& raw_or_clean_mesh,
                                                const std::string& out_dir,
                                                const std::string& cad_name,
                                                CADHierarchySummary* out_summary) {
    if (raw_or_clean_mesh.empty()) return false;
    fs::create_directories(out_dir);

    CanonicalMesh canon = raw_or_clean_mesh;
    canon.name = cad_name;
    canon.normalizeToCanonicalMetric(true, -1.0);

    const std::string ply_path = (fs::path(out_dir) / (cad_name + "_mesh.ply")).string();
    if (!canon.saveBinaryPly(ply_path)) return false;

    const auto hier = build(canon, 15.0, 32);
    if (!hier.valid) return false;

    // Export <cad_name>_symmetry.json
    const std::string sym_path = (fs::path(out_dir) / (cad_name + "_symmetry.json")).string();
    {
        std::ofstream sj(sym_path);
        const bool is_sym = (hier.summary.symmetry_type != "None");
        sj << "{\n"
           << "  \"cadName\": \"" << cad_name << "\",\n"
           << "  \"isSymmetric\": " << (is_sym ? "true" : "false") << ",\n"
           << "  \"symmetryType\": \"" << hier.summary.symmetry_type << "\"\n"
           << "}\n";
    }

    // Export <cad_name>_profile.json (scale-adaptive Universal profile)
    const std::string prof_path = (fs::path(out_dir) / (cad_name + "_profile.json")).string();
    {
        const cv::Vec3d ext = canon.bbox_max - canon.bbox_min;
        std::ofstream pj(prof_path);
        pj << std::fixed << std::setprecision(6)
           << "{\n"
           << "  \"cadName\": \"" << cad_name << "\",\n"
           << "  \"realBoundingDiag\": " << canon.bounding_diag_m << ",\n"
           << "  \"lengthM\": " << ext[1] << ",\n"
           << "  \"widthM\": " << ext[0] << ",\n"
           << "  \"heightM\": " << ext[2] << ",\n"
           << "  \"floorStanding\": " << (hier.summary.is_floor_standing ? "true" : "false") << ",\n"
           << "  \"symmetryType\": \"" << hier.summary.symmetry_type << "\",\n"
           << "  \"numTriangles\": " << hier.summary.num_triangles << ",\n"
           << "  \"numRegions\": " << hier.summary.num_regions << "\n"
           << "}\n";
    }

    if (out_summary) *out_summary = hier.summary;
    return true;
}

} // namespace z2c
