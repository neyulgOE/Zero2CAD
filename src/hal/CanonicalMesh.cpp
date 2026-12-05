#include "z2c/hal/CanonicalMesh.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <numeric>
#include <queue>
#include <sstream>
#include <unordered_map>

namespace fs = std::filesystem;

namespace z2c {

void CanonicalMesh::clear() {
    vertices.clear();
    vertex_normals.clear();
    vertex_colors.clear();
    triangles.clear();
    triangle_normals.clear();
    bounding_diag_m = 0.0;
    bbox_min = cv::Vec3d(0.0, 0.0, 0.0);
    bbox_max = cv::Vec3d(0.0, 0.0, 0.0);
}

void CanonicalMesh::updateBounds() {
    if (vertices.empty()) {
        bbox_min = bbox_max = cv::Vec3d(0.0, 0.0, 0.0);
        bounding_diag_m = 0.0;
        return;
    }
    cv::Vec3d mn = vertices[0];
    cv::Vec3d mx = vertices[0];
    for (const auto& v : vertices) {
        for (int k = 0; k < 3; ++k) {
            mn[k] = std::min(mn[k], v[k]);
            mx[k] = std::max(mx[k], v[k]);
        }
    }
    bbox_min = mn;
    bbox_max = mx;
    bounding_diag_m = cv::norm(mx - mn);
}

void CanonicalMesh::computeNormals() {
    triangle_normals.assign(triangles.size(), cv::Vec3d(0.0, 0.0, 1.0));
    vertex_normals.assign(vertices.size(), cv::Vec3d(0.0, 0.0, 0.0));

    for (size_t ti = 0; ti < triangles.size(); ++ti) {
        const auto& t = triangles[ti];
        if (t[0] < 0 || t[1] < 0 || t[2] < 0 ||
            static_cast<size_t>(t[0]) >= vertices.size() ||
            static_cast<size_t>(t[1]) >= vertices.size() ||
            static_cast<size_t>(t[2]) >= vertices.size()) {
            continue;
        }
        const cv::Vec3d& v0 = vertices[t[0]];
        const cv::Vec3d& v1 = vertices[t[1]];
        const cv::Vec3d& v2 = vertices[t[2]];
        cv::Vec3d fn = (v1 - v0).cross(v2 - v0);
        const double len = cv::norm(fn);
        if (len > 1e-12) {
            vertex_normals[t[0]] += fn;
            vertex_normals[t[1]] += fn;
            vertex_normals[t[2]] += fn;
            triangle_normals[ti] = fn * (1.0 / len);
        }
    }

    for (auto& vn : vertex_normals) {
        const double len = cv::norm(vn);
        vn = (len > 1e-12) ? (vn * (1.0 / len)) : cv::Vec3d(0.0, 0.0, 1.0);
    }
}

cv::Vec3d CanonicalMesh::computeAreaWeightedCentroid() const {
    if (vertices.empty()) return cv::Vec3d(0.0, 0.0, 0.0);
    cv::Vec3d accum(0.0, 0.0, 0.0);
    double total_area = 0.0;

    for (const auto& t : triangles) {
        if (t[0] < 0 || t[1] < 0 || t[2] < 0 ||
            static_cast<size_t>(t[0]) >= vertices.size() ||
            static_cast<size_t>(t[1]) >= vertices.size() ||
            static_cast<size_t>(t[2]) >= vertices.size()) {
            continue;
        }
        const cv::Vec3d& v0 = vertices[t[0]];
        const cv::Vec3d& v1 = vertices[t[1]];
        const cv::Vec3d& v2 = vertices[t[2]];
        const double area = 0.5 * cv::norm((v1 - v0).cross(v2 - v0));
        if (std::isfinite(area) && area > 1e-14) {
            accum += area * ((v0 + v1 + v2) * (1.0 / 3.0));
            total_area += area;
        }
    }

    if (total_area > 1e-14) {
        return accum * (1.0 / total_area);
    }

    cv::Vec3d sum(0.0, 0.0, 0.0);
    for (const auto& v : vertices) sum += v;
    return sum * (1.0 / static_cast<double>(vertices.size()));
}

double CanonicalMesh::detectUnitScaleFromSidecar(const std::string& mesh_path) {
    const fs::path p(mesh_path);
    const fs::path dir = p.parent_path();
    const std::string stem = p.stem().string();
    const std::vector<fs::path> cands = {
        fs::path(mesh_path + ".unit"),
        dir / (stem + ".unit"),
        dir / (stem + ".ply.unit"),
        dir / (stem + ".stl.unit"),
        dir / (stem + ".obj.unit")
    };

    for (const auto& c : cands) {
        std::ifstream in(c);
        if (in.is_open()) {
            std::string tok;
            in >> tok;
            std::transform(tok.begin(), tok.end(), tok.begin(),
                           [](unsigned char ch) { return static_cast<char>(std::tolower(ch)); });
            if (tok == "m" || tok == "meter" || tok == "meters") return 1.0;
            if (tok == "cm" || tok == "centimeter" || tok == "centimeters") return 0.01;
            if (tok == "mm" || tok == "millimeter" || tok == "millimeters") return 0.001;
            if (tok == "in" || tok == "inch" || tok == "inches") return 0.0254;
        }
    }
    return -1.0;
}

void CanonicalMesh::normalizeToCanonicalMetric(bool auto_detect_mm, double explicit_scale) {
    if (vertices.empty()) return;
    updateBounds();

    double scale = explicit_scale;
    if (scale <= 0.0) {
        if (auto_detect_mm && bounding_diag_m > 10.0) {
            scale = 0.001; // Authored in millimeters
        } else {
            scale = 1.0;
        }
    }
    source_unit_scale = scale;

    if (std::abs(scale - 1.0) > 1e-12) {
        for (auto& v : vertices) v *= scale;
    }

    const cv::Vec3d c_surf = computeAreaWeightedCentroid();
    for (auto& v : vertices) v -= c_surf;

    updateBounds();
    computeNormals();
}

int CanonicalMesh::keepLargestConnectedComponent() {
    if (triangles.empty() || vertices.empty()) return 0;
    const size_t nv = vertices.size();
    std::vector<std::vector<int>> adj(nv);
    std::vector<uint8_t> used_vert(nv, 0);

    for (const auto& t : triangles) {
        int a = t[0], b = t[1], c = t[2];
        if (a < 0 || b < 0 || c < 0 ||
            static_cast<size_t>(a) >= nv || static_cast<size_t>(b) >= nv || static_cast<size_t>(c) >= nv) {
            continue;
        }
        used_vert[a] = used_vert[b] = used_vert[c] = 1;
        adj[a].push_back(b); adj[a].push_back(c);
        adj[b].push_back(a); adj[b].push_back(c);
        adj[c].push_back(a); adj[c].push_back(b);
    }

    std::vector<int> comp(nv, -1);
    int num_comp = 0;
    int best_comp = 0;
    int best_sz = -1;

    for (size_t s = 0; s < nv; ++s) {
        if (!used_vert[s] || comp[s] != -1) continue;
        std::queue<int> q;
        q.push(static_cast<int>(s));
        comp[s] = num_comp;
        int sz = 0;
        while (!q.empty()) {
            const int u = q.front();
            q.pop();
            ++sz;
            for (int nb : adj[u]) {
                if (comp[nb] == -1) {
                    comp[nb] = num_comp;
                    q.push(nb);
                }
            }
        }
        if (sz > best_sz) {
            best_sz = sz;
            best_comp = num_comp;
        }
        ++num_comp;
    }

    if (num_comp <= 1) return 0;

    std::vector<int> remap(nv, -1);
    std::vector<cv::Vec3d> new_verts;
    std::vector<cv::Vec3b> new_cols;
    new_verts.reserve(best_sz);
    if (vertex_colors.size() == nv) new_cols.reserve(best_sz);

    for (size_t i = 0; i < nv; ++i) {
        if (comp[i] == best_comp) {
            remap[i] = static_cast<int>(new_verts.size());
            new_verts.push_back(vertices[i]);
            if (vertex_colors.size() == nv) new_cols.push_back(vertex_colors[i]);
        }
    }

    std::vector<cv::Vec3i> new_tris;
    new_tris.reserve(triangles.size());
    int removed = 0;
    for (const auto& t : triangles) {
        const int ra = (t[0] >= 0 && static_cast<size_t>(t[0]) < nv) ? remap[t[0]] : -1;
        const int rb = (t[1] >= 0 && static_cast<size_t>(t[1]) < nv) ? remap[t[1]] : -1;
        const int rc = (t[2] >= 0 && static_cast<size_t>(t[2]) < nv) ? remap[t[2]] : -1;
        if (ra >= 0 && rb >= 0 && rc >= 0 && ra != rb && rb != rc && rc != ra) {
            new_tris.emplace_back(ra, rb, rc);
        } else {
            ++removed;
        }
    }

    vertices = std::move(new_verts);
    vertex_colors = std::move(new_cols);
    triangles = std::move(new_tris);
    updateBounds();
    computeNormals();
    return removed;
}

void CanonicalMesh::sampleSurfacePoints(size_t target_count,
                                        std::vector<cv::Vec3f>& out_pts,
                                        std::vector<cv::Vec3f>& out_normals) const {
    out_pts.clear();
    out_normals.clear();
    if (triangles.empty() || vertices.empty() || target_count == 0) return;

    std::vector<double> cdf;
    cdf.reserve(triangles.size());
    double accum = 0.0;
    for (const auto& t : triangles) {
        const cv::Vec3d& v0 = vertices[t[0]];
        const cv::Vec3d& v1 = vertices[t[1]];
        const cv::Vec3d& v2 = vertices[t[2]];
        const double area = 0.5 * cv::norm((v1 - v0).cross(v2 - v0));
        accum += std::max(0.0, area);
        cdf.push_back(accum);
    }
    if (accum <= 1e-14) return;

    out_pts.reserve(target_count);
    out_normals.reserve(target_count);

    // Deterministic Halton/plastic-constant quasi-random sequence (zero variance across runs)
    const double g1 = 0.7548776662466927;
    const double g2 = 0.5698402909980532;
    for (size_t i = 0; i < target_count; ++i) {
        const double u_area = ((static_cast<double>(i) + 0.5) / static_cast<double>(target_count)) * accum;
        auto it = std::lower_bound(cdf.begin(), cdf.end(), u_area);
        const size_t ti = std::min(triangles.size() - 1, static_cast<size_t>(std::distance(cdf.begin(), it)));

        double r1 = std::fmod(0.5 + g1 * static_cast<double>(i + 1), 1.0);
        double r2 = std::fmod(0.5 + g2 * static_cast<double>(i + 1), 1.0);
        const double sr1 = std::sqrt(r1);
        const double w0 = 1.0 - sr1;
        const double w1 = sr1 * (1.0 - r2);
        const double w2 = sr1 * r2;

        const auto& t = triangles[ti];
        const cv::Vec3d p = w0 * vertices[t[0]] + w1 * vertices[t[1]] + w2 * vertices[t[2]];
        cv::Vec3d n(0.0, 0.0, 1.0);
        if (ti < triangle_normals.size()) {
            n = triangle_normals[ti];
        } else {
            cv::Vec3d fn = (vertices[t[1]] - vertices[t[0]]).cross(vertices[t[2]] - vertices[t[0]]);
            const double nl = cv::norm(fn);
            if (nl > 1e-12) n = fn * (1.0 / nl);
        }
        out_pts.emplace_back(static_cast<float>(p[0]), static_cast<float>(p[1]), static_cast<float>(p[2]));
        out_normals.emplace_back(static_cast<float>(n[0]), static_cast<float>(n[1]), static_cast<float>(n[2]));
    }
}

namespace {

std::string toLowerExt(const std::string& path) {
    std::string ext = fs::path(path).extension().string();
    std::transform(ext.begin(), ext.end(), ext.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return ext;
}

bool loadStlFile(const std::string& path, CanonicalMesh& mesh) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in.is_open()) return false;
    const std::streamsize file_size = in.tellg();
    if (file_size < 84) return false;
    in.seekg(80, std::ios::beg);
    uint32_t num_tris = 0;
    in.read(reinterpret_cast<char*>(&num_tris), 4);

    const std::streamsize expected_bin = 84 + static_cast<std::streamsize>(num_tris) * 50;
    struct VecHash {
        size_t operator()(const cv::Vec3f& v) const noexcept {
            uint32_t x, y, z;
            std::memcpy(&x, &v[0], 4);
            std::memcpy(&y, &v[1], 4);
            std::memcpy(&z, &v[2], 4);
            return (static_cast<size_t>(x) * 73856093u) ^
                   (static_cast<size_t>(y) * 19349663u) ^
                   (static_cast<size_t>(z) * 83492791u);
        }
    };
    struct VecEq {
        bool operator()(const cv::Vec3f& a, const cv::Vec3f& b) const noexcept {
            return a[0] == b[0] && a[1] == b[1] && a[2] == b[2];
        }
    };
    std::unordered_map<cv::Vec3f, int, VecHash, VecEq> vmap;

    auto getOrAddVert = [&](const cv::Vec3f& p) -> int {
        auto it = vmap.find(p);
        if (it != vmap.end()) return it->second;
        int idx = static_cast<int>(mesh.vertices.size());
        mesh.vertices.emplace_back(p[0], p[1], p[2]);
        vmap.emplace(p, idx);
        return idx;
    };

    if (file_size == expected_bin && num_tris > 0) {
        mesh.triangles.reserve(num_tris);
        for (uint32_t i = 0; i < num_tris; ++i) {
            float buf[12];
            uint16_t attr = 0;
            in.read(reinterpret_cast<char*>(buf), 48);
            in.read(reinterpret_cast<char*>(&attr), 2);
            int i0 = getOrAddVert(cv::Vec3f(buf[3], buf[4], buf[5]));
            int i1 = getOrAddVert(cv::Vec3f(buf[6], buf[7], buf[8]));
            int i2 = getOrAddVert(cv::Vec3f(buf[9], buf[10], buf[11]));
            if (i0 != i1 && i1 != i2 && i2 != i0) {
                mesh.triangles.emplace_back(i0, i1, i2);
            }
        }
        return !mesh.triangles.empty();
    }

    // ASCII STL fallback
    in.clear();
    in.seekg(0, std::ios::beg);
    std::string word;
    std::vector<int> tri_v;
    while (in >> word) {
        if (word == "vertex") {
            float x = 0, y = 0, z = 0;
            in >> x >> y >> z;
            tri_v.push_back(getOrAddVert(cv::Vec3f(x, y, z)));
            if (tri_v.size() == 3) {
                if (tri_v[0] != tri_v[1] && tri_v[1] != tri_v[2] && tri_v[2] != tri_v[0]) {
                    mesh.triangles.emplace_back(tri_v[0], tri_v[1], tri_v[2]);
                }
                tri_v.clear();
            }
        }
    }
    return !mesh.triangles.empty();
}

bool loadObjFile(const std::string& path, CanonicalMesh& mesh) {
    std::ifstream in(path);
    if (!in.is_open()) return false;
    std::string line;
    while (std::getline(in, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream ss(line);
        std::string tag;
        ss >> tag;
        if (tag == "v") {
            double x = 0, y = 0, z = 0;
            ss >> x >> y >> z;
            mesh.vertices.emplace_back(x, y, z);
            double r = -1, g = -1, b = -1;
            if (ss >> r >> g >> b) {
                if (r <= 1.0 && g <= 1.0 && b <= 1.0) {
                    mesh.vertex_colors.emplace_back(
                        static_cast<uint8_t>(std::clamp(r * 255.0, 0.0, 255.0)),
                        static_cast<uint8_t>(std::clamp(g * 255.0, 0.0, 255.0)),
                        static_cast<uint8_t>(std::clamp(b * 255.0, 0.0, 255.0)));
                } else {
                    mesh.vertex_colors.emplace_back(
                        static_cast<uint8_t>(std::clamp(r, 0.0, 255.0)),
                        static_cast<uint8_t>(std::clamp(g, 0.0, 255.0)),
                        static_cast<uint8_t>(std::clamp(b, 0.0, 255.0)));
                }
            }
        } else if (tag == "f") {
            std::vector<int> fv;
            std::string tok;
            while (ss >> tok) {
                const size_t slash = tok.find('/');
                int idx = std::stoi(slash == std::string::npos ? tok : tok.substr(0, slash));
                if (idx < 0) idx = static_cast<int>(mesh.vertices.size()) + idx + 1;
                fv.push_back(idx - 1);
            }
            for (size_t i = 1; i + 1 < fv.size(); ++i) {
                mesh.triangles.emplace_back(fv[0], fv[i], fv[i + 1]);
            }
        }
    }
    if (mesh.vertex_colors.size() != mesh.vertices.size()) mesh.vertex_colors.clear();
    return !mesh.vertices.empty() && !mesh.triangles.empty();
}

bool loadPlyFile(const std::string& path, CanonicalMesh& mesh) {
    std::ifstream in(path, std::ios::binary);
    if (!in.is_open()) return false;

    bool is_binary = false;
    int n_verts = 0, n_faces = 0;
    bool in_vert = false, in_face = false;
    int prop_idx = 0, v_stride = 0;
    int px = -1, py = -1, pz = -1, pr = -1, pg = -1, pb = -1;
    int ox = -1, oy = -1, oz = -1, or_ = -1, og = -1, ob = -1;
    int sx = 4, sy = 4, sz_p = 4;
    int face_idx_sz = 4;
    int face_cnt_sz = 1;
    bool has_colors = false;

    std::string line;
    while (std::getline(in, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line == "end_header") break;
        std::istringstream ss(line);
        std::string k1, k2, k3, k4, k5;
        ss >> k1;
        if (k1 == "format") {
            ss >> k2;
            if (k2.find("binary") != std::string::npos) is_binary = true;
        } else if (k1 == "element") {
            ss >> k2 >> k3;
            if (k2 == "vertex") {
                n_verts = std::stoi(k3);
                in_vert = true; in_face = false; prop_idx = 0; v_stride = 0;
            } else if (k2 == "face") {
                n_faces = std::stoi(k3);
                in_face = true; in_vert = false;
            } else {
                in_vert = in_face = false;
            }
        } else if (k1 == "property" && in_vert) {
            ss >> k2 >> k3;
            if (k2 == "list") continue;
            int bsz = 4;
            if (k2 == "double" || k2 == "float64") bsz = 8;
            else if (k2 == "uchar" || k2 == "uint8" || k2 == "char" || k2 == "int8") bsz = 1;
            else if (k2 == "short" || k2 == "ushort" || k2 == "int16" || k2 == "uint16") bsz = 2;

            if (k3 == "x") { px = prop_idx; ox = v_stride; sx = bsz; }
            else if (k3 == "y") { py = prop_idx; oy = v_stride; sy = bsz; }
            else if (k3 == "z") { pz = prop_idx; oz = v_stride; sz_p = bsz; }
            else if (k3 == "red" || k3 == "r") { pr = prop_idx; or_ = v_stride; has_colors = true; }
            else if (k3 == "green" || k3 == "g") { pg = prop_idx; og = v_stride; has_colors = true; }
            else if (k3 == "blue" || k3 == "b") { pb = prop_idx; ob = v_stride; has_colors = true; }

            v_stride += bsz;
            ++prop_idx;
        } else if (k1 == "property" && in_face) {
            ss >> k2 >> k3 >> k4 >> k5;
            if (k2 == "list") {
                face_cnt_sz = (k3 == "short" || k3 == "ushort" || k3 == "uint16") ? 2 : 1;
                face_idx_sz = (k4 == "short" || k4 == "ushort" || k4 == "int16" || k4 == "uint16") ? 2 : 4;
            }
        }
    }

    if (n_verts <= 0 || px < 0 || py < 0 || pz < 0) return false;
    mesh.vertices.resize(n_verts);
    if (has_colors) mesh.vertex_colors.assign(n_verts, cv::Vec3b(180, 190, 200));

    if (is_binary) {
        std::vector<char> vbuf(v_stride);
        auto rd = [&](int off, int sz) -> double {
            if (sz == 8) { double d = 0; std::memcpy(&d, vbuf.data() + off, 8); return d; }
            float f = 0; std::memcpy(&f, vbuf.data() + off, 4); return static_cast<double>(f);
        };
        for (int i = 0; i < n_verts; ++i) {
            if (!in.read(vbuf.data(), v_stride)) return false;
            mesh.vertices[i] = cv::Vec3d(rd(ox, sx), rd(oy, sy), rd(oz, sz_p));
            if (has_colors && or_ >= 0 && og >= 0 && ob >= 0) {
                mesh.vertex_colors[i] = cv::Vec3b(
                    static_cast<uint8_t>(vbuf[or_]),
                    static_cast<uint8_t>(vbuf[og]),
                    static_cast<uint8_t>(vbuf[ob]));
            }
        }
        mesh.triangles.reserve(n_faces);
        for (int i = 0; i < n_faces; ++i) {
            uint16_t cnt = 0;
            if (face_cnt_sz == 1) {
                uint8_t c8 = 0;
                if (!in.read(reinterpret_cast<char*>(&c8), 1)) break;
                cnt = c8;
            } else {
                if (!in.read(reinterpret_cast<char*>(&cnt), 2)) break;
            }
            std::vector<int> idx(cnt);
            for (uint16_t k = 0; k < cnt; ++k) {
                if (face_idx_sz == 2) {
                    uint16_t s16 = 0;
                    in.read(reinterpret_cast<char*>(&s16), 2);
                    idx[k] = s16;
                } else {
                    int32_t i32 = 0;
                    in.read(reinterpret_cast<char*>(&i32), 4);
                    idx[k] = i32;
                }
            }
            for (size_t k = 1; k + 1 < idx.size(); ++k) {
                mesh.triangles.emplace_back(idx[0], idx[k], idx[k + 1]);
            }
        }
    } else {
        for (int i = 0; i < n_verts; ++i) {
            if (!std::getline(in, line)) return false;
            std::istringstream ss(line);
            std::vector<double> vals;
            double v = 0;
            while (ss >> v) vals.push_back(v);
            if (static_cast<int>(vals.size()) <= std::max({px, py, pz})) continue;
            mesh.vertices[i] = cv::Vec3d(vals[px], vals[py], vals[pz]);
            if (has_colors && pr >= 0 && pg >= 0 && pb >= 0 &&
                static_cast<int>(vals.size()) > std::max({pr, pg, pb})) {
                mesh.vertex_colors[i] = cv::Vec3b(
                    static_cast<uint8_t>(vals[pr]),
                    static_cast<uint8_t>(vals[pg]),
                    static_cast<uint8_t>(vals[pb]));
            }
        }
        for (int i = 0; i < n_faces; ++i) {
            if (!std::getline(in, line)) break;
            std::istringstream ss(line);
            int cnt = 0;
            if (!(ss >> cnt) || cnt < 3) continue;
            std::vector<int> idx(cnt);
            for (int k = 0; k < cnt; ++k) ss >> idx[k];
            for (int k = 1; k + 1 < cnt; ++k) {
                mesh.triangles.emplace_back(idx[0], idx[k], idx[k + 1]);
            }
        }
    }
    return !mesh.vertices.empty();
}

} // namespace

bool CanonicalMesh::loadFromFile(const std::string& path) {
    clear();
    name = fs::path(path).stem().string();
    const std::string ext = toLowerExt(path);
    bool ok = false;
    if (ext == ".ply") ok = loadPlyFile(path, *this);
    else if (ext == ".obj") ok = loadObjFile(path, *this);
    else if (ext == ".stl") ok = loadStlFile(path, *this);
    if (!ok) return false;

    updateBounds();
    computeNormals();
    return true;
}

bool CanonicalMesh::saveBinaryPly(const std::string& path) const {
    if (vertices.empty()) return false;
    fs::create_directories(fs::path(path).parent_path());
    std::ofstream out(path, std::ios::binary);
    if (!out.is_open()) return false;

    const bool has_norm = (vertex_normals.size() == vertices.size());
    const bool has_col = (vertex_colors.size() == vertices.size());

    out << "ply\n"
        << "format binary_little_endian 1.0\n"
        << "element vertex " << vertices.size() << "\n"
        << "property float x\nproperty float y\nproperty float z\n";
    if (has_norm) {
        out << "property float nx\nproperty float ny\nproperty float nz\n";
    }
    if (has_col) {
        out << "property uchar red\nproperty uchar green\nproperty uchar blue\n";
    }
    out << "element face " << triangles.size() << "\n"
        << "property list uchar int vertex_indices\n"
        << "end_header\n";

    for (size_t i = 0; i < vertices.size(); ++i) {
        const float xyz[3] = {
            static_cast<float>(vertices[i][0]),
            static_cast<float>(vertices[i][1]),
            static_cast<float>(vertices[i][2])
        };
        out.write(reinterpret_cast<const char*>(xyz), 12);
        if (has_norm) {
            const float nxyz[3] = {
                static_cast<float>(vertex_normals[i][0]),
                static_cast<float>(vertex_normals[i][1]),
                static_cast<float>(vertex_normals[i][2])
            };
            out.write(reinterpret_cast<const char*>(nxyz), 12);
        }
        if (has_col) {
            const uint8_t rgb[3] = {vertex_colors[i][0], vertex_colors[i][1], vertex_colors[i][2]};
            out.write(reinterpret_cast<const char*>(rgb), 3);
        }
    }

    const uint8_t three = 3;
    for (const auto& t : triangles) {
        out.write(reinterpret_cast<const char*>(&three), 1);
        const int32_t idx[3] = {t[0], t[1], t[2]};
        out.write(reinterpret_cast<const char*>(idx), 12);
    }
    return out.good();
}

bool CanonicalMesh::saveObj(const std::string& path) const {
    if (vertices.empty()) return false;
    fs::create_directories(fs::path(path).parent_path());
    std::ofstream out(path);
    if (!out.is_open()) return false;

    out << "# Exported by Zero2CAD Studio\n";
    for (size_t i = 0; i < vertices.size(); ++i) {
        out << "v " << vertices[i][0] << " " << vertices[i][1] << " " << vertices[i][2] << "\n";
    }
    if (vertex_normals.size() == vertices.size()) {
        for (const auto& n : vertex_normals) {
            out << "vn " << n[0] << " " << n[1] << " " << n[2] << "\n";
        }
        for (const auto& t : triangles) {
            out << "f " << (t[0] + 1) << "//" << (t[0] + 1) << " "
                << (t[1] + 1) << "//" << (t[1] + 1) << " "
                << (t[2] + 1) << "//" << (t[2] + 1) << "\n";
        }
    } else {
        for (const auto& t : triangles) {
            out << "f " << (t[0] + 1) << " " << (t[1] + 1) << " " << (t[2] + 1) << "\n";
        }
    }
    return out.good();
}

bool CanonicalMesh::saveBinaryStl(const std::string& path, size_t max_triangles) const {
    if (vertices.empty() || triangles.empty()) return false;
    const fs::path p(path);
    if (!p.parent_path().empty()) {
        fs::create_directories(p.parent_path());
    }
    std::ofstream out(path, std::ios::binary);
    if (!out.is_open()) return false;

    size_t step = 1;
    if (max_triangles > 0 && triangles.size() > max_triangles) {
        step = (triangles.size() + max_triangles - 1) / max_triangles;
    }
    std::vector<size_t> sel;
    sel.reserve((triangles.size() + step - 1) / step);
    for (size_t i = 0; i < triangles.size(); i += step) sel.push_back(i);

    char header[80] = {};
    std::snprintf(header, sizeof(header), "Zero2CAD Binary STL (%s)", name.c_str());
    out.write(header, 80);
    const uint32_t n_tris = static_cast<uint32_t>(sel.size());
    out.write(reinterpret_cast<const char*>(&n_tris), 4);

    const uint16_t attr = 0;
    for (size_t ti : sel) {
        const auto& t = triangles[ti];
        const cv::Vec3d& v0 = vertices[t[0]];
        const cv::Vec3d& v1 = vertices[t[1]];
        const cv::Vec3d& v2 = vertices[t[2]];
        cv::Vec3d fn = (ti < triangle_normals.size()) ? triangle_normals[ti] : (v1 - v0).cross(v2 - v0);
        const double nl = cv::norm(fn);
        if (nl > 1e-12) fn *= (1.0 / nl);
        const float buf[12] = {
            static_cast<float>(fn[0]), static_cast<float>(fn[1]), static_cast<float>(fn[2]),
            static_cast<float>(v0[0]), static_cast<float>(v0[1]), static_cast<float>(v0[2]),
            static_cast<float>(v1[0]), static_cast<float>(v1[1]), static_cast<float>(v1[2]),
            static_cast<float>(v2[0]), static_cast<float>(v2[1]), static_cast<float>(v2[2])
        };
        out.write(reinterpret_cast<const char*>(buf), 48);
        out.write(reinterpret_cast<const char*>(&attr), 2);
    }
    return out.good();
}

void CanonicalMesh::applyEulerRotationDeg(double roll_deg, double pitch_deg, double yaw_deg, bool recenter) {
    if (vertices.empty()) return;
    constexpr double kDeg2Rad = 3.14159265358979323846 / 180.0;
    const double rx = roll_deg * kDeg2Rad;
    const double ry = pitch_deg * kDeg2Rad;
    const double rz = yaw_deg * kDeg2Rad;

    const cv::Matx33d Rx(1, 0, 0, 0, std::cos(rx), -std::sin(rx), 0, std::sin(rx), std::cos(rx));
    const cv::Matx33d Ry(std::cos(ry), 0, std::sin(ry), 0, 1, 0, -std::sin(ry), 0, std::cos(ry));
    const cv::Matx33d Rz(std::cos(rz), -std::sin(rz), 0, std::sin(rz), std::cos(rz), 0, 0, 0, 1);
    const cv::Matx33d R = Rz * Ry * Rx;

    for (auto& v : vertices) {
        v = R * v;
    }
    if (recenter) {
        const cv::Vec3d c = computeAreaWeightedCentroid();
        for (auto& v : vertices) v -= c;
    }
    updateBounds();
    computeNormals();
}

} // namespace z2c
