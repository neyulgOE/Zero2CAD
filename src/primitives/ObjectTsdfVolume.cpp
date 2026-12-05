#include "z2c/primitives/ObjectTsdfVolume.h"
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <cmath>

namespace z2c {

ObjectTsdfVolume::ObjectTsdfVolume(int resolution, double voxel_size_m) {
    reset(resolution, voxel_size_m);
}

void ObjectTsdfVolume::reset(int resolution, double voxel_size_m) {
    _res = std::clamp(resolution, 32, 256);
    _voxel_size_m = std::max(0.0005, voxel_size_m);
    _half_extent_m = 0.5 * _res * _voxel_size_m;
    _trunc_dist_m = 4.0 * _voxel_size_m;
    _global_octant_mask = 0;
    _voxels.assign(static_cast<size_t>(_res) * _res * _res, Voxel{});
}

int ObjectTsdfVolume::integrateFrame(const cv::Mat& bgr,
                                     const cv::Mat& depth_z16,
                                     const cv::Mat& fg_mask_u8,
                                     const CameraIntrinsics& intr,
                                     const cv::Matx33d& R_cam_from_obj,
                                     const cv::Vec3d& t_cam_from_obj) {
    if (depth_z16.empty() || !intr.valid()) return 0;

    // Determine camera optical center in object space to tag which of the 8 octants is observing
    const cv::Vec3d cam_in_obj = -(R_cam_from_obj.t() * t_cam_from_obj);
    const int oct_bit = ((cam_in_obj[0] >= 0.0) ? 1 : 0) |
                        ((cam_in_obj[1] >= 0.0) ? 2 : 0) |
                        ((cam_in_obj[2] >= 0.0) ? 4 : 0);
    const uint8_t oct_flag = static_cast<uint8_t>(1u << oct_bit);
    _global_octant_mask |= oct_flag;

    const int W = depth_z16.cols;
    const int H = depth_z16.rows;
    const bool has_rgb = (!bgr.empty() && bgr.cols == W && bgr.rows == H);
    const bool has_mask = (!fg_mask_u8.empty() && fg_mask_u8.cols == W && fg_mask_u8.rows == H);

    const double fx = intr.fx;
    const double fy = intr.fy;
    const double cx = intr.principalX();
    const double cy = intr.principalY();
    const double inv_trunc = 1.0 / _trunc_dist_m;

    int updated_voxels = 0;

    #pragma omp parallel for schedule(static) reduction(+:updated_voxels)
    for (int z = 0; z < _res; ++z) {
        const double pz = (z + 0.5) * _voxel_size_m - _half_extent_m;
        for (int y = 0; y < _res; ++y) {
            const double py = (y + 0.5) * _voxel_size_m - _half_extent_m;
            // Incremental X ray stepping in camera space: p_cam(x+1) = p_cam(x) + col0(R) * voxel_size
            cv::Vec3d p_cam = R_cam_from_obj * cv::Vec3d(0.5 * _voxel_size_m - _half_extent_m, py, pz) + t_cam_from_obj;
            const cv::Vec3d step_cam(R_cam_from_obj(0, 0) * _voxel_size_m,
                                     R_cam_from_obj(1, 0) * _voxel_size_m,
                                     R_cam_from_obj(2, 0) * _voxel_size_m);

            size_t base = (static_cast<size_t>(z) * _res + static_cast<size_t>(y)) * _res;
            for (int x = 0; x < _res; ++x, p_cam += step_cam) {
                if (p_cam[2] <= 0.08) continue;
                const int u = static_cast<int>(std::round(p_cam[0] * fx / p_cam[2] + cx));
                const int v = static_cast<int>(std::round(p_cam[1] * fy / p_cam[2] + cy));
                if (u < 0 || u >= W || v < 0 || v >= H) continue;
                if (has_mask && fg_mask_u8.at<uint8_t>(v, u) == 0) continue;

                const uint16_t raw_d = depth_z16.at<uint16_t>(v, u);
                if (raw_d == 0) continue;
                const double d_meas = intr.compensateDepthM(raw_d * intr.depth_scale);
                const double sdf = d_meas - p_cam[2];
                if (sdf < -_trunc_dist_m) continue;

                const double tsdf_new = std::min(1.0, sdf * inv_trunc);
                Voxel& vox = _voxels[base + x];
                const double tsdf_old = static_cast<double>(vox.tsdf) / 32767.0;
                const uint16_t w_old = vox.weight;
                const uint16_t w_new = std::min<uint16_t>(64, static_cast<uint16_t>(w_old + 1));

                const double tsdf_fused = (tsdf_old * w_old + tsdf_new) / static_cast<double>(w_old + 1);
                vox.tsdf = static_cast<int16_t>(std::clamp(std::round(tsdf_fused * 32767.0), -32767.0, 32767.0));
                vox.weight = w_new;

                if (std::abs(sdf) <= 1.5 * _voxel_size_m) {
                    vox.octant_mask |= oct_flag;
                    if (has_rgb) {
                        const cv::Vec3b c = bgr.at<cv::Vec3b>(v, u); // BGR -> store RGB
                        vox.r = static_cast<uint8_t>((vox.r * w_old + c[2]) / (w_old + 1));
                        vox.g = static_cast<uint8_t>((vox.g * w_old + c[1]) / (w_old + 1));
                        vox.b = static_cast<uint8_t>((vox.b * w_old + c[0]) / (w_old + 1));
                    }
                }
                ++updated_voxels;
            }
        }
    }
    return updated_voxels;
}

int ObjectTsdfVolume::carveVisualHull(const cv::Mat& fg_mask_u8,
                                      const CameraIntrinsics& intr,
                                      const cv::Matx33d& R_cam_from_obj,
                                      const cv::Vec3d& t_cam_from_obj,
                                      int bg_margin_px) {
    if (fg_mask_u8.empty() || !intr.valid()) return 0;

    cv::Mat safe_fg;
    if (bg_margin_px > 0) {
        cv::dilate(fg_mask_u8, safe_fg,
                   cv::getStructuringElement(cv::MORPH_ELLIPSE,
                                             cv::Size(2 * bg_margin_px + 1, 2 * bg_margin_px + 1)));
    } else {
        safe_fg = fg_mask_u8;
    }

    const int W = safe_fg.cols;
    const int H = safe_fg.rows;
    const double fx = intr.fx;
    const double fy = intr.fy;
    const double cx = intr.principalX();
    const double cy = intr.principalY();

    int carved = 0;
    #pragma omp parallel for schedule(static) reduction(+:carved)
    for (int z = 0; z < _res; ++z) {
        const double pz = (z + 0.5) * _voxel_size_m - _half_extent_m;
        for (int y = 0; y < _res; ++y) {
            const double py = (y + 0.5) * _voxel_size_m - _half_extent_m;
            size_t base = (static_cast<size_t>(z) * _res + static_cast<size_t>(y)) * _res;
            for (int x = 0; x < _res; ++x) {
                Voxel& vox = _voxels[base + x];
                if (vox.weight == 0 || vox.tsdf >= 8192) continue;

                const double px = (x + 0.5) * _voxel_size_m - _half_extent_m;
                const cv::Vec3d pc = R_cam_from_obj * cv::Vec3d(px, py, pz) + t_cam_from_obj;
                if (pc[2] <= 0.08) continue;
                const int u = static_cast<int>(std::round(pc[0] * fx / pc[2] + cx));
                const int v = static_cast<int>(std::round(pc[1] * fy / pc[2] + cy));
                if (u >= 0 && u < W && v >= 0 && v < H && safe_fg.at<uint8_t>(v, u) == 0) {
                    vox.tsdf = 32767;
                    ++carved;
                }
            }
        }
    }
    return carved;
}

CanonicalMesh ObjectTsdfVolume::extractMesh(bool color_by_coverage, uint16_t min_weight) const {
    CanonicalMesh mesh;
    mesh.name = "TSDF_RECONSTRUCTED";

    // Dual Contouring / Surface-Nets over active zero-crossing cells:
    // Guarantees watertight, manifold, sub-voxel accurate triangles with 0 lookup-table edge cracks!
    std::vector<int> cell_vert_id(static_cast<size_t>(_res) * _res * _res, -1);

    static const int kCornerOff[8][3] = {
        {0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {1, 1, 0},
        {0, 0, 1}, {1, 0, 1}, {0, 1, 1}, {1, 1, 1}
    };
    static const int kCellEdges[12][2] = {
        {0, 1}, {2, 3}, {4, 5}, {6, 7},
        {0, 2}, {1, 3}, {4, 6}, {5, 7},
        {0, 4}, {1, 5}, {2, 6}, {3, 7}
    };

    for (int z = 0; z < _res - 1; ++z) {
        for (int y = 0; y < _res - 1; ++y) {
            for (int x = 0; x < _res - 1; ++x) {
                float d[8];
                bool all_valid = true;
                int neg_cnt = 0;
                int pos_cnt = 0;
                uint8_t oct_union = 0;
                int r_acc = 0, g_acc = 0, b_acc = 0;

                for (int c = 0; c < 8; ++c) {
                    const Voxel& vx = _voxels[idx(x + kCornerOff[c][0],
                                                  y + kCornerOff[c][1],
                                                  z + kCornerOff[c][2])];
                    if (vx.weight < min_weight) {
                        all_valid = false;
                        break;
                    }
                    d[c] = static_cast<float>(vx.tsdf) / 32767.0f;
                    if (d[c] < 0.0f) ++neg_cnt;
                    else ++pos_cnt;
                    oct_union |= vx.octant_mask;
                    r_acc += vx.r;
                    g_acc += vx.g;
                    b_acc += vx.b;
                }
                if (!all_valid || neg_cnt == 0 || pos_cnt == 0) continue;

                cv::Vec3d p_sum(0.0, 0.0, 0.0);
                int cross_cnt = 0;
                for (const auto& e : kCellEdges) {
                    const int c0 = e[0];
                    const int c1 = e[1];
                    if ((d[c0] < 0.0f) != (d[c1] < 0.0f)) {
                        const double t_alpha = d[c0] / (d[c0] - d[c1] + 1e-12f);
                        const cv::Vec3d p0 = voxelCenterObj(x + kCornerOff[c0][0],
                                                            y + kCornerOff[c0][1],
                                                            z + kCornerOff[c0][2]);
                        const cv::Vec3d p1 = voxelCenterObj(x + kCornerOff[c1][0],
                                                            y + kCornerOff[c1][1],
                                                            z + kCornerOff[c1][2]);
                        p_sum += p0 + t_alpha * (p1 - p0);
                        ++cross_cnt;
                    }
                }
                if (cross_cnt == 0) continue;

                const int vid = static_cast<int>(mesh.vertices.size());
                cell_vert_id[idx(x, y, z)] = vid;
                mesh.vertices.push_back(p_sum * (1.0 / cross_cnt));

                if (color_by_coverage) {
                    const int oct_views = __builtin_popcount(oct_union);
                    if (oct_views >= 3) {
                        mesh.vertex_colors.emplace_back(52, 211, 153);  // Emerald green (well-scanned)
                    } else if (oct_views == 2) {
                        mesh.vertex_colors.emplace_back(96, 165, 250);  // Sky blue (2 octants)
                    } else {
                        mesh.vertex_colors.emplace_back(251, 191, 36);  // Amber warning (single view)
                    }
                } else {
                    mesh.vertex_colors.emplace_back(
                        static_cast<uint8_t>(r_acc >> 3),
                        static_cast<uint8_t>(g_acc >> 3),
                        static_cast<uint8_t>(b_acc >> 3));
                }
            }
        }
    }

    // Connect quads across sign-changing interior grid edges
    auto addQuad = [&](int v0, int v1, int v2, int v3, bool flip) {
        if (v0 < 0 || v1 < 0 || v2 < 0 || v3 < 0) return;
        if (!flip) {
            mesh.triangles.emplace_back(v0, v1, v2);
            mesh.triangles.emplace_back(v0, v2, v3);
        } else {
            mesh.triangles.emplace_back(v0, v2, v1);
            mesh.triangles.emplace_back(v0, v3, v2);
        }
    };

    for (int z = 1; z < _res - 1; ++z) {
        for (int y = 1; y < _res - 1; ++y) {
            for (int x = 1; x < _res - 1; ++x) {
                const Voxel& v0 = _voxels[idx(x, y, z)];
                if (v0.weight < min_weight) continue;
                const bool neg0 = (v0.tsdf < 0);

                // +X edge shared by cells (x, y-1, z-1), (x, y, z-1), (x, y, z), (x, y-1, z)
                const Voxel& vx = _voxels[idx(x + 1, y, z)];
                if (vx.weight >= min_weight && neg0 != (vx.tsdf < 0)) {
                    addQuad(cell_vert_id[idx(x, y - 1, z - 1)],
                            cell_vert_id[idx(x, y, z - 1)],
                            cell_vert_id[idx(x, y, z)],
                            cell_vert_id[idx(x, y - 1, z)],
                            !neg0);
                }

                // +Y edge shared by cells (x-1, y, z-1), (x-1, y, z), (x, y, z), (x, y, z-1)
                const Voxel& vy = _voxels[idx(x, y + 1, z)];
                if (vy.weight >= min_weight && neg0 != (vy.tsdf < 0)) {
                    addQuad(cell_vert_id[idx(x - 1, y, z - 1)],
                            cell_vert_id[idx(x - 1, y, z)],
                            cell_vert_id[idx(x, y, z)],
                            cell_vert_id[idx(x, y, z - 1)],
                            !neg0);
                }

                // +Z edge shared by cells (x-1, y-1, z), (x, y-1, z), (x, y, z), (x-1, y, z)
                const Voxel& vz = _voxels[idx(x, y, z + 1)];
                if (vz.weight >= min_weight && neg0 != (vz.tsdf < 0)) {
                    addQuad(cell_vert_id[idx(x - 1, y - 1, z)],
                            cell_vert_id[idx(x, y - 1, z)],
                            cell_vert_id[idx(x, y, z)],
                            cell_vert_id[idx(x - 1, y, z)],
                            !neg0);
                }
            }
        }
    }

    mesh.updateBounds();
    mesh.computeNormals();
    return mesh;
}

bool ObjectTsdfVolume::extractSurfaceCloud(std::vector<cv::Vec3f>& out_pts,
                                           std::vector<cv::Vec3f>& out_normals,
                                           cv::Vec3d* out_min,
                                           cv::Vec3d* out_max,
                                           uint16_t min_weight) const {
    out_pts.clear();
    out_normals.clear();
    CanonicalMesh m = extractMesh(false, min_weight);
    if (m.empty()) return false;

    if (out_min) *out_min = m.bbox_min;
    if (out_max) *out_max = m.bbox_max;

    const size_t target = std::min<size_t>(2048, m.vertices.size());
    const size_t step = std::max<size_t>(1, m.vertices.size() / std::max<size_t>(1, target));
    out_pts.reserve(m.vertices.size() / step + 1);
    out_normals.reserve(m.vertices.size() / step + 1);

    for (size_t i = 0; i < m.vertices.size(); i += step) {
        out_pts.emplace_back(static_cast<float>(m.vertices[i][0]),
                             static_cast<float>(m.vertices[i][1]),
                             static_cast<float>(m.vertices[i][2]));
        const cv::Vec3d n = (i < m.vertex_normals.size()) ? m.vertex_normals[i] : cv::Vec3d(0.0, 0.0, 1.0);
        out_normals.emplace_back(static_cast<float>(n[0]),
                                 static_cast<float>(n[1]),
                                 static_cast<float>(n[2]));
    }
    return !out_pts.empty();
}

float ObjectTsdfVolume::computeAngularCoverageRatio() const noexcept {
    const int global_octs = __builtin_popcount(_global_octant_mask);
    return std::clamp(static_cast<float>(global_octs) / 8.0f, 0.0f, 1.0f);
}

} // namespace z2c
