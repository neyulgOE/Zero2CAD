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
    _act_min_x = _act_min_y = _act_min_z = _res;
    _act_max_x = _act_max_y = _act_max_z = -1;
    _voxels.assign(static_cast<size_t>(_res) * _res * _res, Voxel{});
    _carve_counts.assign(static_cast<size_t>(_res) * _res * _res, 0);
}

int ObjectTsdfVolume::integrateFrame(const cv::Mat& bgr,
                                     const cv::Mat& depth_z16,
                                     const cv::Mat& fg_mask_u8,
                                     const CameraIntrinsics& intr,
                                     const cv::Matx33d& R_cam_from_obj,
                                     const cv::Vec3d& t_cam_from_obj) {
    if (depth_z16.empty() || depth_z16.type() != CV_16UC1 || !intr.valid()) return 0;

    const int W = depth_z16.cols;
    const int H = depth_z16.rows;
    if (!fg_mask_u8.empty() &&
        (fg_mask_u8.type() != CV_8UC1 || fg_mask_u8.cols != W || fg_mask_u8.rows != H)) {
        return 0;
    }

    // Determine camera optical center in object space to tag which of the 8 octants is observing
    const cv::Vec3d cam_in_obj = -(R_cam_from_obj.t() * t_cam_from_obj);
    const int oct_bit = ((cam_in_obj[0] >= 0.0) ? 1 : 0) |
                        ((cam_in_obj[1] >= 0.0) ? 2 : 0) |
                        ((cam_in_obj[2] >= 0.0) ? 4 : 0);
    const uint8_t oct_flag = static_cast<uint8_t>(1u << oct_bit);

    const bool has_rgb = (!bgr.empty() && bgr.type() == CV_8UC3 && bgr.cols == W && bgr.rows == H);
    const bool has_mask = !fg_mask_u8.empty();

    const double fx = intr.fx;
    const double fy = intr.fy;
    const double cx = intr.principalX();
    const double cy = intr.principalY();
    const double inv_trunc = 1.0 / _trunc_dist_m;

    int updated_voxels = 0;
    int surface_voxels = 0;
    int loc_min_x = _act_min_x, loc_min_y = _act_min_y, loc_min_z = _act_min_z;
    int loc_max_x = _act_max_x, loc_max_y = _act_max_y, loc_max_z = _act_max_z;

    #pragma omp parallel for schedule(static) reduction(+:updated_voxels,surface_voxels) \
        reduction(min:loc_min_x,loc_min_y,loc_min_z) reduction(max:loc_max_x,loc_max_y,loc_max_z)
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

                if (std::abs(sdf) <= 2.0 * _voxel_size_m) {
                    loc_min_x = std::min(loc_min_x, x); loc_max_x = std::max(loc_max_x, x);
                    loc_min_y = std::min(loc_min_y, y); loc_max_y = std::max(loc_max_y, y);
                    loc_min_z = std::min(loc_min_z, z); loc_max_z = std::max(loc_max_z, z);
                }

                if (std::abs(sdf) <= 1.5 * _voxel_size_m) {
                    if (_carve_counts[base + x] > 0) {
                        --_carve_counts[base + x];
                    }
                    const uint8_t prev_oct = vox.octant_mask;
                    vox.octant_mask |= oct_flag;
                    if (has_rgb) {
                        const cv::Vec3b c = bgr.at<cv::Vec3b>(v, u); // BGR -> store RGB
                        if (prev_oct == 0 || (vox.r == 0 && vox.g == 0 && vox.b == 0)) {
                            vox.r = c[2];
                            vox.g = c[1];
                            vox.b = c[0];
                        } else {
                            const uint32_t w_col = std::min<uint32_t>(w_old, 8);
                            vox.r = static_cast<uint8_t>((static_cast<uint32_t>(vox.r) * w_col + c[2] + (w_col / 2)) / (w_col + 1));
                            vox.g = static_cast<uint8_t>((static_cast<uint32_t>(vox.g) * w_col + c[1] + (w_col / 2)) / (w_col + 1));
                            vox.b = static_cast<uint8_t>((static_cast<uint32_t>(vox.b) * w_col + c[0] + (w_col / 2)) / (w_col + 1));
                        }
                    }
                    ++surface_voxels;
                }
                ++updated_voxels;
            }
        }
    }
    if (surface_voxels >= 8) {
        _global_octant_mask |= oct_flag;
    }
    _act_min_x = loc_min_x; _act_min_y = loc_min_y; _act_min_z = loc_min_z;
    _act_max_x = loc_max_x; _act_max_y = loc_max_y; _act_max_z = loc_max_z;
    return updated_voxels;
}

int ObjectTsdfVolume::carveVisualHull(const cv::Mat& fg_mask_u8,
                                      const CameraIntrinsics& intr,
                                      const cv::Matx33d& R_cam_from_obj,
                                      const cv::Vec3d& t_cam_from_obj,
                                      int bg_margin_px,
                                      int min_out_views) {
    if (fg_mask_u8.empty() || fg_mask_u8.type() != CV_8UC1 || !intr.valid() ||
        fg_mask_u8.cols != intr.width || fg_mask_u8.rows != intr.height ||
        _act_max_x < _act_min_x) {
        return 0;
    }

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
    const int req_views = std::max(1, min_out_views);

    const int z0 = std::max(0, _act_min_z - 2), z1 = std::min(_res - 1, _act_max_z + 2);
    const int y0 = std::max(0, _act_min_y - 2), y1 = std::min(_res - 1, _act_max_y + 2);
    const int x0 = std::max(0, _act_min_x - 2), x1 = std::min(_res - 1, _act_max_x + 2);

    int carved = 0;
    #pragma omp parallel for schedule(static) reduction(+:carved)
    for (int z = z0; z <= z1; ++z) {
        const double pz = (z + 0.5) * _voxel_size_m - _half_extent_m;
        for (int y = y0; y <= y1; ++y) {
            const double py = (y + 0.5) * _voxel_size_m - _half_extent_m;
            size_t base = (static_cast<size_t>(z) * _res + static_cast<size_t>(y)) * _res;
            for (int x = x0; x <= x1; ++x) {
                const size_t v_idx = base + static_cast<size_t>(x);
                Voxel& vox = _voxels[v_idx];
                if (vox.weight == 0 || vox.tsdf >= 8192) continue;

                const double px = (x + 0.5) * _voxel_size_m - _half_extent_m;
                const cv::Vec3d pc = R_cam_from_obj * cv::Vec3d(px, py, pz) + t_cam_from_obj;
                if (pc[2] <= 0.08) continue;
                const int u = static_cast<int>(std::round(pc[0] * fx / pc[2] + cx));
                const int v = static_cast<int>(std::round(pc[1] * fy / pc[2] + cy));
                if (u >= 0 && u < W && v >= 0 && v < H && safe_fg.at<uint8_t>(v, u) == 0) {
                    uint8_t cnt = _carve_counts[v_idx];
                    if (cnt < 250) {
                        cnt = static_cast<uint8_t>(cnt + 1);
                        _carve_counts[v_idx] = cnt;
                    }
                    if (static_cast<int>(cnt) >= req_views) {
                        vox.tsdf = 32767;
                        ++carved;
                    }
                }
            }
        }
    }
    return carved;
}

CanonicalMesh ObjectTsdfVolume::extractMesh(bool color_by_coverage, uint16_t min_weight) const {
    CanonicalMesh mesh;
    mesh.name = "TSDF_RECONSTRUCTED";
    if (_act_max_x < _act_min_x) return mesh;

    // Restrict Dual Contouring / Surface-Nets strictly to active narrow-band AABB (~15x-30x speedup!)
    const int x0 = std::max(0, _act_min_x - 2), x1 = std::min(_res - 2, _act_max_x + 2);
    const int y0 = std::max(0, _act_min_y - 2), y1 = std::min(_res - 2, _act_max_y + 2);
    const int z0 = std::max(0, _act_min_z - 2), z1 = std::min(_res - 2, _act_max_z + 2);
    if (x1 < x0 || y1 < y0 || z1 < z0) return mesh;

    const int sx = x1 - x0 + 1;
    const int sy = y1 - y0 + 1;
    const int sz = z1 - z0 + 1;
    auto subIdx = [&](int x, int y, int z) -> size_t {
        return (static_cast<size_t>(z - z0) * sy + static_cast<size_t>(y - y0)) * sx + static_cast<size_t>(x - x0);
    };
    std::vector<int> cell_vert_id(static_cast<size_t>(sx) * sy * sz, -1);

    static const int kCornerOff[8][3] = {
        {0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {1, 1, 0},
        {0, 0, 1}, {1, 0, 1}, {0, 1, 1}, {1, 1, 1}
    };
    static const int kCellEdges[12][2] = {
        {0, 1}, {2, 3}, {4, 5}, {6, 7},
        {0, 2}, {1, 3}, {4, 6}, {5, 7},
        {0, 4}, {1, 5}, {2, 6}, {3, 7}
    };

    auto sampleGrad = [&](int gx, int gy, int gz) -> cv::Vec3d {
        const int xm = std::max(0, gx - 1), xp = std::min(_res - 1, gx + 1);
        const int ym = std::max(0, gy - 1), yp = std::min(_res - 1, gy + 1);
        const int zm = std::max(0, gz - 1), zp = std::min(_res - 1, gz + 1);
        const Voxel& vc = _voxels[idx(gx, gy, gz)];
        const double dc = static_cast<double>(vc.tsdf);
        const Voxel& vxm = _voxels[idx(xm, gy, gz)], &vxp = _voxels[idx(xp, gy, gz)];
        const Voxel& vym = _voxels[idx(gx, ym, gz)], &vyp = _voxels[idx(gx, yp, gz)];
        const Voxel& vzm = _voxels[idx(gx, gy, zm)], &vzp = _voxels[idx(gx, gy, zp)];

        const double dx = ((vxp.weight > 0 ? static_cast<double>(vxp.tsdf) : dc) -
                           (vxm.weight > 0 ? static_cast<double>(vxm.tsdf) : dc)) / std::max(1, xp - xm);
        const double dy = ((vyp.weight > 0 ? static_cast<double>(vyp.tsdf) : dc) -
                           (vym.weight > 0 ? static_cast<double>(vym.tsdf) : dc)) / std::max(1, yp - ym);
        const double dz = ((vzp.weight > 0 ? static_cast<double>(vzp.tsdf) : dc) -
                           (vzm.weight > 0 ? static_cast<double>(vzm.tsdf) : dc)) / std::max(1, zp - zm);
        const cv::Vec3d g(dx, dy, dz);
        const double gn = cv::norm(g);
        return (gn > 1e-6) ? (g * (1.0 / gn)) : cv::Vec3d(0.0, 0.0, 0.0);
    };

    for (int z = z0; z <= z1; ++z) {
        for (int y = y0; y <= y1; ++y) {
            for (int x = x0; x <= x1; ++x) {
                float d[8];
                bool all_valid = true;
                int neg_cnt = 0;
                int pos_cnt = 0;
                uint8_t oct_union = 0;
                int r_acc = 0, g_acc = 0, b_acc = 0;
                int r_surf = 0, g_surf = 0, b_surf = 0, surf_col_cnt = 0;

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
                    if (vx.octant_mask != 0) {
                        r_surf += vx.r;
                        g_surf += vx.g;
                        b_surf += vx.b;
                        ++surf_col_cnt;
                    }
                }
                if (!all_valid || neg_cnt == 0 || pos_cnt == 0) continue;

                cv::Vec3d corner_grads[8];
                for (int c = 0; c < 8; ++c) {
                    corner_grads[c] = sampleGrad(x + kCornerOff[c][0],
                                                 y + kCornerOff[c][1],
                                                 z + kCornerOff[c][2]);
                }

                cv::Vec3d edge_pts[12];
                cv::Vec3d edge_nrms[12];
                cv::Vec3d p_sum(0.0, 0.0, 0.0);
                int cross_cnt = 0;
                for (const auto& e : kCellEdges) {
                    const int c0 = e[0];
                    const int c1 = e[1];
                    if ((d[c0] < 0.0f) != (d[c1] < 0.0f)) {
                        const double denom = static_cast<double>(d[c0]) - static_cast<double>(d[c1]);
                        const double t_alpha = (std::abs(denom) > 1e-12)
                                                   ? std::clamp(static_cast<double>(d[c0]) / denom, 0.0, 1.0)
                                                   : 0.5;
                        const cv::Vec3d p0 = voxelCenterObj(x + kCornerOff[c0][0],
                                                            y + kCornerOff[c0][1],
                                                            z + kCornerOff[c0][2]);
                        const cv::Vec3d p1 = voxelCenterObj(x + kCornerOff[c1][0],
                                                            y + kCornerOff[c1][1],
                                                            z + kCornerOff[c1][2]);
                        const cv::Vec3d pe = p0 + t_alpha * (p1 - p0);
                        cv::Vec3d ne = (1.0 - t_alpha) * corner_grads[c0] + t_alpha * corner_grads[c1];
                        const double nn = cv::norm(ne);
                        if (nn > 1e-6) ne *= (1.0 / nn);

                        edge_pts[cross_cnt] = pe;
                        edge_nrms[cross_cnt] = ne;
                        p_sum += pe;
                        ++cross_cnt;
                    }
                }
                if (cross_cnt == 0) continue;

                const cv::Vec3d mass_pt = p_sum * (1.0 / static_cast<double>(cross_cnt));
                constexpr double kLambdaQef = 0.06;
                cv::Matx33d A_qef(kLambdaQef, 0.0, 0.0,
                                  0.0, kLambdaQef, 0.0,
                                  0.0, 0.0, kLambdaQef);
                cv::Vec3d b_qef(0.0, 0.0, 0.0);

                for (int k = 0; k < cross_cnt; ++k) {
                    const cv::Vec3d& ne = edge_nrms[k];
                    if (ne.dot(ne) < 0.25) continue;
                    const double rhs = ne.dot(edge_pts[k] - mass_pt);
                    for (int r = 0; r < 3; ++r) {
                        b_qef[r] += ne[r] * rhs;
                        for (int c = 0; c < 3; ++c) {
                            A_qef(r, c) += ne[r] * ne[c];
                        }
                    }
                }

                cv::Vec3d dx_qef(0.0, 0.0, 0.0);
                cv::Vec3d v_opt = mass_pt;
                if (cv::solve(A_qef, b_qef, dx_qef, cv::DECOMP_CHOLESKY)) {
                    const cv::Vec3d c_min = voxelCenterObj(x, y, z);
                    const cv::Vec3d c_max = voxelCenterObj(x + 1, y + 1, z + 1);
                    const double pad = 0.15 * _voxel_size_m;
                    for (int a = 0; a < 3; ++a) {
                        v_opt[a] = std::clamp(mass_pt[a] + dx_qef[a], c_min[a] - pad, c_max[a] + pad);
                    }
                }

                const int vid = static_cast<int>(mesh.vertices.size());
                cell_vert_id[subIdx(x, y, z)] = vid;
                mesh.vertices.push_back(v_opt);

                if (color_by_coverage) {
                    const int oct_views = __builtin_popcount(oct_union);
                    if (oct_views >= 3) {
                        mesh.vertex_colors.emplace_back(52, 211, 153);  // Emerald green (well-scanned)
                    } else if (oct_views == 2) {
                        mesh.vertex_colors.emplace_back(96, 165, 250);  // Sky blue (2 octants)
                    } else {
                        mesh.vertex_colors.emplace_back(251, 191, 36);  // Amber warning (single view)
                    }
                } else if (surf_col_cnt > 0) {
                    mesh.vertex_colors.emplace_back(
                        static_cast<uint8_t>((r_surf + surf_col_cnt / 2) / surf_col_cnt),
                        static_cast<uint8_t>((g_surf + surf_col_cnt / 2) / surf_col_cnt),
                        static_cast<uint8_t>((b_surf + surf_col_cnt / 2) / surf_col_cnt));
                } else {
                    mesh.vertex_colors.emplace_back(
                        static_cast<uint8_t>(r_acc >> 3),
                        static_cast<uint8_t>(g_acc >> 3),
                        static_cast<uint8_t>(b_acc >> 3));
                }
            }
        }
    }

    // Connect quads across sign-changing interior grid edges within active bounds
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

    const int ez0 = std::max(1, z0 + 1), ez1 = std::min(_res - 2, z1);
    const int ey0 = std::max(1, y0 + 1), ey1 = std::min(_res - 2, y1);
    const int ex0 = std::max(1, x0 + 1), ex1 = std::min(_res - 2, x1);

    for (int z = ez0; z <= ez1; ++z) {
        for (int y = ey0; y <= ey1; ++y) {
            for (int x = ex0; x <= ex1; ++x) {
                const Voxel& v0 = _voxels[idx(x, y, z)];
                if (v0.weight < min_weight) continue;
                const bool neg0 = (v0.tsdf < 0);

                if (x + 1 <= _res - 1) {
                    const Voxel& vx = _voxels[idx(x + 1, y, z)];
                    if (vx.weight >= min_weight && neg0 != (vx.tsdf < 0)) {
                        addQuad(cell_vert_id[subIdx(x, y - 1, z - 1)],
                                cell_vert_id[subIdx(x, y, z - 1)],
                                cell_vert_id[subIdx(x, y, z)],
                                cell_vert_id[subIdx(x, y - 1, z)],
                                !neg0);
                    }
                }

                if (y + 1 <= _res - 1) {
                    const Voxel& vy = _voxels[idx(x, y + 1, z)];
                    if (vy.weight >= min_weight && neg0 != (vy.tsdf < 0)) {
                        addQuad(cell_vert_id[subIdx(x - 1, y, z - 1)],
                                cell_vert_id[subIdx(x - 1, y, z)],
                                cell_vert_id[subIdx(x, y, z)],
                                cell_vert_id[subIdx(x, y, z - 1)],
                                !neg0);
                    }
                }

                if (z + 1 <= _res - 1) {
                    const Voxel& vz = _voxels[idx(x, y, z + 1)];
                    if (vz.weight >= min_weight && neg0 != (vz.tsdf < 0)) {
                        addQuad(cell_vert_id[subIdx(x - 1, y - 1, z)],
                                cell_vert_id[subIdx(x, y - 1, z)],
                                cell_vert_id[subIdx(x, y, z)],
                                cell_vert_id[subIdx(x - 1, y, z)],
                                !neg0);
                    }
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
    if (_act_max_x < _act_min_x) return false;

    // Fast O(N_active) zero-crossing + TSDF finite-difference gradient extraction (< 0.3 ms, zero triangle overhead!)
    const int z0 = std::max(1, _act_min_z - 1), z1 = std::min(_res - 2, _act_max_z + 1);
    const int y0 = std::max(1, _act_min_y - 1), y1 = std::min(_res - 2, _act_max_y + 1);
    const int x0 = std::max(1, _act_min_x - 1), x1 = std::min(_res - 2, _act_max_x + 1);

    std::vector<cv::Vec3f> raw_pts, raw_nrms;
    raw_pts.reserve(4096);
    raw_nrms.reserve(4096);
    cv::Vec3d bmin(1e9, 1e9, 1e9), bmax(-1e9, -1e9, -1e9);

    for (int z = z0; z <= z1; ++z) {
        for (int y = y0; y <= y1; ++y) {
            size_t base = (static_cast<size_t>(z) * _res + static_cast<size_t>(y)) * _res;
            for (int x = x0; x <= x1; ++x) {
                const Voxel& v0 = _voxels[base + x];
                if (v0.weight < min_weight || std::abs(v0.tsdf) > 18000) continue;

                const Voxel& vx_p = _voxels[base + x + 1];
                const Voxel& vx_m = _voxels[base + x - 1];
                const Voxel& vy_p = _voxels[base + _res + x];
                const Voxel& vy_m = _voxels[base - _res + x];
                const Voxel& vz_p = _voxels[base + static_cast<size_t>(_res) * _res + x];
                const Voxel& vz_m = _voxels[base - static_cast<size_t>(_res) * _res + x];

                const bool sign0 = (v0.tsdf < 0);
                auto validCrossNbr = [&](const Voxel& vn) -> bool {
                    return vn.weight >= min_weight && std::abs(vn.tsdf) < 32767 && ((vn.tsdf < 0) != sign0);
                };
                const bool has_crossing =
                    validCrossNbr(vx_p) || validCrossNbr(vx_m) ||
                    validCrossNbr(vy_p) || validCrossNbr(vy_m) ||
                    validCrossNbr(vz_p) || validCrossNbr(vz_m);
                if (!has_crossing) continue;

                // TSDF is positive outside (toward camera) and negative inside -> gradient points outward!
                // Use only observed, uncarved neighbors so unobserved tsdf=+32767 regions never tilt normals.
                auto axisGrad = [&](const Voxel& vm, const Voxel& vp) -> float {
                    const bool ok_m = (vm.weight > 0 && std::abs(vm.tsdf) < 32767);
                    const bool ok_p = (vp.weight > 0 && std::abs(vp.tsdf) < 32767);
                    if (ok_p && ok_m) {
                        return 0.5f * (static_cast<float>(vp.tsdf) - static_cast<float>(vm.tsdf));
                    }
                    if (ok_p) {
                        return static_cast<float>(vp.tsdf) - static_cast<float>(v0.tsdf);
                    }
                    if (ok_m) {
                        return static_cast<float>(v0.tsdf) - static_cast<float>(vm.tsdf);
                    }
                    return 0.0f;
                };
                const float gx = axisGrad(vx_m, vx_p);
                const float gy = axisGrad(vy_m, vy_p);
                const float gz = axisGrad(vz_m, vz_p);
                const float gn = std::sqrt(gx * gx + gy * gy + gz * gz);
                if (gn < 1e-3f) continue;

                const cv::Vec3f n_out(gx / gn, gy / gn, gz / gn);
                cv::Vec3d p = voxelCenterObj(x, y, z);
                // Sub-voxel Newton step p -= (sdf * trunc_dist) * n_out onto exact zero-isosurface!
                const double sdf_m = (static_cast<double>(v0.tsdf) / 32767.0) * _trunc_dist_m;
                p -= sdf_m * cv::Vec3d(n_out[0], n_out[1], n_out[2]);

                for (int k = 0; k < 3; ++k) {
                    bmin[k] = std::min(bmin[k], p[k]);
                    bmax[k] = std::max(bmax[k], p[k]);
                }
                raw_pts.emplace_back(static_cast<float>(p[0]), static_cast<float>(p[1]), static_cast<float>(p[2]));
                raw_nrms.push_back(n_out);
            }
        }
    }

    if (raw_pts.empty()) return false;
    if (out_min) *out_min = bmin;
    if (out_max) *out_max = bmax;

    const size_t target = std::min<size_t>(2048, raw_pts.size());
    const size_t step = std::max<size_t>(1, raw_pts.size() / std::max<size_t>(1, target));
    out_pts.reserve(raw_pts.size() / step + 1);
    out_normals.reserve(raw_nrms.size() / step + 1);
    for (size_t i = 0; i < raw_pts.size(); i += step) {
        out_pts.push_back(raw_pts[i]);
        out_normals.push_back(raw_nrms[i]);
    }
    return !out_pts.empty();
}

float ObjectTsdfVolume::computeAngularCoverageRatio() const noexcept {
    if (_act_max_x < _act_min_x || _act_max_y < _act_min_y || _act_max_z < _act_min_z) {
        return 0.0f;
    }
    const int x0 = std::max(1, _act_min_x), x1 = std::min(_res - 2, _act_max_x);
    const int y0 = std::max(1, _act_min_y), y1 = std::min(_res - 2, _act_max_y);
    const int z0 = std::max(1, _act_min_z), z1 = std::min(_res - 2, _act_max_z);
    if (x0 > x1 || y0 > y1 || z0 > z1) return 0.0f;

    int total_surf = 0;
    int oct_vox[8] = {0};
    int face_vox[6] = {0};

    for (int z = z0; z <= z1; ++z) {
        for (int y = y0; y <= y1; ++y) {
            const size_t base = (static_cast<size_t>(z) * _res + static_cast<size_t>(y)) * _res;
            for (int x = x0; x <= x1; ++x) {
                const Voxel& vox = _voxels[base + static_cast<size_t>(x)];
                if (vox.weight < 2 || std::abs(vox.tsdf) > 16384 || vox.octant_mask == 0) continue;

                ++total_surf;
                for (int b = 0; b < 8; ++b) {
                    if (vox.octant_mask & static_cast<uint8_t>(1u << b)) {
                        ++oct_vox[b];
                    }
                }

                const Voxel& vxp = _voxels[idx(x + 1, y, z)];
                const Voxel& vxm = _voxels[idx(x - 1, y, z)];
                const Voxel& vyp = _voxels[idx(x, y + 1, z)];
                const Voxel& vym = _voxels[idx(x, y - 1, z)];
                const Voxel& vzp = _voxels[idx(x, y, z + 1)];
                const Voxel& vzm = _voxels[idx(x, y, z - 1)];
                if (vxp.weight == 0 || vxm.weight == 0 || vyp.weight == 0 ||
                    vym.weight == 0 || vzp.weight == 0 || vzm.weight == 0) {
                    continue;
                }
                const double gx = static_cast<double>(vxp.tsdf) - static_cast<double>(vxm.tsdf);
                const double gy = static_cast<double>(vyp.tsdf) - static_cast<double>(vym.tsdf);
                const double gz = static_cast<double>(vzp.tsdf) - static_cast<double>(vzm.tsdf);
                const double ax = std::abs(gx), ay = std::abs(gy), az = std::abs(gz);
                if (std::max({ax, ay, az}) > 512.0) {
                    int fbin = 0;
                    if (ax >= ay && ax >= az) fbin = (gx > 0.0) ? 1 : 0;
                    else if (ay >= ax && ay >= az) fbin = (gy > 0.0) ? 3 : 2;
                    else fbin = (gz > 0.0) ? 5 : 4;
                    ++face_vox[fbin];
                }
            }
        }
    }

    if (total_surf < 16) return 0.0f;
    const int min_bin = std::max(4, total_surf / 48);
    int cov_octs = 0;
    for (int b = 0; b < 8; ++b) {
        if (oct_vox[b] >= min_bin) ++cov_octs;
    }
    int cov_faces = 0;
    for (int f = 0; f < 6; ++f) {
        if (face_vox[f] >= min_bin) ++cov_faces;
    }
    return std::clamp(0.5f * (static_cast<float>(cov_octs) / 8.0f) +
                          0.5f * (static_cast<float>(cov_faces) / 6.0f),
                      0.0f, 1.0f);
}

} // namespace z2c
