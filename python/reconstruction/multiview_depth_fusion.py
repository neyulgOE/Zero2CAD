# -*- coding: utf-8 -*-
"""
Bước 4.5 — Pose-Guided Multi-View Depth Fusion (GPU PyTorch) cho TMVisionary 3D Studio.
Chạy sau khi đã tối ưu Pose (SubmapPGO hoặc Turntable) và ngay trước Bước 5 TSDF:
  1. Tự chọn K góc nhìn lân cận theo góc lệch camera (1.5°..20°) — hoạt động cho cả Handheld & Turntable.
  2. Backward Reprojection + Edge-Aware Bilinear Sampling + Median có cổng đồng thuận (±10mm):
     triệt nhiễu gợn sóng D435f mà không làm tù cạnh hộp hay gọt mỏng quai cốc.
  3. Forward Z-Buffer Hole Filling: bù các pixel depth==0 trong mask SAM2 bằng góc nhìn lân cận.
"""

import os as _os
_orig_affinity = _os.sched_getaffinity(0) if hasattr(_os, "sched_getaffinity") else None
if _orig_affinity:
    try:
        _os.sched_setaffinity(0, {min(_orig_affinity)})
    except Exception:
        pass
import torch
if _orig_affinity:
    try:
        _os.sched_setaffinity(0, _orig_affinity)
    except Exception:
        pass

import gc
import time
import numpy as np


def _select_pose_neighbors(
    poses_c2w: np.ndarray,
    num_neighbors: int = 6,
    min_angle_deg: float = 1.5,
    max_angle_deg: float = 20.0,
    max_trans_m: float = 0.25,
):
    """Chọn tối đa `num_neighbors` góc nhìn lân cận theo tư thế 3D cho mỗi frame.
    Ưu tiên góc lệch >= 1.5° để phá tương quan nhiễu speckle IR của D435f.
    """
    M = len(poses_c2w)
    R = poses_c2w[:, :3, :3]  # (M, 3, 3)
    t = poses_c2w[:, :3, 3]   # (M, 3)

    # Tính nhanh góc quay tương đối R_i^T R_j cho mọi cặp (i, j)
    # trace(R_i^T R_j) = sum_{a,b} R_i[a,b] * R_j[a,b]
    R_flat = R.reshape(M, 9)
    traces = np.clip(R_flat @ R_flat.T, -1.0, 3.0)
    cos_ang = np.clip(0.5 * (traces - 1.0), -1.0, 1.0)
    angles_deg = np.degrees(np.arccos(cos_ang))

    diff_t = t[:, None, :] - t[None, :, :]
    dists_m = np.linalg.norm(diff_t, axis=-1)

    neighbors = []
    for i in range(M):
        ang = angles_deg[i]
        dst = dists_m[i]
        valid = (np.arange(M) != i) & (ang <= max_angle_deg) & (dst <= max_trans_m)

        # Ưu tiên góc lệch trong [min_angle_deg, max_angle_deg]
        pref = np.nonzero(valid & (ang >= min_angle_deg))[0]
        if len(pref) > 0:
            order = pref[np.argsort(ang[pref])]
            chosen = order[:num_neighbors].tolist()
        else:
            chosen = []

        # Nếu chưa đủ K (camera di chuyển rất chậm), bổ sung thêm góc nhỏ hơn
        if len(chosen) < num_neighbors:
            rem = np.nonzero(valid & (ang < min_angle_deg))[0]
            if len(rem) > 0:
                rem_order = rem[np.argsort(ang[rem])[::-1]]  # lấy góc lớn nhất trong nhóm gần
                need = num_neighbors - len(chosen)
                chosen.extend(rem_order[:need].tolist())

        neighbors.append(chosen)
    return neighbors


@torch.inference_mode()
def fuse_multiview_depths(
    fuse_indices,
    depth_np,
    masks,
    optimized_poses,
    intrinsic,
    num_neighbors: int = 6,
    depth_tol_mm: float = 10.0,
    edge_jump_mm: float = 12.0,
    min_agree_views: int = 2,
    enable_hole_fill: bool = True,
    min_fill_views: int = 2,
    depth_scale: float = 1000.0,
):
    """Lọc trung vị đa góc nhìn & bù lỗ IR cho danh sách `fuse_indices` trên GPU.
    Trả về:
      - fused_map: dict {frame_idx: depth_uint16 (H, W)} đã lọc (không ghi đè depth_np gốc).
      - stats:     dict thống kê số pixel đã làm mịn, số lỗ IR đã bù và thời gian chạy.
    """
    t0 = time.time()
    indices = [int(idx) for idx in fuse_indices if masks[idx] is not None and depth_np[idx] is not None]
    M = len(indices)
    if M < 3:
        return {}, {"skipped": True, "reason": "too_few_frames"}

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    K_mat = np.asarray(intrinsic.intrinsic_matrix, dtype=np.float64)
    fx, fy, cx, cy = float(K_mat[0, 0]), float(K_mat[1, 1]), float(K_mat[0, 2]), float(K_mat[1, 2])

    depth_tol_m = float(depth_tol_mm) / 1000.0
    edge_jump_m = float(edge_jump_mm) / 1000.0

    poses_c2w_np = np.stack([np.asarray(optimized_poses[idx], dtype=np.float64) for idx in indices], axis=0)
    poses_w2c_np = np.linalg.inv(poses_c2w_np)
    nbr_lists = _select_pose_neighbors(poses_c2w_np, num_neighbors=num_neighbors)

    # Nạp toàn bộ depth_m và mask của các fuse_indices lên GPU (M=260 ~ 400MB VRAM)
    depths_stack = np.stack([depth_np[idx].astype(np.float32) / float(depth_scale) for idx in indices], axis=0)
    masks_stack = np.stack([(masks[idx] > 0) for idx in indices], axis=0)

    depth_all = torch.from_numpy(depths_stack).to(device)  # (M, H, W) float32
    mask_all = torch.from_numpy(masks_stack).to(device)    # (M, H, W) bool
    T_c2w_all = torch.from_numpy(poses_c2w_np.astype(np.float32)).to(device)  # (M, 4, 4)
    T_w2c_all = torch.from_numpy(poses_w2c_np.astype(np.float32)).to(device)  # (M, 4, 4)
    _, H, W = depth_all.shape

    fused_map = {}
    total_valid_px = 0
    total_smoothed_px = 0
    total_filled_px = 0
    abs_deltas_mm = []

    for i in range(M):
        orig_idx = indices[i]
        nbrs = nbr_lists[i]
        d_i = depth_all[i]
        m_i = mask_all[i]

        if not nbrs:
            fused_map[orig_idx] = depth_np[orig_idx].copy()
            continue

        fused_i = d_i.clone()
        nbr_t = torch.tensor(nbrs, dtype=torch.long, device=device)
        K_n = len(nbrs)

        # Ma trận biến đổi tương đối giữa camera i và K_n camera lân cận
        T_i2j = torch.bmm(T_w2c_all[nbr_t], T_c2w_all[i].unsqueeze(0).expand(K_n, -1, -1))
        T_j2i = torch.bmm(T_w2c_all[i].unsqueeze(0).expand(K_n, -1, -1), T_c2w_all[nbr_t])
        R_i2j, t_i2j = T_i2j[:, :3, :3], T_i2j[:, :3, 3]
        R_j2i, t_j2i = T_j2i[:, :3, :3], T_j2i[:, :3, 3]

        # ── 1. Backward Reprojection + Edge-Aware Bilinear Median cho pixel hợp lệ ──
        valid_mask = m_i & (d_i > 0.05) & (d_i < 2.0)
        vs, us = torch.nonzero(valid_mask, as_tuple=True)
        n_valid = int(vs.numel())
        total_valid_px += n_valid

        z_obj_lo, z_obj_hi = 0.05, 2.0
        if n_valid > 0:
            z_i = d_i[vs, us]  # (N,)
            z_obj_lo = max(0.05, float(torch.quantile(z_i, 0.01).item()) - 0.03)
            z_obj_hi = min(2.0, float(torch.quantile(z_i, 0.99).item()) + 0.03)

            x_i = (us.float() - cx) * z_i / fx
            y_i = (vs.float() - cy) * z_i / fy
            p_i = torch.stack([x_i, y_i, z_i], dim=1)  # (N, 3)

            # Chiếu sang K_n camera lân cận: (K_n, N, 3)
            p_j = torch.einsum("krc,nc->knr", R_i2j, p_i) + t_i2j[:, None, :]
            z_j = p_j[:, :, 2]
            z_j_safe = torch.clamp(z_j, min=1e-4)
            u_f = p_j[:, :, 0] * fx / z_j_safe + cx
            v_f = p_j[:, :, 1] * fy / z_j_safe + cy

            in_bounds = (z_j > 0.05) & (u_f >= 0.0) & (u_f <= W - 1.001) & (v_f >= 0.0) & (v_f <= H - 1.001)
            u0 = torch.clamp(torch.floor(u_f).long(), 0, W - 2)
            v0 = torch.clamp(torch.floor(v_f).long(), 0, H - 2)
            du = torch.clamp(u_f - u0.float(), 0.0, 1.0)
            dv = torch.clamp(v_f - v0.float(), 0.0, 1.0)

            nbr_col = nbr_t.view(K_n, 1)
            d00 = depth_all[nbr_col, v0, u0]
            d01 = depth_all[nbr_col, v0, u0 + 1]
            d10 = depth_all[nbr_col, v0 + 1, u0]
            d11 = depth_all[nbr_col, v0 + 1, u0 + 1]
            m00 = mask_all[nbr_col, v0, u0]
            m01 = mask_all[nbr_col, v0, u0 + 1]
            m10 = mask_all[nbr_col, v0 + 1, u0]
            m11 = mask_all[nbr_col, v0 + 1, u0 + 1]

            all_4_ok = m00 & m01 & m10 & m11 & (d00 > 0.05) & (d01 > 0.05) & (d10 > 0.05) & (d11 > 0.05)
            d_min4 = torch.minimum(torch.minimum(d00, d01), torch.minimum(d10, d11))
            d_max4 = torch.maximum(torch.maximum(d00, d01), torch.maximum(d10, d11))
            smooth_patch = all_4_ok & ((d_max4 - d_min4) <= edge_jump_m)

            d_bilin = (1.0 - dv) * ((1.0 - du) * d00 + du * d01) + dv * ((1.0 - du) * d10 + du * d11)

            u_nn = torch.clamp(torch.round(u_f).long(), 0, W - 1)
            v_nn = torch.clamp(torch.round(v_f).long(), 0, H - 1)
            d_nn = depth_all[nbr_col, v_nn, u_nn]
            m_nn = mask_all[nbr_col, v_nn, u_nn]

            d_samp = torch.where(smooth_patch, d_bilin, d_nn)
            m_samp = torch.where(smooth_patch, torch.ones_like(m_nn), m_nn)
            valid_samp = in_bounds & m_samp & (d_samp > 0.05)

            # Kiểm tra đồng thuận hình học tại camera lân cận j
            consistent = valid_samp & (torch.abs(d_samp - z_j) <= depth_tol_m)

            # Quy đổi độ sâu d_samp của góc nhìn j về hệ tọa độ camera i dọc theo tia (u_f, v_f)
            scale = torch.where(consistent, d_samp / z_j_safe, torch.ones_like(z_j_safe))
            p_j_prime = p_j * scale.unsqueeze(-1)
            z_back = torch.einsum("kc,knc->kn", R_j2i[:, 2, :], p_j_prime) + t_j2i[:, 2:3]
            consistent = consistent & (torch.abs(z_back - z_i.unsqueeze(0)) <= depth_tol_m)

            agree_cnt = consistent.sum(dim=0)  # (N,)
            enough = agree_cnt >= int(min_agree_views)

            if torch.any(enough):
                nbr_vals = torch.where(consistent, z_back, torch.nan)
                samples = torch.cat([z_i.unsqueeze(0), nbr_vals], dim=0)  # (K_n + 1, N)
                z_med = torch.nanmedian(samples, dim=0).values
                z_new = torch.where(enough & (~torch.isnan(z_med)), z_med, z_i)

                fused_i[vs, us] = z_new
                n_sm = int(enough.sum().item())
                total_smoothed_px += n_sm
                abs_deltas_mm.append(float(torch.abs(z_new[enough] - z_i[enough]).mean().item()) * 1000.0)

        # ── 2. Forward Z-Buffer Hole Filling cho pixel depth == 0 trong mask SAM2 ──
        if enable_hole_fill and n_valid > 0:
            hole_mask = m_i & (d_i <= 0.05)
            hole_vs, hole_us = torch.nonzero(hole_mask, as_tuple=True)
            n_holes = int(hole_vs.numel())

            if n_holes > 0:
                hole_id_img = torch.full((H, W), -1, dtype=torch.long, device=device)
                hole_id_img[hole_vs, hole_us] = torch.arange(n_holes, dtype=torch.long, device=device)
                hole_z_buf = torch.full((K_n, n_holes), float("nan"), dtype=torch.float32, device=device)

                for k_loc in range(K_n):
                    j_idx = nbrs[k_loc]
                    d_j = depth_all[j_idx]
                    m_j = mask_all[j_idx]
                    vj, uj = torch.nonzero(m_j & (d_j > 0.05) & (d_j < 2.0), as_tuple=True)
                    if vj.numel() == 0:
                        continue

                    zj = d_j[vj, uj]
                    pj = torch.stack([(uj.float() - cx) * zj / fx, (vj.float() - cy) * zj / fy, zj], dim=1)
                    pi_from_j = pj @ R_j2i[k_loc].T + t_j2i[k_loc]
                    z_proj = pi_from_j[:, 2]
                    z_safe = torch.clamp(z_proj, min=1e-4)
                    ui_proj = torch.round(pi_from_j[:, 0] * fx / z_safe + cx).long()
                    vi_proj = torch.round(pi_from_j[:, 1] * fy / z_safe + cy).long()

                    in_b = (z_proj >= z_obj_lo) & (z_proj <= z_obj_hi) & (ui_proj >= 0) & (ui_proj < W) & (vi_proj >= 0) & (vi_proj < H)
                    if not torch.any(in_b):
                        continue

                    ui_b, vi_b, zp_b = ui_proj[in_b], vi_proj[in_b], z_proj[in_b]
                    h_ids = hole_id_img[vi_b, ui_b]
                    hit = h_ids >= 0
                    if not torch.any(hit):
                        continue

                    h_ids = h_ids[hit]
                    zp_b = zp_b[hit]
                    # Sắp xếp giảm dần theo z_proj để điểm gần nhất (z nhỏ nhất) ghi đè sau cùng (Z-buffer)
                    order = torch.argsort(zp_b, descending=True)
                    hole_z_buf[k_loc, h_ids[order]] = zp_b[order]

                valid_hits = ~torch.isnan(hole_z_buf)
                hit_cnt = valid_hits.sum(dim=0)
                cand_fill = hit_cnt >= int(min_fill_views)
                if torch.any(cand_fill):
                    z_fill_med = torch.nanmedian(hole_z_buf[:, cand_fill], dim=0).values
                    agree_fill = (torch.abs(hole_z_buf[:, cand_fill] - z_fill_med.unsqueeze(0)) <= depth_tol_m).sum(dim=0)
                    ok_fill = (agree_fill >= int(min_fill_views)) & (~torch.isnan(z_fill_med))
                    if torch.any(ok_fill):
                        cand_ids = torch.nonzero(cand_fill, as_tuple=True)[0][ok_fill]
                        fused_i[hole_vs[cand_ids], hole_us[cand_ids]] = z_fill_med[ok_fill]
                        total_filled_px += int(cand_ids.numel())

        fused_u16 = np.clip(np.rint(fused_i.cpu().numpy() * float(depth_scale)), 0, 65535).astype(np.uint16)
        fused_map[orig_idx] = fused_u16

    del depth_all, mask_all, T_c2w_all, T_w2c_all
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return fused_map, {
        "device": str(device),
        "frames": M,
        "neighbors": int(num_neighbors),
        "depth_tol_mm": float(depth_tol_mm),
        "smoothed_pct": round(100.0 * total_smoothed_px / max(total_valid_px, 1), 2),
        "mean_delta_mm": round(float(np.mean(abs_deltas_mm)), 3) if abs_deltas_mm else 0.0,
        "ir_holes_filled_px": int(total_filled_px),
        "time_s": round(time.time() - t0, 2),
    }
