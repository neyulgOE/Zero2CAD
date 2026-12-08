# -*- coding: utf-8 -*-
"""Global SfM Pose Estimator (SuperPoint + LightGlue -> pycolmap GLOMAP + D435f Scale Alignment).

Replaces sequential RGB-D Odometry + SubmapPGO for Handheld scans:
  - Extracts SuperPoint features on evenly spaced keyframes (~80-100 views).
  - Matches temporal neighbors + top-k global visual neighbors with LightGlue on GPU.
  - Solves global camera poses with pycolmap.global_mapping (GLOMAP) with locked PINHOLE K.
  - Locks metric millimeter scale via median D435f depth ratio on reliable [0.25m, 0.85m] pixels.
"""

import v2_env  # noqa: F401

import os
import shutil
import tempfile
import time
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch


def estimate_handheld_poses_sfm(
    color_np: List[np.ndarray],
    depth_np: List[np.ndarray],
    filenames: List[str],
    intrinsic_o3d,
    depth_scale: float = 1000.0,
    target_keyframes: int = 90,
    max_keypoints: int = 2048,
    topk_global: int = 12,
    min_matches: int = 20,
    min_registered_ratio: float = 0.60,
    image_dir: Optional[str] = None,
    object_masks: Optional[List[Optional[np.ndarray]]] = None,
) -> Tuple[Optional[List[np.ndarray]], List[int], Dict[str, object]]:
    """Estimate metric 6-DoF c2w poses for Handheld scans using LightGlue + pycolmap GLOMAP.

    Returns:
        (optimized_poses, registered_indices, diagnostics)
        If pycolmap/lightglue is unavailable or registration fails, returns (None, [], diag).
    """
    t0 = time.perf_counter()
    try:
        import pycolmap
        from lightglue import LightGlue, SuperPoint
    except Exception as exc:
        return None, [], {"ok": False, "reason": f"missing_dependency: {exc}"}

    n_frames = len(color_np)
    if n_frames < 6:
        return None, [], {"ok": False, "reason": "too_few_frames"}

    step = max(1, n_frames // max(1, target_keyframes))
    kf_indices = list(range(0, n_frames, step))
    if (n_frames - 1) not in kf_indices:
        kf_indices.append(n_frames - 1)
    N = len(kf_indices)

    K = intrinsic_o3d.intrinsic_matrix
    fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
    H, W = color_np[0].shape[:2]

    print(f"   [SfM-GLOMAP] Extracting SuperPoint on {N}/{n_frames} keyframes (step={step})...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t_ext0 = time.perf_counter()
    extractor = SuperPoint(max_num_keypoints=max_keypoints).eval().to(device)
    matcher = LightGlue(features="superpoint", depth_confidence=0.9, width_confidence=0.95).eval().to(device)

    feats_cpu = []
    global_descs = []
    with torch.inference_mode():
        for idx in kf_indices:
            rgb = cv2.cvtColor(color_np[idx], cv2.COLOR_BGR2RGB)
            img_t = torch.from_numpy(rgb).permute(2, 0, 1).float().div_(255.0).to(device)
            feat = extractor.extract(img_t)
            f_cpu = {k: v.detach().cpu() for k, v in feat.items()}
            if object_masks is not None and idx < len(object_masks) and object_masks[idx] is not None:
                m_obj = object_masks[idx]
                kpts_xy = f_cpu["keypoints"][0].numpy()
                n_kp = int(kpts_xy.shape[0])
                if n_kp > 0:
                    xs = np.clip(np.round(kpts_xy[:, 0]).astype(np.int64), 0, m_obj.shape[1] - 1)
                    ys = np.clip(np.round(kpts_xy[:, 1]).astype(np.int64), 0, m_obj.shape[0] - 1)
                    keep = torch.from_numpy(m_obj[ys, xs] > 0)
                    for k, v in list(f_cpu.items()):
                        if isinstance(v, torch.Tensor) and v.ndim >= 2 and v.shape[1] == n_kp and k != "image_size":
                            f_cpu[k] = v[:, keep]
            feats_cpu.append(f_cpu)
            desc = f_cpu["descriptors"][0]
            if desc.shape[0] > 0:
                g = desc.mean(dim=0)
                g = g / (g.norm() + 1e-8)
            else:
                g = torch.zeros(desc.shape[-1], dtype=desc.dtype)
            global_descs.append(g.numpy())
    t_extract = time.perf_counter() - t_ext0

    # Candidate pairs: local temporal window + top-k global retrieval
    G = np.stack(global_descs, axis=0)
    sim = G @ G.T
    np.fill_diagonal(sim, -1.0)

    pair_set = set()
    for i in range(N):
        for off in (1, 2, 3, 5, 8):
            if i + off < N:
                pair_set.add((i, i + off))
        nbrs = np.argsort(-sim[i])[:topk_global]
        for j in nbrs:
            a, b = (i, int(j)) if i < int(j) else (int(j), i)
            if a != b:
                pair_set.add((a, b))
    pairs = sorted(pair_set)

    work_dir = tempfile.mkdtemp(prefix="tmv_sfm_")
    db_path = os.path.join(work_dir, "database.db")
    pairs_txt = os.path.join(work_dir, "pairs.txt")
    sparse_dir = os.path.join(work_dir, "sparse")
    os.makedirs(sparse_dir, exist_ok=True)
    img_root = image_dir if (image_dir and os.path.isdir(image_dir)) else work_dir

    t_match0 = time.perf_counter()
    db = pycolmap.Database.open(db_path)
    cam = pycolmap.Camera(model="PINHOLE", width=int(W), height=int(H), params=[fx, fy, cx, cy])
    cam_id = db.write_camera(cam)

    kf_names = [filenames[idx] for idx in kf_indices]
    img_ids = []
    for i, fn in enumerate(kf_names):
        img_id = db.write_image(pycolmap.Image(name=fn, camera_id=cam_id))
        img_ids.append(img_id)
        kpts = feats_cpu[i]["keypoints"][0].numpy().astype(np.float32)
        db.write_keypoints(img_id, kpts)

    matched_pairs = []
    with torch.inference_mode():
        for a, b in pairs:
            if feats_cpu[a]["keypoints"].shape[1] < min_matches or feats_cpu[b]["keypoints"].shape[1] < min_matches:
                continue
            fa = {k: v.to(device) for k, v in feats_cpu[a].items()}
            fb = {k: v.to(device) for k, v in feats_cpu[b].items()}
            out = matcher({"image0": fa, "image1": fb})
            m0 = out["matches0"][0].detach().cpu().numpy()
            valid = m0 > -1
            if int(np.count_nonzero(valid)) >= min_matches:
                idx0 = np.where(valid)[0].astype(np.uint32)
                idx1 = m0[valid].astype(np.uint32)
                db.write_matches(img_ids[a], img_ids[b], np.stack([idx0, idx1], axis=1))
                matched_pairs.append((kf_names[a], kf_names[b]))

    db.close()
    v2_env.release_vram(extractor, matcher)
    t_match = time.perf_counter() - t_match0
    print(f"   [SfM-GLOMAP] SuperPoint={t_extract:.1f}s | LightGlue={t_match:.1f}s ({len(matched_pairs)}/{len(pairs)} pairs)")

    if len(matched_pairs) < max(5, N // 2):
        shutil.rmtree(work_dir, ignore_errors=True)
        return None, [], {"ok": False, "reason": "insufficient_matched_pairs", "matched_pairs": len(matched_pairs)}

    with open(pairs_txt, "w", encoding="utf-8") as f:
        for fn1, fn2 in matched_pairs:
            f.write(f"{fn1} {fn2}\n")

    t_sfm0 = time.perf_counter()
    try:
        pycolmap.verify_matches(db_path, pairs_txt)
        recons = None
        if hasattr(pycolmap, "global_mapping"):
            g_opts = pycolmap.GlobalPipelineOptions()
            g_opts.mapper.bundle_adjustment.refine_focal_length = False
            g_opts.mapper.bundle_adjustment.refine_principal_point = False
            g_opts.mapper.bundle_adjustment.refine_extra_params = False
            recons = pycolmap.global_mapping(db_path, img_root, sparse_dir, g_opts)
        if not recons:
            i_opts = pycolmap.IncrementalPipelineOptions()
            i_opts.ba_refine_focal_length = False
            i_opts.ba_refine_principal_point = False
            i_opts.ba_refine_extra_params = False
            recons = pycolmap.incremental_mapping(db_path, img_root, sparse_dir, i_opts)
    except Exception as exc:
        shutil.rmtree(work_dir, ignore_errors=True)
        return None, [], {"ok": False, "reason": f"sfm_exception: {exc}"}
    t_sfm = time.perf_counter() - t_sfm0

    if not recons:
        shutil.rmtree(work_dir, ignore_errors=True)
        return None, [], {"ok": False, "reason": "empty_reconstruction"}

    best_id = max(recons.keys(), key=lambda k: recons[k].num_reg_images())
    rec = recons[best_id]
    reg_count = int(rec.num_reg_images())
    reg_ratio = reg_count / float(max(1, N))
    reproj_err = float(rec.compute_mean_reprojection_error())

    if reg_ratio < min_registered_ratio or reg_count < 6:
        shutil.rmtree(work_dir, ignore_errors=True)
        return None, [], {
            "ok": False,
            "reason": f"low_registration ({reg_count}/{N})",
            "registered": reg_count,
            "total_kf": N,
        }

    # Metric scale alignment via D435f depth in [0.25m, 0.85m]
    fn_to_idx = {filenames[idx]: idx for idx in kf_indices}
    raw_c2w: Dict[int, np.ndarray] = {}
    ratios = []

    for _, img in rec.images.items():
        if not img.has_pose:
            continue
        orig_idx = fn_to_idx.get(img.name)
        if orig_idx is None:
            continue
        cfw = img.cam_from_world()
        R_w2c = cfw.rotation.matrix()
        t_w2c = cfw.translation
        w2c = np.eye(4, dtype=np.float64)
        w2c[:3, :3] = R_w2c
        w2c[:3, 3] = t_w2c
        raw_c2w[orig_idx] = np.linalg.inv(w2c)

        depth_m = depth_np[orig_idx].astype(np.float32) / float(depth_scale)
        for p2d in img.points2D:
            if not p2d.has_point3D():
                continue
            p3d = rec.points3D[p2d.point3D_id]
            pc = R_w2c @ p3d.xyz + t_w2c
            z_sfm = float(pc[2])
            if z_sfm <= 1e-3:
                continue
            u, v = int(round(p2d.xy[0])), int(round(p2d.xy[1]))
            if 1 <= u < W - 1 and 1 <= v < H - 1:
                patch = depth_m[v - 1 : v + 2, u - 1 : u + 2]
                valid_d = patch[(patch >= 0.25) & (patch <= 0.85)]
                if len(valid_d) >= 5:
                    ratios.append(float(np.median(valid_d)) / z_sfm)

    shutil.rmtree(work_dir, ignore_errors=True)

    if len(ratios) < 50:
        return None, [], {"ok": False, "reason": f"insufficient_scale_samples ({len(ratios)})"}

    ratios_np = np.asarray(ratios, dtype=np.float64)
    scale = float(np.median(ratios_np))
    rel_mad_pct = 100.0 * float(np.median(np.abs(ratios_np - scale))) / max(scale, 1e-8)

    sorted_reg = sorted(raw_c2w.keys())
    T0 = raw_c2w[sorted_reg[0]].copy()
    T0[:3, 3] *= scale
    T0_inv = np.linalg.inv(T0)

    optimized_poses = [np.eye(4, dtype=np.float64) for _ in range(n_frames)]
    for idx in sorted_reg:
        T = raw_c2w[idx].copy()
        T[:3, 3] *= scale
        optimized_poses[idx] = T0_inv @ T

    t_total = time.perf_counter() - t0
    print(
        f"   [SfM-GLOMAP] Done in {t_total:.1f}s (SfM={t_sfm:.1f}s) | "
        f"registered={reg_count}/{N} | reproj={reproj_err:.3f}px | "
        f"scale={scale:.5f} (rel_MAD={rel_mad_pct:.2f}%)"
    )

    diag = {
        "ok": True,
        "backend": "glomap_sfm",
        "registered": reg_count,
        "total_kf": N,
        "points3D": int(rec.num_points3D()),
        "mean_reproj_err_px": round(reproj_err, 4),
        "scale": round(scale, 6),
        "rel_mad_pct": round(rel_mad_pct, 3),
        "elapsed_sec": round(t_total, 2),
        "components": [reg_count],
        "accepted_loop_edges": len(matched_pairs),
    }
    return optimized_poses, sorted_reg, diag
