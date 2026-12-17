#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Sequential-GPU Smart Multi-View & Multi-Pass 3D Object Reconstructor.

Designed for Zero-Click Auto-Snap sessions (Pass 1 top/sides + Pass 2 flipped bottom)
as well as raw RGB-D recording folders, keeping Peak VRAM < 2.0 GB on RTX 4060 8GB:
  Stage 1: SAM2ImagePredictor precision mask + tabletop removal + gripping-hand peel -> unload SAM2
  Stage 2: SuperPoint + all-pairs LightGlue (Hybrid Scene/Object + Lab chromatic guard) -> unload SP/LG
  Stage 3: Multi-scale ICP Pose Graph + Flip-Prior Multi-Start Cross-Pass Merger
  Stage 4: ScalableTSDFVolume fusion + Z-up alignment + exact 3D geometric OBB centering
"""

import v2_env  # noqa: F401 - AMD Ryzen TSC guard must run before torch

import argparse
from collections import deque
import gc
import json
import math
import os
import sys
import time
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import open3d as o3d
import torch

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from depth_filter import DepthPreFilter  # noqa: E402
from cuboid_solver import detect_and_solve_cuboid  # noqa: E402
from recon_quality_gate import (  # noqa: E402
    evaluate_and_finalize_quality_report as _evaluate_and_finalize_quality_report,
    evaluate_mesh_surface_observations as _evaluate_mesh_surface_observations,
)


def _resolve_weight_file(filename: str) -> str:
    repo_root = os.path.abspath(os.path.join(SCRIPT_DIR, "..", ".."))
    candidates = [
        filename,
        os.path.join(SCRIPT_DIR, filename),
        os.path.join(repo_root, filename),
        os.path.join(repo_root, "weights", filename),
        os.path.join(repo_root, "models", filename),
        os.path.join(repo_root, "..", "TMVisionaryViewerApp", filename),
        os.path.join(repo_root, "..", "TMVisionaryViewerApp", "weights", filename),
    ]
    for c in candidates:
        ac = os.path.abspath(c)
        if os.path.isfile(ac):
            return ac
    return filename


def _box_iou(a, b) -> float:
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0, ix1 - ix0), max(0, iy1 - iy0)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    ua = max(1, (a[2] - a[0]) * (a[3] - a[1])) + max(1, (b[2] - b[0]) * (b[3] - b[1])) - inter
    return float(inter) / float(max(1, ua))


def _box_overlap_frac_of_a(a, b) -> float:
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0, ix1 - ix0), max(0, iy1 - iy0)
    return float(iw * ih) / float(max(1, (a[2] - a[0]) * (a[3] - a[1])))


def _detect_yolo_targets(
    color_np: List[np.ndarray],
    depth_np: List[np.ndarray],
    depth_scale: float,
    K: Optional[np.ndarray] = None,
    metas: Optional[List[dict]] = None,
):
    """Detect consistent foreground object boxes & hand boxes with YOLOWorld, then free VRAM immediately."""
    n = len(color_np)
    target_boxes: List[Optional[List[int]]] = [None] * n
    hand_boxes_all: List[List[List[int]]] = [[] for _ in range(n)]
    hand_overlaps: List[float] = [0.0] * n
    target_confs: List[float] = [0.0] * n
    try:
        from ultralytics import YOLOWorld
        ckpt = _resolve_weight_file("yolov8s-world.pt")
        if not os.path.isfile(ckpt):
            return target_boxes, hand_boxes_all, hand_overlaps, target_confs
        yolo = YOLOWorld(ckpt)
        yolo.set_classes([
            "object, cup, mug, bottle, can, bowl, plush toy, stuffed animal, doll, mechanical part, bracket, tool, box, cube",
            "human hand, fingers, arm, person",
            "keyboard, laptop, monitor",
        ])
    except Exception as exc:
        print(f"   [YOLOWorld] Unavailable ({exc}); falling back to geometric priors.")
        return target_boxes, hand_boxes_all, hand_overlaps, target_confs

    h, w = color_np[0].shape[:2]
    fx, fy, cx, cy = (float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])) if K is not None else (615.0, 615.0, w * 0.5, h * 0.5)
    xs_g = np.arange(w, dtype=np.float32)[None, :]
    ys_g = np.arange(h, dtype=np.float32)[:, None]

    per_frame_cands = []
    close_z_samples = []
    for i, (bgr, dep) in enumerate(zip(color_np, depth_np)):
        if metas is not None and i < len(metas) and "has_table" in metas[i]:
            has_tbl = bool(metas[i]["has_table"])
            pl = metas[i]["plane_abcd"]
        elif K is not None:
            has_tbl, pl = _fit_table_plane_fast(dep, K, depth_scale)
        else:
            has_tbl, pl = False, None

        res = yolo(bgr, conf=0.12, verbose=False)[0]
        cands, hands, clutters = [], [], []
        if res.boxes is not None:
            for cls_t, cf_t, b_t in zip(res.boxes.cls, res.boxes.conf, res.boxes.xyxy):
                cid, cf = int(cls_t), float(cf_t)
                x0, y0, x1, y1 = [int(round(v)) for v in b_t.cpu().numpy()]
                x0, y0 = max(0, x0), max(0, y0)
                x1, y1 = min(w - 1, x1), min(h - 1, y1)
                area = (x1 - x0) * (y1 - y0)
                if cid == 1:
                    hands.append([x0, y0, x1, y1])
                elif cid == 2:
                    clutters.append([x0, y0, x1, y1])
                elif cid == 0 and cf >= 0.18 and 2000 <= area <= int(0.45 * w * h):
                    roi_d = dep[y0:y1, x0:x1].astype(np.float32) / float(depth_scale)
                    vd_mask = (roi_d >= 0.14) & (roi_d <= 0.72)
                    vd = roi_d[vd_mask]
                    if len(vd) < 350:
                        continue
                    if has_tbl and pl is not None:
                        rx = (xs_g[0, x0:x1][None, :] - cx) * roi_d / fx
                        ry = (ys_g[y0:y1, 0][:, None] - cy) * roi_d / fy
                        height = pl[0] * rx + pl[1] * ry + pl[2] * roi_d + pl[3]
                        elev_px = int(np.count_nonzero(vd_mask & (height >= 0.010) & (height <= 0.35)))
                        if elev_px < 250:
                            continue
                    z_med = float(np.median(vd))
                    # Guard against locking onto the user's torso/wall or a keyboard/mouse
                    if any(_box_iou([x0, y0, x1, y1], cb) > 0.45 for cb in clutters):
                        continue
                    cands.append(([x0, y0, x1, y1], cf, z_med))
                    if cf >= 0.25 and z_med <= 0.58:
                        close_z_samples.append(z_med)
        hand_boxes_all[i] = hands
        per_frame_cands.append((cands, hands))

    del yolo
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    z_sess = float(np.median(close_z_samples)) if close_z_samples else 0.30
    for i, (cands, hands) in enumerate(per_frame_cands):
        best_b, best_sc, best_ov, best_cf = None, -1.0, 0.0, 0.0
        for box, cf, z_med in cands:
            if abs(z_med - z_sess) > 0.24:
                continue
            ov = max((_box_overlap_frac_of_a(box, hb) for hb in hands), default=0.0)
            sc = cf * (0.28 / max(0.18, z_med)) * (1.0 - 0.35 * min(1.0, ov))
            if sc > best_sc:
                best_sc = sc
                best_b = box
                best_ov = ov
                best_cf = cf
        target_boxes[i] = best_b
        hand_overlaps[i] = best_ov
        target_confs[i] = best_cf
    return target_boxes, hand_boxes_all, hand_overlaps, target_confs


def _keep_largest_2d_component(mask_u8: np.ndarray, min_px: int = 300) -> Optional[np.ndarray]:
    if mask_u8 is None:
        return None
    bw = (mask_u8 > 0).astype(np.uint8)
    num, labels, stats, _ = cv2.connectedComponentsWithStats(bw, connectivity=8)
    if num <= 1:
        return bw if int(np.count_nonzero(bw)) >= min_px else None
    areas = stats[1:, cv2.CC_STAT_AREA]
    best_id = int(np.argmax(areas)) + 1
    if int(stats[best_id, cv2.CC_STAT_AREA]) < min_px:
        return None
    return (labels == best_id).astype(np.uint8)


def _fit_table_plane_fast(depth_mm: np.ndarray, K: np.ndarray, depth_scale: float) -> Tuple[bool, np.ndarray]:
    """Fast vectorized RANSAC plane fit returning (has_table, abcd_toward_camera)."""
    h, w = depth_mm.shape
    ds = 4
    d_sub = depth_mm[h // 10 : h - h // 20 : ds, w // 14 : w - w // 14 : ds].astype(np.float32) / float(depth_scale)
    ys = np.arange(h // 10, h - h // 20, ds, dtype=np.float32)[:, None]
    xs = np.arange(w // 14, w - w // 14, ds, dtype=np.float32)[None, :]
    fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
    valid = (d_sub >= 0.14) & (d_sub <= 1.15)
    if int(np.count_nonzero(valid)) < 120:
        return False, np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float64)

    X = ((xs - cx) * d_sub / fx)[valid]
    Y = ((ys - cy) * d_sub / fy)[valid]
    Z = d_sub[valid]
    pts = np.stack([X, Y, Z], axis=1).astype(np.float64)
    n_pts = len(pts)

    rng = np.random.default_rng(42)
    best_cnt = 0
    best_inl = None
    for _ in range(64):
        idx = rng.choice(n_pts, size=3, replace=False)
        p0, p1, p2 = pts[idx[0]], pts[idx[1]], pts[idx[2]]
        n = np.cross(p1 - p0, p2 - p0)
        nn = float(np.linalg.norm(n))
        if nn < 1e-5:
            continue
        n /= nn
        d = -float(np.dot(n, p0))
        if d < 0.0:
            n = -n
            d = -d
        if n[1] > 0.10:
            continue
        s_val = pts @ n + d
        behind_cnt = int(np.count_nonzero(s_val < -0.025))
        if behind_cnt > max(45, int(0.18 * n_pts)):
            continue
        if n[1] > -0.32 and abs(n[2]) > 0.82 and behind_cnt > max(20, int(0.08 * n_pts)):
            continue
        inl = np.abs(s_val) < 0.009
        cnt = int(np.count_nonzero(inl))
        if cnt > best_cnt:
            best_cnt = cnt
            best_inl = inl

    if best_inl is None or best_cnt < max(80, int(0.18 * n_pts)):
        return False, np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float64)

    in_pts = pts[best_inl]
    mean = in_pts.mean(axis=0)
    _, _, vt = np.linalg.svd(in_pts - mean, full_matrices=False)
    n = vt[-1]
    n /= np.linalg.norm(n)
    d = -float(np.dot(n, mean))
    if d < 0.0:
        n = -n
        d = -d
    return True, np.array([n[0], n[1], n[2], d], dtype=np.float64)


def _filter_through_holes_mask(
    mask_u8: np.ndarray,
    bgr_img: np.ndarray,
    z_m: np.ndarray,
    has_table: bool,
    plane_abcd: np.ndarray,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
) -> np.ndarray:
    """Fill IR-dropout / cup-floor holes inside mask while keeping genuine topological through-holes open."""
    bw = (mask_u8 > 0).astype(np.uint8)
    fg_px = int(np.count_nonzero(bw))
    if fg_px < 60:
        return bw

    h, w = bw.shape
    padded = np.zeros((h + 2, w + 2), dtype=np.uint8)
    padded[1:-1, 1:-1] = bw
    inv = ((padded == 0).astype(np.uint8)) * 255
    cv2.floodFill(inv, None, (0, 0), 0)
    holes = (inv[1:-1, 1:-1] > 0).astype(np.uint8)
    hole_tot = int(np.count_nonzero(holes))
    if hole_tot == 0 or hole_tot >= int(0.38 * fg_px):
        return bw

    lab = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2Lab).astype(np.float32)
    ext_dil = cv2.dilate(bw, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
    ext_in = cv2.dilate(bw, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    ext_ring = (ext_dil > 0) & (ext_in == 0)
    bg_lab = np.median(lab[ext_ring], axis=0) if int(np.count_nonzero(ext_ring)) >= 20 else np.array([128.0, 128.0, 128.0])

    xs = np.arange(w, dtype=np.float32)[None, :]
    ys = np.arange(h, dtype=np.float32)[:, None]
    if has_table:
        X = (xs - np.float32(cx)) * z_m / np.float32(fx)
        Y = (ys - np.float32(cy)) * z_m / np.float32(fy)
        h_tbl = plane_abcd[0] * X + plane_abcd[1] * Y + plane_abcd[2] * z_m + plane_abcd[3]
    else:
        h_tbl = None

    num_h, h_labels, stats, _ = cv2.connectedComponentsWithStats(holes, connectivity=8)
    k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    out = bw.copy()

    for hid in range(1, num_h):
        h_area = int(stats[hid, cv2.CC_STAT_AREA])
        h_comp = h_labels == hid
        if h_area <= 5:
            out[h_comp] = 1
            continue

        h_ring = (cv2.dilate(h_comp.astype(np.uint8), k5) > 0) & (bw > 0)
        rz_ring = z_m[h_ring & (z_m >= 0.10) & (z_m <= 1.25)]
        if len(rz_ring) == 0:
            continue
        z_ring_med = float(np.median(rz_ring))
        h_ring_p25 = (
            float(np.percentile(h_tbl[h_ring & (z_m >= 0.10) & (z_m <= 1.25)], 25))
            if (has_table and h_tbl is not None)
            else 0.02
        )

        zh = z_m[h_comp]
        zero_ir = int(np.count_nonzero(zh <= 0.05))
        far_bg = int(np.count_nonzero(zh > z_ring_med + 0.025))
        near_surf = int(np.count_nonzero((zh > 0.05) & (np.abs(zh - z_ring_med) <= 0.022)))
        table_hit = (
            int(np.count_nonzero((zh >= 0.10) & (np.abs(h_tbl[h_comp]) < 0.0028)))
            if (has_table and h_tbl is not None)
            else 0
        )

        hole_lab = np.median(lab[h_comp], axis=0)
        ring_lab = np.median(lab[h_ring], axis=0) if np.any(h_ring) else hole_lab
        d_bg = float(math.hypot(hole_lab[1] - bg_lab[1], hole_lab[2] - bg_lab[2]) + 0.5 * abs(hole_lab[0] - bg_lab[0]))
        d_obj = float(math.hypot(hole_lab[1] - ring_lab[1], hole_lab[2] - ring_lab[2]) + 0.5 * abs(hole_lab[0] - ring_lab[0]))

        is_far_through = far_bg >= 0.25 * h_area
        is_table_through = has_table and (table_hit >= 0.40 * h_area) and (
            h_ring_p25 >= 0.011 or (d_bg < 14.0 and d_bg + 4.0 < d_obj)
        )
        is_sky_through = (zero_ir >= 0.50 * h_area) and (55.0 < hole_lab[0] < 235.0) and (
            d_bg < 12.0 and d_bg + 6.0 < d_obj
        )

        if is_far_through or is_table_through or is_sky_through:
            continue
        if near_surf >= 0.50 * h_area or zero_ir >= 0.50 * h_area:
            out[h_comp] = 1

    return out


def _auto_segment_cpu(color_bgr: np.ndarray, depth_mm: np.ndarray, K: np.ndarray, depth_scale: float):
    """Fallback/raw-recording CPU zero-click segmenter matching C++ SmartKeyframeCollector."""
    h, w = depth_mm.shape
    fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
    has_table, plane = _fit_table_plane_fast(depth_mm, K, depth_scale)

    hw, hh = max(160, w // 2), max(120, h // 2)
    sx, sy = hw / float(w), hh / float(h)
    small_bgr = cv2.resize(color_bgr, (hw, hh), interpolation=cv2.INTER_AREA)
    small_d = cv2.resize(depth_mm, (hw, hh), interpolation=cv2.INTER_NEAREST).astype(np.float32) / float(depth_scale)

    xs = np.arange(hw, dtype=np.float32)[None, :]
    ys = np.arange(hh, dtype=np.float32)[:, None]
    X = (xs - cx * sx) * small_d / (fx * sx)
    Y = (ys - cy * sy) * small_d / (fy * sy)
    valid = (small_d >= 0.12) & (small_d <= 0.92)

    if has_table:
        height = plane[0] * X + plane[1] * Y + plane[2] * small_d + plane[3]
        cand = valid & (height >= 0.008) & (height <= 0.34)
    else:
        win = np.zeros((hh, hw), dtype=bool)
        win[hh // 8 : (hh * 7) // 8, hw // 6 : (hw * 5) // 6] = True
        zs = small_d[valid & win]
        if len(zs) < 60:
            return None, has_table, plane, 0.0
        z_near = float(np.percentile(zs, 15))
        cand = valid & win & (small_d >= z_near - 0.025) & (small_d <= z_near + 0.16)

    cand_u8 = cand.astype(np.uint8)
    if int(np.count_nonzero(cand_u8)) < 90:
        return None, has_table, plane, 0.0

    num, labels, stats, centroids = cv2.connectedComponentsWithStats(cand_u8, connectivity=8)
    best_detached_id, best_detached_sc = -1, -1.0
    best_fallback_id, best_fallback_sc = -1, -1.0
    for cid in range(1, num):
        area = int(stats[cid, cv2.CC_STAT_AREA])
        if area < 90:
            continue
        x0, y0, cw, ch = stats[cid, 0], stats[cid, 1], stats[cid, 2], stats[cid, 3]
        if cw / float(hw) > 0.85 and ch / float(hh) > 0.85:
            continue
        mx, my = centroids[cid]
        mz = float(np.median(small_d[labels == cid]))
        dn = math.hypot((mx - 0.5 * hw) / (0.5 * hw), (my - 0.5 * hh) / (0.5 * hh))
        score = float(area) * ((0.25 / max(0.18, mz)) ** 2.5) / (1.0 + 0.8 * dn * dn)
        is_border = has_table and (y0 <= 3 or (x0 <= 3 and y0 + ch < (hh * 3) // 4))
        if not is_border and score > best_detached_sc:
            best_detached_sc = score
            best_detached_id = cid
        elif score > best_fallback_sc:
            best_fallback_sc = score
            best_fallback_id = cid

    best_id = best_detached_id if best_detached_id >= 0 else best_fallback_id
    if best_id < 0:
        return None, has_table, plane, 0.0
    half_mask = (labels == best_id).astype(np.uint8)
    half_mask = cv2.morphologyEx(half_mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    half_mask = _filter_through_holes_mask(
        half_mask, small_bgr, small_d, has_table, plane, fx * sx, fy * sy, cx * sx, cy * sy
    )
    full_mask = cv2.resize(half_mask, (w, h), interpolation=cv2.INTER_NEAREST)
    return full_mask, has_table, plane, 0.0


def _load_intrinsics(session_dir: str, allow_default: bool = False):
    path = os.path.join(session_dir, "intrinsics.json")
    if not os.path.isfile(path):
        if not allow_default:
            raise RuntimeError(
                f"Missing calibration file '{path}'. Refusing silent fallback to generic D435 intrinsics "
                f"(pass --allow-default-intrinsics only if intentionally running on uncalibrated test images)."
            )
        print(
            f"[SmartBuilder][WARN] Missing {path} — using fallback D435 profile "
            "(640x480, fx=fy=615.0, depth_scale=1000.0)",
            file=sys.stderr,
        )
        w, h, fx, fy, cx, cy, depth_scale = 640, 480, 615.0, 615.0, 320.0, 240.0, 1000.0
    else:
        with open(path, encoding="utf-8") as f:
            c = json.load(f)
        if not isinstance(c, dict):
            raise ValueError(f"Invalid calibration JSON in '{path}': expected JSON object.")
        required_keys = ("width", "height", "fx", "fy", "cx", "cy", "depth_scale")
        missing_keys = [k for k in required_keys if k not in c or c[k] is None]
        if missing_keys:
            raise ValueError(f"Malformed calibration '{path}': missing required key(s) {missing_keys}.")
        try:
            w = int(c["width"])
            h = int(c["height"])
            fx = float(c["fx"])
            fy = float(c["fy"])
            cx = float(c["cx"])
            cy = float(c["cy"])
            depth_scale = float(c["depth_scale"])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Malformed numeric values in calibration '{path}': {exc}") from exc

        if not (64 <= w <= 8192 and 64 <= h <= 8192):
            raise ValueError(f"Calibration '{path}' has out-of-range image dimensions ({w}x{h}).")
        if not (math.isfinite(fx) and math.isfinite(fy) and 50.0 <= fx <= 20000.0 and 50.0 <= fy <= 20000.0):
            raise ValueError(f"Calibration '{path}' has invalid focal lengths fx={fx}, fy={fy}.")
        if not (math.isfinite(cx) and math.isfinite(cy) and 0.0 < cx < float(w) and 0.0 < cy < float(h)):
            raise ValueError(f"Calibration '{path}' has out-of-bounds principal point ({cx}, {cy}) for {w}x{h}.")
        if not (math.isfinite(depth_scale) and 1.0 <= depth_scale <= 100000.0):
            raise ValueError(f"Calibration '{path}' has invalid depth_scale={depth_scale}.")

    intr_o3d = o3d.camera.PinholeCameraIntrinsic(w, h, fx, fy, cx, cy)
    return intr_o3d, intr_o3d.intrinsic_matrix.copy(), depth_scale


def _validate_loaded_rgbd_pair(bgr: Optional[np.ndarray], dep: Optional[np.ndarray], src_label: str) -> None:
    if bgr is None or bgr.ndim != 3 or bgr.shape[2] != 3 or bgr.dtype != np.uint8:
        raise ValueError(f"Invalid or unreadable RGB image '{src_label}'.")
    if dep is None or dep.ndim != 2 or dep.dtype not in (np.uint16, np.float32, np.float64):
        dt_desc = "None" if dep is None else f"shape={dep.shape}, dtype={dep.dtype}"
        raise ValueError(f"Invalid or unsupported depth image '{src_label}' ({dt_desc}); expected 2D uint16/float32.")
    if bgr.shape[:2] != dep.shape[:2]:
        raise ValueError(
            f"RGB/depth shape mismatch for '{src_label}': rgb={bgr.shape[:2]} vs depth={dep.shape[:2]}."
        )
    valid_d = np.isfinite(dep) & (dep > 0)
    if int(np.count_nonzero(valid_d)) < 50:
        raise ValueError(f"Depth frame '{src_label}' has fewer than 50 valid positive pixels.")


def _load_or_select_keyframes(session_dir: str, K: np.ndarray, depth_scale: float, max_keyframes: int):
    rgb_dir = os.path.join(session_dir, "rgb")
    depth_dir = os.path.join(session_dir, "depth_raw")
    init_mask_dir = os.path.join(session_dir, "init_masks")
    manifest_path = os.path.join(session_dir, "smart_manifest.json")

    color_np, depth_np, init_masks, metas = [], [], [], []
    if os.path.isfile(manifest_path):
        with open(manifest_path, encoding="utf-8") as f:
            man = json.load(f)
        entries = man.get("keyframes", [])
        if not isinstance(entries, list) or len(entries) == 0:
            raise RuntimeError(f"Manifest '{manifest_path}' contains no keyframes.")
        declared_passes = sorted({int(e.get("pass_id", 1)) for e in entries})
        if max_keyframes > 0 and len(entries) > max_keyframes:
            idx_sel = set(int(i) for i in np.unique(np.linspace(0, len(entries) - 1, max_keyframes).round().astype(int)))
            # Ensure downsampling never drops an entire pass declared in smart_manifest.json
            sel_passes = {int(entries[i].get("pass_id", 1)) for i in idx_sel}
            missing_p = [p for p in declared_passes if p not in sel_passes]
            if missing_p:
                by_pass_counts: Dict[int, List[int]] = {}
                for ii in sorted(idx_sel):
                    by_pass_counts.setdefault(int(entries[ii].get("pass_id", 1)), []).append(ii)
                for p in missing_p:
                    p_indices = [ii for ii, ent in enumerate(entries) if int(ent.get("pass_id", 1)) == p]
                    if p_indices:
                        donor_p = max(by_pass_counts.keys(), key=lambda kp: len(by_pass_counts[kp]))
                        if len(by_pass_counts[donor_p]) > 1:
                            drop_idx = by_pass_counts[donor_p].pop(len(by_pass_counts[donor_p]) // 2)
                            idx_sel.remove(drop_idx)
                        pick = p_indices[len(p_indices) // 2]
                        idx_sel.add(pick)
                        by_pass_counts.setdefault(p, []).append(pick)
            entries = [entries[i] for i in sorted(idx_sel)]
        for ent in entries:
            fn = ent["filename"]
            dfn = ent.get("depth_filename", fn)
            cf = os.path.join(rgb_dir, fn)
            df = os.path.join(depth_dir, dfn)
            if not (os.path.isfile(cf) and os.path.isfile(df)):
                raise RuntimeError(f"Manifest keyframe '{fn}' is missing RGB ('{cf}') or depth ('{df}') file.")
            bgr = cv2.imread(cf, cv2.IMREAD_COLOR)
            dep = cv2.imread(df, cv2.IMREAD_UNCHANGED)
            _validate_loaded_rgbd_pair(bgr, dep, fn)
            mf = os.path.join(init_mask_dir, fn)
            m = None
            if os.path.isfile(mf):
                m_raw = cv2.imread(mf, cv2.IMREAD_GRAYSCALE)
                if m_raw is None or m_raw.shape[:2] != dep.shape[:2]:
                    raise ValueError(f"Corrupt or size-mismatched init mask '{mf}' for '{fn}'.")
                m = (m_raw > 127).astype(np.uint8)
            color_np.append(bgr)
            depth_np.append(dep)
            init_masks.append(m)
            metas.append({
                "filename": fn,
                "pass_id": int(ent.get("pass_id", 1)),
                "has_table": bool(ent.get("has_table", False)),
                "plane_abcd": np.array(ent.get("plane_abcd", [0.0, 0.0, 1.0, 0.0]), dtype=np.float64),
                "hand_detected": bool(ent.get("hand_detected", False)),
                "hand_ratio": float(ent.get("hand_ratio", 0.0)),
                "sharpness": float(ent.get("sharpness", 0.0)),
                "centroid_cam": np.array(ent.get("centroid_cam", [0.0, 0.0, 0.0]), dtype=np.float64),
                "obb_half_extents": np.array(ent.get("obb_half_extents", [0.04, 0.04, 0.04]), dtype=np.float64),
            })
        loaded_passes = sorted({m["pass_id"] for m in metas})
        missing_loaded = sorted(set(declared_passes) - set(loaded_passes))
        if missing_loaded:
            raise RuntimeError(f"Manifest pass(es) {missing_loaded} produced zero valid keyframes.")
        return color_np, depth_np, init_masks, metas

    if not (os.path.isdir(rgb_dir) and os.path.isdir(depth_dir)):
        raise RuntimeError(f"Missing rgb/ or depth_raw/ directories in '{session_dir}'.")
    files = sorted(f for f in os.listdir(rgb_dir) if f.endswith(".png") and os.path.isfile(os.path.join(depth_dir, f)))
    if not files:
        raise RuntimeError(f"No RGB-D frames found in {session_dir}")

    n_total = len(files)
    n_probe_bins = min(64, max(8, n_total))
    bin_edges = np.linspace(0, n_total, n_probe_bins + 1).round().astype(int)
    prev_small = None
    cands = []

    print(f"   [AutoSelect] Raw recording ({n_total} frames) -> probing {n_probe_bins} sharp bins...")
    for b in range(n_probe_bins):
        lo, hi = int(bin_edges[b]), int(bin_edges[b + 1])
        if hi <= lo:
            continue
        probe_idx = np.linspace(lo, hi - 1, min(4, hi - lo)).round().astype(int)
        best_c, best_sc = None, -1e18
        for idx in np.unique(probe_idx):
            fn = files[idx]
            bgr = cv2.imread(os.path.join(rgb_dir, fn), cv2.IMREAD_COLOR)
            dep = cv2.imread(os.path.join(depth_dir, fn), cv2.IMREAD_UNCHANGED)
            _validate_loaded_rgbd_pair(bgr, dep, fn)
            gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
            small = cv2.resize(gray, (160, 120), interpolation=cv2.INTER_AREA)
            motion = float(np.mean(cv2.absdiff(small, prev_small))) if prev_small is not None else 0.0
            prev_small = small
            my, mx = min(40, gray.shape[0] // 6), min(60, gray.shape[1] // 6)
            roi_g = gray[my : gray.shape[0] - my, mx : gray.shape[1] - mx] if (my > 0 and mx > 0) else gray
            sharp = float(cv2.Laplacian(roi_g, cv2.CV_64F).var()) if roi_g.size > 0 else 0.0
            sc = sharp - 10.0 * motion
            if sc > best_sc:
                best_sc = sc
                best_c = (idx, fn, bgr, dep, sharp)
        if best_c is not None:
            cands.append(best_c)
    if len(cands) < 2:
        raise RuntimeError(f"Only {len(cands)} valid RGB-D frames available in '{session_dir}'; need at least 2.")

    cand_bgrs = [c[2] for c in cands]
    cand_deps = [c[3] for c in cands]
    tboxes, hboxes_all, hoverlaps, tconfs = _detect_yolo_targets(cand_bgrs, cand_deps, depth_scale, K=K)

    def _box_app_sig(bgr_img, box):
        x0, y0, x1, y1 = box
        mx, my = max(2, (x1 - x0) // 6), max(2, (y1 - y0) // 6)
        patch = bgr_img[y0 + my : max(y0 + my + 4, y1 - my), x0 + mx : max(x0 + mx + 4, x1 - mx)]
        hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1], None, [18, 6], [0, 180, 0, 256]).ravel().astype(np.float32)
        lab_sm = cv2.resize(cv2.cvtColor(patch, cv2.COLOR_BGR2Lab), (8, 8), interpolation=cv2.INTER_AREA).ravel().astype(np.float32) / 255.0
        v = np.concatenate([hist / max(1e-6, float(np.linalg.norm(hist))), lab_sm / max(1e-6, float(np.linalg.norm(lab_sm)))])
        return v / max(1e-6, float(np.linalg.norm(v)))

    usable = [k for k in range(len(cands)) if tboxes[k] is not None]
    if len(usable) < 4:
        usable = list(range(len(cands)))

    sigs = []
    for k in usable:
        bx = tboxes[k] if tboxes[k] is not None else [
            cands[k][2].shape[1] // 4, cands[k][2].shape[0] // 4,
            (cands[k][2].shape[1] * 3) // 4, (cands[k][2].shape[0] * 3) // 4,
        ]
        sigs.append(_box_app_sig(cands[k][2], bx))

    selected_pos = [min(range(len(usable)), key=lambda p: hoverlaps[usable[p]])]
    chosen_sigs = [sigs[selected_pos[0]]]
    while len(selected_pos) < min(max_keyframes, len(usable)):
        best_p, best_val = -1, -1e9
        for p in range(len(usable)):
            if p in selected_pos:
                continue
            k = usable[p]
            min_nov = min(1.0 - float(np.dot(sigs[p], cs)) for cs in chosen_sigs)
            val = min_nov - 0.25 * hoverlaps[k]
            if val > best_val:
                best_val = val
                best_p = p
        if best_p < 0:
            break
        selected_pos.append(best_p)
        chosen_sigs.append(sigs[best_p])

    selected_pos.sort(key=lambda p: usable[p])
    for p in selected_pos:
        k = usable[p]
        _, fn, bgr, dep, sharp = cands[k]
        has_table, plane = _fit_table_plane_fast(dep, K, depth_scale)
        init_m = None
        if tboxes[k] is None:
            init_m, has_table, plane, _ = _auto_segment_cpu(bgr, dep, K, depth_scale)
        color_np.append(bgr)
        depth_np.append(dep)
        init_masks.append(init_m)
        metas.append({
            "filename": fn,
            "pass_id": 1,
            "has_table": bool(has_table),
            "plane_abcd": plane,
            "hand_detected": bool(hoverlaps[k] >= 0.08),
            "hand_ratio": float(hoverlaps[k]),
            "sharpness": float(sharp),
            "centroid_cam": np.zeros(3, dtype=np.float64),
            "obb_half_extents": np.array([0.04, 0.04, 0.04], dtype=np.float64),
            "yolo_box": tboxes[k],
            "yolo_conf": float(tconfs[k]),
            "hand_boxes": hboxes_all[k],
        })

    return color_np, depth_np, init_masks, metas


def _refine_masks_stage1_sam2(
    color_np: List[np.ndarray],
    depth_np: List[np.ndarray],
    init_masks: List[Optional[np.ndarray]],
    metas: List[dict],
    K: np.ndarray,
    depth_scale: float,
    device: torch.device,
) -> List[Optional[np.ndarray]]:
    """Stage 1: 3D-Anchored SAM2 Segmentation + Hand Peel + Through-Hole & Thin-Object Protection."""
    n = len(color_np)
    disable_heavy_seg = os.environ.get("Z2C_DISABLE_SAM2", "").strip().lower() in ("1", "true", "yes")
    if (not disable_heavy_seg) and any("yolo_box" not in mt for mt in metas):
        tboxes, hboxes_all, _, tconfs = _detect_yolo_targets(color_np, depth_np, depth_scale, K=K, metas=metas)
        for i in range(n):
            metas[i]["yolo_box"] = tboxes[i]
            metas[i]["yolo_conf"] = float(tconfs[i])
            metas[i]["hand_boxes"] = hboxes_all[i]

    refined: List[Optional[np.ndarray]] = []
    predictor = None
    if not disable_heavy_seg:
        try:
            from sam2.build_sam import build_sam2
            from sam2.sam2_image_predictor import SAM2ImagePredictor

            ckpt = _resolve_weight_file("sam2_hiera_small.pt")
            if not os.path.isfile(ckpt):
                ckpt = _resolve_weight_file("sam2_hiera_tiny.pt")
            cfg = "sam2_hiera_s.yaml" if "small" in os.path.basename(ckpt) else "sam2_hiera_t.yaml"
            if os.path.isfile(ckpt):
                model = build_sam2(cfg, ckpt, device=str(device))
                predictor = SAM2ImagePredictor(model)
                print(f"   [Stage 1] SAM2ImagePredictor ready ({os.path.basename(ckpt)}) on {device}")
        except Exception as exc:
            print(f"   [Stage 1] SAM2ImagePredictor unavailable ({exc}); using geometric CPU masks.")
            predictor = None
    else:
        print("   [Stage 1] Z2C_DISABLE_SAM2=1 -> using geometric CPU masks.")

    fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
    h, w = color_np[0].shape[:2]
    xs_grid = np.arange(w, dtype=np.float32)[None, :]
    ys_grid = np.arange(h, dtype=np.float32)[:, None]

    def _peel_sam2_hands(m_obj: np.ndarray, ref_box: List[int], hboxes: List[List[int]], meta: dict) -> np.ndarray:
        if predictor is None or not hboxes:
            return m_obj
        raw_px = max(1, int(np.count_nonzero(m_obj)))
        hand_union = np.zeros((h, w), dtype=bool)
        for hb in hboxes:
            if _box_iou(ref_box, hb) <= 0.0 and _box_overlap_frac_of_a(ref_box, hb) <= 0.0:
                continue
            try:
                mh_p, _, _ = predictor.predict(box=np.array(hb, dtype=np.float32), multimask_output=False)
                hand_union |= (mh_p[0] > 0.5)
            except Exception:
                continue
        if np.any(hand_union):
            hand_dil = cv2.dilate(hand_union.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=1) > 0
            ov_px = int(np.count_nonzero((m_obj > 0) & hand_dil))
            if ov_px > 0:
                meta["hand_ratio"] = max(float(meta.get("hand_ratio", 0.0)), float(ov_px) / float(raw_px))
                if meta["hand_ratio"] >= 0.05:
                    meta["hand_detected"] = True
                m_obj[hand_dil] = 0
        return m_obj

    for i in range(n):
        bgr = color_np[i]
        dep = depth_np[i]
        meta = metas[i]
        ybox = meta.get("yolo_box")
        hboxes = meta.get("hand_boxes") or []
        base_m = init_masks[i]
        z_m = dep.astype(np.float32) / float(depth_scale)
        X_cam = (xs_grid - cx) * z_m / fx
        Y_cam = (ys_grid - cy) * z_m / fy

        use_ybox = ybox is not None
        hand_near = False
        has_valid_base = base_m is not None and int(np.count_nonzero(base_m)) >= 300

        if has_valid_base:
            bys, bxs = np.nonzero(base_m > 0)
            base_bbox = [int(bxs.min()), int(bys.min()), int(bxs.max()), int(bys.max())]
            hand_near = any(_box_overlap_frac_of_a(base_bbox, hb) > 0.0 for hb in hboxes)

            # Strict 3D Anchor Lock: never let YOLOWorld jump to another object on the table!
            if use_ybox:
                iou_base = _box_iou(ybox, base_bbox)
                v_base = (base_m > 0) & (z_m >= 0.10) & (z_m <= 1.15)
                if int(np.count_nonzero(v_base)) >= 30:
                    c_anchor = np.array([
                        float(np.median(X_cam[v_base])),
                        float(np.median(Y_cam[v_base])),
                        float(np.median(z_m[v_base])),
                    ], dtype=np.float64)
                else:
                    c_anchor = np.asarray(meta.get("centroid_cam", [0.0, 0.0, 0.0]), dtype=np.float64)

                yx0, yy0, yx1, yy1 = ybox
                v_yolo = np.zeros((h, w), dtype=bool)
                v_yolo[yy0:yy1, yx0:yx1] = True
                v_yolo &= (z_m >= 0.10) & (z_m <= 1.15)
                if meta.get("has_table", False):
                    pl = meta["plane_abcd"]
                    h_y = pl[0] * X_cam + pl[1] * Y_cam + pl[2] * z_m + pl[3]
                    if int(np.count_nonzero(v_yolo & (h_y >= 0.004))) >= 30:
                        v_yolo &= (h_y >= 0.004)

                dist_3d = 999.0
                if int(np.count_nonzero(v_yolo)) >= 30 and float(np.linalg.norm(c_anchor)) > 0.08:
                    c_yolo = np.array([
                        float(np.median(X_cam[v_yolo])),
                        float(np.median(Y_cam[v_yolo])),
                        float(np.median(z_m[v_yolo])),
                    ], dtype=np.float64)
                    dist_3d = float(np.linalg.norm(c_yolo - c_anchor))
                elif float(np.linalg.norm(c_anchor)) <= 0.08:
                    dist_3d = 0.0

                if not (iou_base >= 0.25 and dist_3d <= 0.080):
                    use_ybox = False

        mask_out = None
        if predictor is not None and use_ybox:
            try:
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                x0, y0, x1, y1 = ybox
                pts = [[(x0 + x1) // 2, int(y0 + 0.65 * (y1 - y0))],
                       [(x0 + x1) // 2, int(y0 + 0.38 * (y1 - y0))]]
                predictor.set_image(rgb)
                with torch.inference_mode():
                    masks_p, scores_p, _ = predictor.predict(
                        point_coords=np.array(pts, dtype=np.float32),
                        point_labels=np.array([1, 1], dtype=np.int32),
                        box=np.array(ybox, dtype=np.float32),
                        multimask_output=True,
                    )
                    m_obj = (masks_p[int(np.argmax(scores_p))] > 0.5).astype(np.uint8)
                    m_obj = _peel_sam2_hands(m_obj, ybox, hboxes, meta)
                mask_out = m_obj
            except Exception:
                mask_out = None

        if mask_out is None:
            if not has_valid_base:
                base_m, has_tbl, pl, _ = _auto_segment_cpu(bgr, dep, K, depth_scale)
                if base_m is not None:
                    meta["has_table"] = has_tbl
                    meta["plane_abcd"] = pl
                    has_valid_base = int(np.count_nonzero(base_m)) >= 300
            if not has_valid_base:
                refined.append(None)
                continue

            mask_out = (base_m > 0).astype(np.uint8)
            if predictor is not None:
                try:
                    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                    ys, xs = np.nonzero(mask_out > 0)
                    x0, y0, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())
                    pad_x, pad_y = max(6, int(0.08 * (x1 - x0 + 1))), max(6, int(0.08 * (y1 - y0 + 1)))
                    box_list = [max(0, x0 - pad_x), max(0, y0 - pad_y), min(w - 1, x1 + pad_x), min(h - 1, y1 + pad_y)]
                    dt = cv2.distanceTransform(mask_out, cv2.DIST_L2, 5)
                    py_pk, px_pk = np.unravel_index(np.argmax(dt), dt.shape)
                    predictor.set_image(rgb)
                    with torch.inference_mode():
                        masks_pred, scores, _ = predictor.predict(
                            point_coords=np.array([[int(px_pk), int(py_pk)]], dtype=np.float32),
                            point_labels=np.array([1], dtype=np.int32),
                            box=np.array(box_list, dtype=np.float32),
                            multimask_output=True,
                        )
                        best_m, best_sc = mask_out, -1.0
                        base_b = mask_out > 0
                        for cand_m, s_val in zip(masks_pred, scores):
                            cb = cand_m > 0.5
                            area_ratio = float(np.count_nonzero(cb)) / float(max(1, np.count_nonzero(base_b)))
                            if area_ratio < 0.35 or area_ratio > 2.6:
                                continue
                            inter = float(np.count_nonzero(cb & base_b))
                            union = float(np.count_nonzero(cb | base_b))
                            sc = 0.7 * (inter / max(1.0, union)) + 0.3 * float(s_val)
                            if sc > best_sc:
                                best_sc = sc
                                best_m = cb.astype(np.uint8)
                        mask_out = _peel_sam2_hands(best_m, box_list, hboxes, meta)
                except Exception:
                    pass

        # Normal + CIE Lab Consensus Tabletop Subtraction (protects thin/flat brackets, plates & bevel bases!)
        inner_core = cv2.erode((mask_out > 0).astype(np.uint8), np.ones((9, 9), np.uint8), iterations=1) > 0
        lab_full = cv2.cvtColor(bgr, cv2.COLOR_BGR2Lab).astype(np.float32)

        if meta.get("has_table", False):
            pl = np.asarray(meta["plane_abcd"], dtype=np.float64)
            n_tbl = pl[:3] / max(1e-9, float(np.linalg.norm(pl[:3])))
            height = pl[0] * X_cam + pl[1] * Y_cam + pl[2] * z_m + pl[3]

            bg_dil = cv2.dilate((mask_out > 0).astype(np.uint8), np.ones((15, 15), np.uint8), iterations=1) == 0
            tbl_sample = bg_dil & (z_m >= 0.14) & (z_m <= 0.75) & (np.abs(height) <= 0.0065)
            has_tbl_color = int(np.count_nonzero(tbl_sample)) >= 60
            if has_tbl_color:
                tbl_lab = np.median(lab_full[tbl_sample], axis=0)
                de_tbl = np.sqrt(
                    0.25 * (lab_full[:, :, 0] - tbl_lab[0]) ** 2
                    + (lab_full[:, :, 1] - tbl_lab[1]) ** 2
                    + (lab_full[:, :, 2] - tbl_lab[2]) ** 2
                )
            else:
                de_tbl = np.zeros((h, w), dtype=np.float32)

            nrm_local = _compute_cam_normal_map_smooth(dep, mask_out, fx, fy, cx, cy, depth_scale)
            nrm_len = np.linalg.norm(nrm_local, axis=-1)
            cos_tbl = (
                nrm_local[:, :, 0] * float(n_tbl[0])
                + nrm_local[:, :, 1] * float(n_tbl[1])
                + nrm_local[:, :, 2] * float(n_tbl[2])
            )
            looks_like_table = ((nrm_len < 0.5) | (cos_tbl > 0.90)) & ((not has_tbl_color) | (de_tbl < 14.0))

            hard_under = (z_m > 0.08) & (((~inner_core) & (height < 0.0015)) | (inner_core & (height < 0.0010)))
            contact_band = (z_m > 0.08) & (~inner_core) & (height >= 0.0015) & (height < 0.0065) & looks_like_table
            mask_out[hard_under | contact_band] = 0

            if has_valid_base and not hand_near:
                base_dil = cv2.dilate((base_m > 0).astype(np.uint8), np.ones((5, 5), np.uint8), iterations=1)
                mask_out[(z_m > 0.08) & (~inner_core) & (height < 0.012) & (base_dil == 0) & looks_like_table] = 0

        # Dynamic 3D foreground depth-cluster clamp (adapts to elongated objects up to 42 cm)
        vd_fg = z_m[(mask_out > 0) & (z_m >= 0.12) & (z_m <= 0.95)]
        if len(vd_fg) >= 150:
            z_p15 = float(np.percentile(vd_fg, 15))
            z_med = float(np.median(vd_fg))
            obb_full = 2.0 * np.asarray(meta.get("obb_half_extents", [0.04, 0.04, 0.04]), dtype=np.float64)
            ys_m, xs_m = np.nonzero(mask_out > 0)
            span_2d_m = (
                max((xs_m.max() - xs_m.min()) / fx, (ys_m.max() - ys_m.min()) / fy) * z_med
                if len(xs_m) > 20
                else 0.08
            )
            max_span_z = float(np.clip(max(0.165, 1.6 * float(np.max(obb_full)), 1.35 * span_2d_m), 0.165, 0.42))
            far_bleed = (z_m > 0.08) & ((z_m > z_p15 + max_span_z) | (z_m < z_p15 - 0.045))
            mask_out[far_bleed] = 0

        # Carve SAM2-hallucinated empty-sky through-holes (e.g. >5m air inside mug handle where z_m == 0)
        zero_in_fg = ((mask_out > 0) & (z_m <= 0.05)).astype(np.uint8)
        if int(np.count_nonzero(zero_in_fg)) >= 45:
            ext_bg = (cv2.dilate((mask_out > 0).astype(np.uint8), np.ones((15, 15), np.uint8)) > 0) & (
                cv2.dilate((mask_out > 0).astype(np.uint8), np.ones((5, 5), np.uint8)) == 0
            )
            obj_ir = (mask_out > 0) & (z_m > 0.08)
            if int(np.count_nonzero(ext_bg)) >= 30 and int(np.count_nonzero(obj_ir)) >= 60:
                bg_l = np.median(lab_full[ext_bg], axis=0)
                ob_l = np.median(lab_full[obj_ir], axis=0)
                nz_n, nz_lbl, nz_st, _ = cv2.connectedComponentsWithStats(zero_in_fg, connectivity=8)
                for zid in range(1, nz_n):
                    if int(nz_st[zid, cv2.CC_STAT_AREA]) < 45:
                        continue
                    z_comp = nz_lbl == zid
                    if has_valid_base and float(np.mean(base_m[z_comp] > 0)) > 0.25:
                        continue
                    zl = np.median(lab_full[z_comp], axis=0)
                    d_b = math.hypot(zl[1] - bg_l[1], zl[2] - bg_l[2]) + 0.5 * abs(zl[0] - bg_l[0])
                    d_o = math.hypot(zl[1] - ob_l[1], zl[2] - ob_l[2]) + 0.5 * abs(zl[0] - ob_l[0])
                    if 50.0 < zl[0] < 235.0 and d_b < 11.0 and (d_b + 6.0 < d_o):
                        mask_out[z_comp] = 0

        # Ensure any remaining enclosed holes respect depth/Lab through-hole verification
        mask_out = _filter_through_holes_mask(
            mask_out, bgr, z_m, bool(meta.get("has_table", False)),
            np.asarray(meta.get("plane_abcd", [0.0, 0.0, 1.0, 0.0]), dtype=np.float64),
            fx, fy, cx, cy,
        )
        mask_out = _keep_largest_2d_component(mask_out, min_px=300)
        refined.append(mask_out)

    if predictor is not None:
        del predictor
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return refined


def _solve_kabsch(src: np.ndarray, dst: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Solve R, t minimizing || R @ src_k + t - dst_k ||."""
    mu_s = src.mean(axis=0)
    mu_d = dst.mean(axis=0)
    cs = src - mu_s
    cd = dst - mu_d
    H = cd.T @ cs
    U, _, Vt = np.linalg.svd(H)
    R = U @ Vt
    if np.linalg.det(R) < 0:
        U[:, -1] *= -1.0
        R = U @ Vt
    t = mu_d - R @ mu_s
    return R, t


def _ransac_kabsch_3d(pts_src: np.ndarray, pts_dst: np.ndarray, inlier_thresh: float = 0.0065,
                      n_iter: int = 1200, min_inliers: int = 8):
    """Vectorized fast 3-point Kabsch RANSAC returning (T_dst_from_src, n_inliers, rmse)."""
    n = len(pts_src)
    if n < min_inliers:
        return None, 0, 999.0

    rng = np.random.default_rng(1000 + n)
    best_cnt = 0
    best_inl = None

    for _ in range(n_iter):
        idx = rng.choice(n, size=3, replace=False)
        s3 = pts_src[idx]
        d3 = pts_dst[idx]
        # Skip degenerate, distance-inconsistent, or collinear/nearly-collinear triplets before SVD
        v_s01 = s3[1] - s3[0]
        v_s02 = s3[2] - s3[0]
        ds01 = float(np.linalg.norm(v_s01))
        dd01 = float(np.linalg.norm(d3[1] - d3[0]))
        if ds01 < 0.012 or abs(ds01 - dd01) > inlier_thresh * 2.0:
            continue
        ds02 = float(np.linalg.norm(v_s02))
        dd02 = float(np.linalg.norm(d3[2] - d3[0]))
        if ds02 < 0.012 or abs(ds02 - dd02) > inlier_thresh * 2.0:
            continue
        ds12 = float(np.linalg.norm(s3[2] - s3[1]))
        dd12 = float(np.linalg.norm(d3[2] - d3[1]))
        if ds12 < 0.012 or abs(ds12 - dd12) > inlier_thresh * 2.0:
            continue
        area2_s = float(np.linalg.norm(np.cross(v_s01, v_s02)))
        alt_s = area2_s / max(ds01, ds02, ds12)
        sin_s = area2_s / max(1e-12, ds01 * ds02)
        if alt_s < 0.008 or sin_s < 0.15:
            continue
        area2_d = float(np.linalg.norm(np.cross(d3[1] - d3[0], d3[2] - d3[0])))
        alt_d = area2_d / max(dd01, dd02, dd12)
        if alt_d < 0.008 or abs(alt_s - alt_d) > inlier_thresh * 2.0:
            continue

        R, t = _solve_kabsch(s3, d3)
        err = np.linalg.norm((pts_src @ R.T + t) - pts_dst, axis=1)
        inl = err < inlier_thresh
        cnt = int(np.count_nonzero(inl))
        if cnt > best_cnt:
            best_cnt = cnt
            best_inl = inl

    if best_inl is None or best_cnt < min_inliers:
        return None, best_cnt, 999.0

    # Reject rank-deficient (1D collinear) consensus sets before final SVD
    inl_pts = pts_src[best_inl]
    _, sv_inl, _ = np.linalg.svd(inl_pts - inl_pts.mean(axis=0), full_matrices=False)
    if len(sv_inl) < 2 or float(sv_inl[1]) < 0.004 * math.sqrt(float(len(inl_pts))):
        return None, best_cnt, 999.0

    R_ref, t_ref = _solve_kabsch(pts_src[best_inl], pts_dst[best_inl])
    err_ref = np.linalg.norm((pts_src[best_inl] @ R_ref.T + t_ref) - pts_dst[best_inl], axis=1)
    # 1 step IRLS tighten
    tight = err_ref < (0.85 * inlier_thresh)
    if int(np.count_nonzero(tight)) >= min_inliers:
        idx_tight = np.nonzero(best_inl)[0][tight]
        R_ref, t_ref = _solve_kabsch(pts_src[idx_tight], pts_dst[idx_tight])
        err_ref = np.linalg.norm((pts_src[idx_tight] @ R_ref.T + t_ref) - pts_dst[idx_tight], axis=1)
        best_cnt = len(idx_tight)

    rmse = float(np.sqrt(np.mean(err_ref ** 2)))
    if rmse > inlier_thresh:
        return None, best_cnt, rmse

    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R_ref
    T[:3, 3] = t_ref
    return T, best_cnt, rmse


def _sample_kp_3d_and_lab(kpts_xy: np.ndarray, depth_mm: np.ndarray, lab_img: np.ndarray,
                          K: np.ndarray, depth_scale: float, mask: Optional[np.ndarray] = None,
                          skin: Optional[np.ndarray] = None):
    h, w = depth_mm.shape
    fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
    n = len(kpts_xy)
    pts3d = np.zeros((n, 3), dtype=np.float64)
    valid = np.zeros(n, dtype=bool)
    ab = np.zeros((n, 2), dtype=np.float32)

    us = np.clip(np.round(kpts_xy[:, 0]).astype(np.int32), 0, w - 1)
    vs = np.clip(np.round(kpts_xy[:, 1]).astype(np.int32), 0, h - 1)

    for k in range(n):
        u, v = int(us[k]), int(vs[k])
        if mask is not None and mask[v, u] == 0:
            continue
        if skin is not None and skin[v, u]:
            continue
        patch = depth_mm[max(0, v - 1) : min(h, v + 2), max(0, u - 1) : min(w, u + 2)].astype(np.float64) / float(depth_scale)
        good = patch[(patch >= 0.12) & (patch <= 1.15)]
        if len(good) == 0:
            continue
        z = float(np.median(good))
        pts3d[k] = [(kpts_xy[k, 0] - cx) * z / fx, (kpts_xy[k, 1] - cy) * z / fy, z]
        valid[k] = True
        lp = lab_img[max(0, v - 2) : min(h, v + 3), max(0, u - 2) : min(w, u + 3), 1:3]
        ab[k] = lp.reshape(-1, 2).mean(axis=0)
    return pts3d, valid, ab


def _extract_and_match_stage2(
    color_np: List[np.ndarray],
    depth_np: List[np.ndarray],
    masks: List[Optional[np.ndarray]],
    metas: List[dict],
    K: np.ndarray,
    depth_scale: float,
    pcds_obj: List[Optional[o3d.geometry.PointCloud]],
    device: torch.device,
):
    """Stage 2: Extract SuperPoint & match all pairs via LightGlue (with OpenCV SIFT offline fallback)."""
    n = len(color_np)
    kpts_np = []
    pair_matches: Dict[Tuple[int, int], np.ndarray] = {}

    use_sift_fallback = os.environ.get("Z2C_STAGE2_MATCHER", "").strip().lower() == "sift"
    if not use_sift_fallback:
        try:
            from lightglue import LightGlue, SuperPoint

            extractor = SuperPoint(max_num_keypoints=2048).eval().to(device)
            matcher = LightGlue(features="superpoint", depth_confidence=0.85, width_confidence=0.92).eval().to(device)

            feats_gpu = []
            with torch.inference_mode():
                for i in range(n):
                    rgb = cv2.cvtColor(color_np[i], cv2.COLOR_BGR2RGB)
                    img_t = torch.from_numpy(rgb).permute(2, 0, 1).float().div_(255.0).to(device)
                    feat = extractor.extract(img_t)
                    feats_gpu.append(feat)
                    kpts_np.append(feat["keypoints"][0].detach().cpu().numpy())

                for i in range(n):
                    if masks[i] is None:
                        continue
                    for j in range(i + 1, n):
                        if masks[j] is None:
                            continue
                        out = matcher({"image0": feats_gpu[i], "image1": feats_gpu[j]})
                        m01 = out["matches"][0].detach().cpu().numpy()
                        if len(m01) >= 4:
                            pair_matches[(i, j)] = m01

            del extractor, matcher, feats_gpu
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception as exc:
            print(f"   [Stage2] LightGlue/SuperPoint unavailable ({exc}); falling back to OpenCV SIFT matcher.")
            kpts_np = []
            pair_matches = {}
            use_sift_fallback = True

    if use_sift_fallback:
        sift = cv2.SIFT_create(nfeatures=2048)
        bf = cv2.BFMatcher(cv2.NORM_L2)
        descs: List[Optional[np.ndarray]] = []
        for i in range(n):
            gray = cv2.cvtColor(color_np[i], cv2.COLOR_BGR2GRAY)
            kps, desc = sift.detectAndCompute(gray, None)
            if kps and desc is not None and len(kps) > 0:
                kpts_np.append(np.array([kp.pt for kp in kps], dtype=np.float32))
                descs.append(desc.astype(np.float32))
            else:
                kpts_np.append(np.zeros((0, 2), dtype=np.float32))
                descs.append(None)

        for i in range(n):
            if masks[i] is None or descs[i] is None or len(descs[i]) < 4:
                continue
            for j in range(i + 1, n):
                if masks[j] is None or descs[j] is None or len(descs[j]) < 4:
                    continue
                knn01 = bf.knnMatch(descs[i], descs[j], k=2)
                good01 = {}
                for pair_m in knn01:
                    if len(pair_m) == 2 and pair_m[0].distance < 0.78 * pair_m[1].distance:
                        good01[pair_m[0].queryIdx] = pair_m[0].trainIdx
                if len(good01) < 4:
                    continue
                knn10 = bf.knnMatch(descs[j], descs[i], k=2)
                mutual = []
                for pair_m in knn10:
                    if len(pair_m) == 2 and pair_m[0].distance < 0.78 * pair_m[1].distance:
                        q_j, t_i = pair_m[0].queryIdx, pair_m[0].trainIdx
                        if good01.get(t_i) == q_j:
                            mutual.append((t_i, q_j))
                if len(mutual) >= 4:
                    pair_matches[(i, j)] = np.array(mutual, dtype=np.int64)

    # Precompute Lab images, eroded object masks, and chromatic std per frame (NO YCrCb skin deletion!)
    labs = [cv2.cvtColor(bgr, cv2.COLOR_BGR2Lab).astype(np.float32) for bgr in color_np]
    eroded_masks = []
    colorful_flags = []
    for i, m in enumerate(masks):
        if m is None:
            eroded_masks.append(None)
            colorful_flags.append(False)
            continue
        er = cv2.erode((m > 0).astype(np.uint8), np.ones((9, 9), np.uint8), iterations=1)
        if np.count_nonzero(er) < 250:
            er = cv2.erode((m > 0).astype(np.uint8), np.ones((3, 3), np.uint8), iterations=1)
        if np.count_nonzero(er) < 150:
            er = (m > 0).astype(np.uint8)
        eroded_masks.append(er)
        ab_vals = labs[i][m > 0, 1:3]
        ab_std = float(np.max(np.std(ab_vals, axis=0))) if len(ab_vals) > 20 else 0.0
        colorful_flags.append(ab_std > 8.0)

    # Precompute 3D + Lab features per keyframe (full scene, object-only & co-rotating coaster ring)
    fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
    h_img, w_img = depth_np[0].shape
    xs_g = np.arange(w_img, dtype=np.float32)[None, :]
    ys_g = np.arange(h_img, dtype=np.float32)[:, None]

    coaster_masks: List[Optional[np.ndarray]] = []
    for i in range(n):
        em = eroded_masks[i]
        if masks[i] is None:
            coaster_masks.append(None)
            continue
        if em is None or not metas[i].get("has_table", False) or pcds_obj[i] is None or len(pcds_obj[i].points) < 40:
            coaster_masks.append(np.zeros_like(masks[i], dtype=np.uint8))
            continue
        pts_o = np.asarray(pcds_obj[i].points)
        c_o = pts_o.mean(axis=0)
        r_o = float(np.percentile(np.linalg.norm(pts_o[:, :2] - c_o[:2], axis=1), 92))
        pl = metas[i]["plane_abcd"]
        z_m = depth_np[i].astype(np.float32) / float(depth_scale)
        X_m = (xs_g - cx) * z_m / fx
        Y_m = (ys_g - cy) * z_m / fy
        h_tbl = pl[0] * X_m + pl[1] * Y_m + pl[2] * z_m + pl[3]
        d_hor = np.sqrt((X_m - c_o[0]) ** 2 + (Y_m - c_o[1]) ** 2)
        c_ring = (z_m >= 0.12) & (z_m <= 1.05) & (np.abs(h_tbl) <= 0.008) & (d_hor <= r_o + 0.075)
        cm = (c_ring & (~(masks[i] > 0))).astype(np.uint8)
        coaster_masks.append(cm)

    kp3d_scene, ok_scene, ab_scene = [], [], []
    kp3d_obj, ok_obj, ab_obj = [], [], []
    kp3d_coast, ok_coast, ab_coast = [], [], []
    for i in range(n):
        p_s, v_s, a_s = _sample_kp_3d_and_lab(kpts_np[i], depth_np[i], labs[i], K, depth_scale, None, None)
        p_o, v_o, a_o = _sample_kp_3d_and_lab(kpts_np[i], depth_np[i], labs[i], K, depth_scale, eroded_masks[i], None)
        p_c, v_c, a_c = _sample_kp_3d_and_lab(kpts_np[i], depth_np[i], labs[i], K, depth_scale, coaster_masks[i], None)
        kp3d_scene.append(p_s); ok_scene.append(v_s); ab_scene.append(a_s)
        kp3d_obj.append(p_o); ok_obj.append(v_o); ab_obj.append(a_o)
        kp3d_coast.append(p_c); ok_coast.append(v_c); ab_coast.append(a_c)

    # Require actual camera/background parallax across consecutive pairs before trusting `scene_anchored`!
    pass_ids = sorted({m["pass_id"] for m in metas})
    pass_scene_anchored: Dict[int, bool] = {}
    for pid in pass_ids:
        p_idx = [i for i, m in enumerate(metas) if m["pass_id"] == pid and masks[i] is not None]
        tbl_frac = sum(1 for i in p_idx if metas[i]["has_table"]) / float(max(1, len(p_idx)))
        med_hand = float(np.median([metas[i]["hand_ratio"] for i in p_idx])) if p_idx else 1.0
        if tbl_frac < 0.70 or med_hand >= 0.08 or len(p_idx) < 2:
            pass_scene_anchored[pid] = False
            continue
        bg_rots, bg_trans = [], []
        for a, b in zip(p_idx[:-1], p_idx[1:]):
            if (a, b) not in pair_matches:
                continue
            m01 = pair_matches[(a, b)]
            i0, i1 = m01[:, 0], m01[:, 1]
            bg_keep = ok_scene[a][i0] & ok_scene[b][i1] & (~ok_obj[a][i0]) & (~ok_obj[b][i1])
            if int(np.count_nonzero(bg_keep)) < 12:
                continue
            T_bg, _, _ = _ransac_kabsch_3d(kp3d_scene[a][i0[bg_keep]], kp3d_scene[b][i1[bg_keep]], 0.007, 400, 8)
            if T_bg is not None:
                tr = np.clip(0.5 * (np.trace(T_bg[:3, :3]) - 1.0), -1.0, 1.0)
                bg_rots.append(math.degrees(math.acos(float(tr))))
                bg_trans.append(float(np.linalg.norm(T_bg[:3, 3])) * 1000.0)
        # Stationary background across >= half of pairs => fixed camera (in-place turns/flips) => scene_anchored = False!
        has_cam_orbit = len(bg_rots) >= max(1, len(p_idx) // 2) and (
            float(np.median(bg_rots)) >= 5.0 or float(np.median(bg_trans)) >= 25.0
        )
        pass_scene_anchored[pid] = bool(has_cam_orbit)
    print(f"   [Stage 2] Pass anchoring modes (scene_anchored): {pass_scene_anchored}")

    def eval_pair(i: int, j: int, force_obj_only: bool = False, min_inl: int = 6):
        if (i, j) not in pair_matches:
            return None, 0, 999.0, False
        m01 = pair_matches[(i, j)]
        i0, i1 = m01[:, 0], m01[:, 1]
        same_pass = (metas[i]["pass_id"] == metas[j]["pass_id"])
        use_scene = same_pass and (not force_obj_only) and pass_scene_anchored.get(metas[i]["pass_id"], False)

        if use_scene:
            bg_only = ok_scene[i][i0] & ok_scene[j][i1] & (~ok_obj[i][i0]) & (~ok_obj[j][i1])
            bg_only = bg_only & (np.linalg.norm(ab_scene[i][i0] - ab_scene[j][i1], axis=1) <= 25.0)
            obj_cok = ok_obj[i][i0] & ok_obj[j][i1] & (np.linalg.norm(ab_obj[i][i0] - ab_obj[j][i1], axis=1) <= 18.0)
            keep = bg_only | obj_cok
            p_i = kp3d_scene[i][i0[keep]]
            p_j = kp3d_scene[j][i1[keep]]
            T_sc, n_inl, rmse = _ransac_kabsch_3d(p_i, p_j, inlier_thresh=0.0065, n_iter=1200, min_inliers=max(5, min_inl - 1))
            if T_sc is not None and pcds_obj[i] is not None and pcds_obj[j] is not None:
                ev = o3d.pipelines.registration.evaluate_registration(pcds_obj[i], pcds_obj[j], 0.014, T_sc)
                if ev.fitness >= 0.25:
                    return T_sc, n_inl, rmse, True

        keep = ok_obj[i][i0] & ok_obj[j][i1]
        is_color_pair = colorful_flags[i] or colorful_flags[j]
        if is_color_pair:
            ab_dist = np.linalg.norm(ab_obj[i][i0] - ab_obj[j][i1], axis=1)
            keep = keep & (ab_dist <= 22.0)
        eff_min_inl = max(min_inl, 9) if is_color_pair else max(min_inl, 16)
        p_i = kp3d_obj[i][i0[keep]]
        p_j = kp3d_obj[j][i1[keep]]
        T_ob, n_inl, rmse = _ransac_kabsch_3d(p_i, p_j, inlier_thresh=0.0065, n_iter=1200, min_inliers=eff_min_inl)
        if T_ob is not None and pcds_obj[i] is not None and pcds_obj[j] is not None:
            rot_deg_ob = math.degrees(math.acos(float(np.clip(0.5 * (np.trace(T_ob[:3, :3]) - 1.0), -1.0, 1.0))))
            if (is_color_pair or force_obj_only or rot_deg_ob >= 6.0):
                ev = o3d.pipelines.registration.evaluate_registration(pcds_obj[i], pcds_obj[j], 0.014, T_ob)
                if ev.fitness >= 0.25:
                    return T_ob, n_inl, rmse, False

        # Co-rotating coaster / small pad fallback when camera is stationary & object is textureless
        if same_pass and (not use_scene) and metas[i].get("has_table", False) and metas[j].get("has_table", False):
            keep_c = ok_coast[i][i0] & ok_coast[j][i1]
            keep_c = keep_c & (np.linalg.norm(ab_coast[i][i0] - ab_coast[j][i1], axis=1) <= 22.0)
            p_ic = kp3d_coast[i][i0[keep_c]]
            p_jc = kp3d_coast[j][i1[keep_c]]
            T_c, n_inl_c, rmse_c = _ransac_kabsch_3d(p_ic, p_jc, inlier_thresh=0.0065, n_iter=900, min_inliers=8)
            if T_c is not None and pcds_obj[i] is not None and pcds_obj[j] is not None:
                tr_c = np.clip(0.5 * (np.trace(T_c[:3, :3]) - 1.0), -1.0, 1.0)
                rot_deg_c = math.degrees(math.acos(float(tr_c)))
                if rot_deg_c >= 8.0:
                    bg_out = (~ok_coast[i][i0]) & (~ok_coast[j][i1]) & ok_scene[i][i0] & ok_scene[j][i1]
                    bg_same = False
                    if int(np.count_nonzero(bg_out)) >= 6:
                        pb_i = kp3d_scene[i][i0[bg_out]]
                        pb_j = kp3d_scene[j][i1[bg_out]]
                        pb_tf = (pb_i @ T_c[:3, :3].T) + T_c[:3, 3]
                        if float(np.median(np.linalg.norm(pb_tf - pb_j, axis=1))) < 0.012:
                            bg_same = True
                    if not bg_same:
                        ev_c = o3d.pipelines.registration.evaluate_registration(pcds_obj[i], pcds_obj[j], 0.012, T_c)
                        if ev_c.fitness >= 0.35:
                            return T_c, n_inl_c, rmse_c, False
        return None, n_inl, rmse, False

    return pair_matches, pass_scene_anchored, eval_pair, colorful_flags


def _make_o3d_cloud(bgr: np.ndarray, dep_mm: np.ndarray, K_o3d, depth_scale: float,
                    mask: Optional[np.ndarray], scene_mode: bool, voxel: float = 0.0025):
    d_m = dep_mm.astype(np.float32) / float(depth_scale)
    d_m[~np.isfinite(d_m)] = 0.0
    if scene_mode:
        d_m[(d_m < 0.10) | (d_m > 1.15)] = 0.0
    else:
        if mask is not None:
            d_m[mask == 0] = 0.0
        d_m[(d_m < 0.10) | (d_m > 1.10)] = 0.0

    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
        o3d.geometry.Image(rgb),
        o3d.geometry.Image(d_m),
        depth_scale=1.0,
        depth_trunc=1.20,
        convert_rgb_to_intensity=False,
    )
    pcd = o3d.geometry.PointCloud.create_from_rgbd_image(rgbd, K_o3d)
    if voxel > 0:
        pcd = pcd.voxel_down_sample(voxel)
    if len(pcd.points) >= 30:
        pcd.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=max(0.008, voxel * 3.5), max_nn=30))
        pcd.orient_normals_towards_camera_location(np.zeros(3, dtype=np.float64))
    return pcd


def _refine_pair_icp(pcd_src, pcd_dst, T_init: np.ndarray, colorful: bool) -> Tuple[np.ndarray, float, float]:
    T = T_init.copy()
    criteria = o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=25)
    for dist in (0.008, 0.0035):
        if len(pcd_src.points) < 40 or len(pcd_dst.points) < 40:
            break
        try:
            est = (o3d.pipelines.registration.TransformationEstimationForColoredICP()
                   if (colorful and dist < 0.005)
                   else o3d.pipelines.registration.TransformationEstimationPointToPlane())
            res = o3d.pipelines.registration.registration_icp(pcd_src, pcd_dst, dist, T, est, criteria)
            if res.fitness > 0.08:
                T = res.transformation
        except Exception:
            break
    ev = o3d.pipelines.registration.evaluate_registration(pcd_src, pcd_dst, 0.005, T)
    return T, float(ev.fitness), float(ev.inlier_rmse)


def _solve_component_pgo(comp_nodes: List[int], edges: List[Tuple[int, int, np.ndarray, float]],
                         pcds_scene, pcds_obj, scene_flags) -> Dict[int, np.ndarray]:
    if len(comp_nodes) == 1:
        return {comp_nodes[0]: np.eye(4, dtype=np.float64)}

    import heapq
    comp_set = set(comp_nodes)
    local_idx = {g: k for k, g in enumerate(comp_nodes)}
    comp_edges = [(i, j, T_ji, float(w)) for i, j, T_ji, w in edges if i in comp_set and j in comp_set]
    edge_map: Dict[Tuple[int, int], Tuple[np.ndarray, float]] = {}
    for i, j, T_ji, w in comp_edges:
        if (i, j) not in edge_map or w > edge_map[(i, j)][1]:
            edge_map[(i, j)] = (T_ji, w)
            edge_map[(j, i)] = (np.linalg.inv(T_ji), w)

    tri_stats: Dict[Tuple[int, int], Tuple[int, int]] = {}
    kept_edges = []
    dropped_edges = []
    for edge in comp_edges:
        i, j, T_ji, w = edge
        t_ok, t_bad = 0, 0
        for k in comp_nodes:
            if k == i or k == j:
                continue
            if (i, k) in edge_map and (k, j) in edge_map:
                T_pred = edge_map[(k, j)][0] @ edge_map[(i, k)][0]
                ang_3 = math.degrees(math.acos(max(-1.0, min(1.0, 0.5 * (float(np.trace(T_pred[:3, :3].T @ T_ji[:3, :3])) - 1.0)))))
                if ang_3 <= 18.0:
                    t_ok += 1
                elif ang_3 >= 28.0:
                    t_bad += 1
        tri_stats[(i, j)] = (t_ok, t_bad)
        if abs(local_idx[i] - local_idx[j]) > 1 and t_ok == 0 and t_bad >= 1:
            dropped_edges.append(edge)
        else:
            kept_edges.append(edge)

    # Restore dropped edges in weight order only if needed to keep component connected
    parent_uf = {g: g for g in comp_nodes}
    def _uf_find(x):
        while parent_uf[x] != x:
            parent_uf[x] = parent_uf[parent_uf[x]]
            x = parent_uf[x]
        return x
    for i, j, _, _ in kept_edges:
        ri, rj = _uf_find(i), _uf_find(j)
        if ri != rj:
            parent_uf[rj] = ri
    for edge in sorted(dropped_edges, key=lambda e: -e[3]):
        ri, rj = _uf_find(edge[0]), _uf_find(edge[1])
        if ri != rj:
            parent_uf[rj] = ri
            kept_edges.append(edge)

    adj_pgo = {g: [] for g in comp_nodes}
    for i, j, T_ji, w in kept_edges:
        t_ok, _ = tri_stats[(i, j)]
        prio = (1 if t_ok > 0 else 0, 1 if abs(local_idx[i] - local_idx[j]) == 1 else 0, float(w))
        adj_pgo[i].append((j, T_ji, prio))
        adj_pgo[j].append((i, np.linalg.inv(T_ji), prio))

    # Prim's Maximum Spanning Tree prioritizing triangle-supported & consecutive edges
    root = comp_nodes[0]
    init_poses: Dict[int, np.ndarray] = {root: np.eye(4, dtype=np.float64)}
    tree_edges = set()
    heap = []
    for v, T_v_from_u, prio in adj_pgo[root]:
        heapq.heappush(heap, (-prio[0], -prio[1], -prio[2], root, v, T_v_from_u))
    while heap and len(init_poses) < len(comp_nodes):
        _, _, _, u, v, T_v_from_u = heapq.heappop(heap)
        if v in init_poses:
            continue
        init_poses[v] = init_poses[u] @ np.linalg.inv(T_v_from_u)
        tree_edges.add((min(u, v), max(u, v)))
        for nxt, T_nxt_from_v, nxt_prio in adj_pgo[v]:
            if nxt not in init_poses:
                heapq.heappush(heap, (-nxt_prio[0], -nxt_prio[1], -nxt_prio[2], v, nxt, T_nxt_from_v))

    pg = o3d.pipelines.registration.PoseGraph()
    for g in comp_nodes:
        pg.nodes.append(o3d.pipelines.registration.PoseGraphNode(init_poses[g]))

    for i, j, T_j_from_i, weight in kept_edges:
        li, lj = local_idx[i], local_idx[j]
        is_tree = (min(i, j), max(i, j)) in tree_edges
        info = np.eye(6, dtype=np.float64) * max(10.0, weight * 100.0)
        pg.edges.append(
            o3d.pipelines.registration.PoseGraphEdge(li, lj, T_j_from_i, info, uncertain=(not is_tree))
        )

    option = o3d.pipelines.registration.GlobalOptimizationOption(
        max_correspondence_distance=0.008,
        edge_prune_threshold=0.25,
        preference_loop_closure=1.5,
        reference_node=local_idx[root],
    )
    o3d.pipelines.registration.global_optimization(
        pg,
        o3d.pipelines.registration.GlobalOptimizationLevenbergMarquardt(),
        o3d.pipelines.registration.GlobalOptimizationConvergenceCriteria(),
        option,
    )
    return {g: np.asarray(pg.nodes[local_idx[g]].pose, dtype=np.float64) for g in comp_nodes}


def _mean_nn_color_error(src: o3d.geometry.PointCloud, dst: o3d.geometry.PointCloud,
                         T_dst_from_src: np.ndarray, max_dist: float = 0.006) -> float:
    if not src.has_colors() or not dst.has_colors() or len(src.points) < 20 or len(dst.points) < 20:
        return 0.0
    from scipy.spatial import cKDTree
    s_pts = (np.asarray(src.points) @ T_dst_from_src[:3, :3].T) + T_dst_from_src[:3, 3]
    d_pts = np.asarray(dst.points)
    tree = cKDTree(d_pts)
    dists, nn_idx = tree.query(s_pts, distance_upper_bound=max_dist)
    valid = np.isfinite(dists)
    if int(np.count_nonzero(valid)) < 20:
        return 1.0
    s_col = np.asarray(src.colors)[valid]
    d_col = np.asarray(dst.colors)[nn_idx[valid]]
    return float(np.mean(np.linalg.norm(s_col - d_col, axis=1)))


def _estimate_volumetric_center_3d(pts: np.ndarray, has_table: bool, plane_abcd: np.ndarray) -> np.ndarray:
    """Push 2.5D front-shell centroid inward along view ray so rotation pivots never drift off-center."""
    if len(pts) < 10:
        return np.zeros(3, dtype=np.float64)
    p_mean = pts.mean(axis=0)
    if has_table:
        n_up = np.asarray(plane_abcd[:3], dtype=np.float64)
        n_up = n_up / max(1e-9, float(np.linalg.norm(n_up)))
    else:
        n_up = np.array([0.0, -1.0, 0.0], dtype=np.float64)

    dep_axis = p_mean - float(np.dot(p_mean, n_up)) * n_up
    dn = float(np.linalg.norm(dep_axis))
    if dn < 1e-5:
        dep_axis = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        dep_axis = dep_axis - float(np.dot(dep_axis, n_up)) * n_up
        dep_axis /= max(1e-9, float(np.linalg.norm(dep_axis)))
    else:
        dep_axis /= dn
    lat_axis = np.cross(n_up, dep_axis)
    lat_axis /= max(1e-9, float(np.linalg.norm(lat_axis)))

    u_lat = pts @ lat_axis
    u_dep = pts @ dep_axis
    u_h = pts @ n_up
    lat_lo, lat_hi = float(np.percentile(u_lat, 3)), float(np.percentile(u_lat, 97))
    w_lat = max(0.01, lat_hi - lat_lo)
    dep_front = float(np.percentile(u_dep, 5))
    dep_back = float(np.percentile(u_dep, 95))
    d_est = max(dep_back - dep_front, 0.82 * w_lat)
    dep_c = dep_front + 0.5 * d_est
    lat_c = 0.5 * (lat_lo + lat_hi)
    h_c = 0.5 * (float(np.percentile(u_h, 3)) + float(np.percentile(u_h, 97)))
    return lat_c * lat_axis + dep_c * dep_axis + h_c * n_up


def _compute_cam_normal_map(
    dep_mm: np.ndarray,
    mask: np.ndarray,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    depth_scale: float,
) -> np.ndarray:
    """Compute camera-facing 3D surface normals (H, W, 3) cleanly inside foreground mask."""
    h, w = dep_mm.shape
    nrm = np.zeros((h, w, 3), dtype=np.float32)
    if h < 5 or w < 5:
        return nrm
    z = dep_mm.astype(np.float32) / float(depth_scale)
    valid = (z > 0.05) & (mask > 0)
    u = np.arange(w, dtype=np.float32)[None, :]
    v = np.arange(h, dtype=np.float32)[:, None]
    X = (u - np.float32(cx)) * z / np.float32(fx)
    Y = (v - np.float32(cy)) * z / np.float32(fy)
    P = np.stack([X, Y, z], axis=-1)

    du = P[2:-2, 3:-1] - P[2:-2, 1:-3]
    dv = P[3:-1, 2:-2] - P[1:-3, 2:-2]
    cr = np.cross(dv, du)
    lens = np.linalg.norm(cr, axis=-1, keepdims=True)
    ok = (
        valid[2:-2, 2:-2]
        & valid[2:-2, 3:-1]
        & valid[2:-2, 1:-3]
        & valid[3:-1, 2:-2]
        & valid[1:-3, 2:-2]
        & (np.abs(z[2:-2, 3:-1] - z[2:-2, 1:-3]) < 0.025)
        & (np.abs(z[3:-1, 2:-2] - z[1:-3, 2:-2]) < 0.025)
    )
    cr = cr / np.maximum(lens, 1e-9)
    dots = np.sum(cr * (-P[2:-2, 2:-2]), axis=-1, keepdims=True)
    cr = np.where(dots < 0.0, -cr, cr)
    nrm[2:-2, 2:-2] = np.where(ok[..., None] & (lens > 1e-9), cr, 0.0)
    return nrm


def _projective_surface_score(
    pts_src: np.ndarray,
    nrms_src: np.ndarray,
    T_dst_from_src: np.ndarray,
    mdil_dst: np.ndarray,
    mask_dst: np.ndarray,
    dep_dst_m: np.ndarray,
    nrm_map_dst: np.ndarray,
    K: np.ndarray,
    dist_thr: float = 0.008,
    cos_nrm_thr: float = 0.50,
) -> Tuple[float, float, float, float]:
    """Visibility-normalized projective depth-ray + normal score (ray_fit, conflict, viol, ray_rmse)."""
    n_tot = len(pts_src)
    if n_tot < 20 or len(nrms_src) != n_tot:
        return 0.0, 1.0, 1.0, 999.0
    pc = (pts_src @ T_dst_from_src[:3, :3].T) + T_dst_from_src[:3, 3]
    nc = nrms_src @ T_dst_from_src[:3, :3].T
    z = pc[:, 2]
    fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
    h_img, w_img = dep_dst_m.shape
    ui = np.round(pc[:, 0] * fx / np.maximum(1e-6, z) + cx).astype(np.int32)
    vi = np.round(pc[:, 1] * fy / np.maximum(1e-6, z) + cy).astype(np.int32)
    inb = (z > 0.10) & (ui >= 0) & (ui < w_img) & (vi >= 0) & (vi < h_img)
    n_inb = int(np.count_nonzero(inb))
    if n_inb < 20:
        return 0.0, 1.0, 1.0, 999.0

    u_s, v_s, z_s = ui[inb], vi[inb], z[inb]
    d_at = dep_dst_m[v_s, u_s]
    out_mdil = mdil_dst[v_s, u_s] == 0
    in_mask = mask_dst[v_s, u_s] > 0
    empty_air = (d_at <= 0.05) | (d_at > z_s + 0.015)
    viol = float(np.count_nonzero(out_mdil & empty_air)) / float(n_inb)

    pc_inb = pc[inb]
    nc_inb = nc[inb]
    ray_dir = -pc_inb / np.maximum(np.linalg.norm(pc_inb, axis=1, keepdims=True), 1e-9)
    cos_vis = np.sum(nc_inb * ray_dir, axis=1)

    occluded_behind = in_mask & (d_at > 0.05) & (z_s > d_at + 0.015)
    vis = (cos_vis > 0.18) & (~occluded_behind)
    n_vis = int(np.count_nonzero(vis))
    if n_vis < max(30, int(0.28 * n_tot)):
        return 0.0, 1.0, viol, 999.0

    z_v = z_s[vis]
    d_v = d_at[vis]
    in_m_v = in_mask[vis] & (d_v > 0.05)
    conflict_mask = (in_m_v & (z_v < d_v - 0.012)) | (out_mdil[vis] & empty_air[vis])
    conflict = float(np.count_nonzero(conflict_mask)) / float(n_vis)

    dz = np.abs(z_v - d_v)
    n_dst_v = nrm_map_dst[v_s[vis], u_s[vis]]
    n_dst_len = np.linalg.norm(n_dst_v, axis=1)
    n_dot = np.sum(nc_inb[vis] * n_dst_v, axis=1)
    nrm_ok = (n_dst_len < 0.5) | (n_dot >= cos_nrm_thr)
    matched = in_m_v & (dz <= dist_thr) & nrm_ok
    cov_factor = min(1.0, (float(n_vis) / max(1.0, 0.42 * float(n_tot))) ** 0.20)
    ray_fit = (float(np.count_nonzero(matched)) / float(n_vis)) * cov_factor
    ray_rmse = float(np.sqrt(np.mean(dz[matched] ** 2))) if np.any(matched) else 0.025
    return ray_fit, conflict, viol, ray_rmse


def _icp_translation_only(
    pts_s: np.ndarray,
    t_init: np.ndarray,
    R_fixed: np.ndarray,
    pts_d: np.ndarray,
    nrms_d: np.ndarray,
    tree_d,
    max_dist: float = 0.020,
    iters: int = 10,
) -> np.ndarray:
    """Point-to-plane ICP solving only 3D translation while locking R_fixed against symmetric unwinding."""
    pts_rot = pts_s @ R_fixed.T
    t = np.array(t_init, dtype=np.float64, copy=True)
    reg = 1e-6 * np.eye(3, dtype=np.float64)
    for _ in range(iters):
        p_cur = pts_rot + t
        dists, nn_idx = tree_d.query(p_cur, distance_upper_bound=max_dist)
        valid = np.isfinite(dists)
        if int(np.count_nonzero(valid)) < 25:
            break
        n = nrms_d[nn_idx[valid]]
        diff = pts_d[nn_idx[valid]] - p_cur[valid]
        rhs = np.sum(n * diff, axis=1)
        A = n.T @ n + reg
        b_vec = n.T @ rhs
        try:
            dt = np.linalg.solve(A, b_vec)
        except np.linalg.LinAlgError:
            break
        dn = float(np.linalg.norm(dt))
        if dn > 0.05:
            dt = dt * (0.05 / dn)
        t += dt
        if dn < 1e-5:
            break
    return t


def _solve_geometric_pair_6dof(
    a: int,
    b: int,
    geom_cache: dict,
    metas: List[dict],
    K: np.ndarray,
    colorful: bool,
    allow_ambiguous: bool = True,
) -> Tuple[Optional[np.ndarray], float, float, bool]:
    """Pivot-free 6-DoF geometric alignment (volumetric pushback + yaw-locked backup + projective scoring)."""
    from scipy.spatial import cKDTree
    from scipy.spatial.transform import Rotation as SciR

    pcd_ca, pcd_ma, pts_ca, nrms_ca, c_a, mdil_a, mask_a, dm_a, nrm_a, fpfh_a = geom_cache[a]
    pcd_cb, pcd_mb, pts_cb, nrms_cb, c_b, mdil_b, mask_b, dm_b, nrm_b, fpfh_b = geom_cache[b]
    if len(pts_ca) < 40 or len(pts_cb) < 40:
        return None, 0.0, 999.0, False

    tree_cb = cKDTree(pts_cb)
    pts_ma_sub = np.asarray(pcd_ma.points)
    nrms_ma_sub = np.asarray(pcd_ma.normals)
    pts_mb_sub = np.asarray(pcd_mb.points)
    nrms_mb_sub = np.asarray(pcd_mb.normals)
    tree_mb = cKDTree(pts_mb_sub)

    seeds: List[np.ndarray] = []
    if metas[a].get("has_table", False) or metas[b].get("has_table", False):
        n_ref = metas[a]["plane_abcd"][:3] if metas[a].get("has_table", False) else metas[b]["plane_abcd"][:3]
        n_up = np.asarray(n_ref, dtype=np.float64)
        n_up /= max(1e-9, float(np.linalg.norm(n_up)))
        for yaw_deg in range(0, 360, 15):
            R_rot = SciR.from_rotvec(np.radians(yaw_deg) * n_up).as_matrix()
            T_s = np.eye(4, dtype=np.float64)
            T_s[:3, :3] = R_rot
            T_s[:3, 3] = c_b - R_rot @ c_a
            seeds.append(T_s)

    if fpfh_a is not None and fpfh_b is not None:
        try:
            fr = o3d.pipelines.registration.registration_ransac_based_on_feature_matching(
                pcd_ca, pcd_cb, fpfh_a, fpfh_b, True, 0.012,
                o3d.pipelines.registration.TransformationEstimationPointToPoint(False), 3,
                [
                    o3d.pipelines.registration.CorrespondenceCheckerBasedOnEdgeLength(0.88),
                    o3d.pipelines.registration.CorrespondenceCheckerBasedOnDistance(0.012),
                ],
                o3d.pipelines.registration.RANSACConvergenceCriteria(12000, 0.995),
            )
            if fr.fitness > 0.08:
                seeds.append(np.asarray(fr.transformation, dtype=np.float64))
        except Exception:
            pass

    if not seeds:
        T_id = np.eye(4, dtype=np.float64)
        T_id[:3, 3] = c_b - c_a
        seeds.append(T_id)

    def _score_coarse(T_cand: np.ndarray) -> Tuple[bool, float]:
        T_inv = np.linalg.inv(T_cand)
        rf_ab, cf_ab, vl_ab, rm_ab = _projective_surface_score(
            pts_ca, nrms_ca, T_cand, mdil_b, mask_b, dm_b, nrm_b, K, dist_thr=0.011, cos_nrm_thr=0.45)
        rf_ba, cf_ba, vl_ba, rm_ba = _projective_surface_score(
            pts_cb, nrms_cb, T_inv, mdil_a, mask_a, dm_a, nrm_a, K, dist_thr=0.011, cos_nrm_thr=0.45)
        bi_ray_fit = 0.5 * (rf_ab + rf_ba)
        bi_conflict = 0.5 * (cf_ab + cf_ba)
        max_viol = max(vl_ab, vl_ba)
        bi_ray_rmse = 0.5 * (rm_ab + rm_ba)
        if bi_ray_fit < 0.42 or max_viol > 0.052 or bi_conflict > 0.09:
            return False, -1e9
        c_pen = (2.2 * _mean_nn_color_error(pcd_ca, pcd_cb, T_cand, 0.010)) if colorful else 0.0
        sc_val = bi_ray_fit - 3.5 * bi_conflict - 4.5 * max_viol - 12.0 * bi_ray_rmse - c_pen
        return True, sc_val

    crit_fast = o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=12)
    pt2pl = o3d.pipelines.registration.TransformationEstimationPointToPlane()
    scored_coarse: List[Tuple[float, np.ndarray]] = []
    for T_s in seeds:
        try:
            r1 = o3d.pipelines.registration.registration_icp(pcd_ca, pcd_cb, 0.025, T_s, pt2pl, crit_fast)
            if r1.fitness < 0.14:
                continue
            r2 = o3d.pipelines.registration.registration_icp(pcd_ca, pcd_cb, 0.011, r1.transformation, pt2pl, crit_fast)
            T_c = np.asarray(r2.transformation if r2.fitness >= 0.14 else r1.transformation, dtype=np.float64)
        except Exception:
            continue
        ok_c, sc_c = _score_coarse(T_c)
        if ok_c:
            scored_coarse.append((sc_c, T_c))

    crit_fine = o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=24)
    crit_tiny = o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=3)
    best_T, best_sc, best_fit, best_rmse = None, -1e9, 0.0, 999.0

    def _eval_fine(T_cand: np.ndarray) -> Tuple[bool, float, float, float, float]:
        T_inv = np.linalg.inv(T_cand)
        ev_fwd = o3d.pipelines.registration.evaluate_registration(pcd_ma, pcd_mb, 0.006, T_cand)
        ev_bwd = o3d.pipelines.registration.evaluate_registration(pcd_mb, pcd_ma, 0.006, T_inv)
        if ev_fwd.fitness < 0.08 or ev_bwd.fitness < 0.08:
            return False, -1e9, 0.0, 999.0, 1.0
        bi_rmse_val = 0.5 * (float(ev_fwd.inlier_rmse) + float(ev_bwd.inlier_rmse))
        rf_ab, cf_ab, vl_ab, _ = _projective_surface_score(
            pts_ma_sub, nrms_ma_sub, T_cand, mdil_b, mask_b, dm_b, nrm_b, K, dist_thr=0.0075, cos_nrm_thr=0.50)
        rf_ba, cf_ba, vl_ba, _ = _projective_surface_score(
            pts_mb_sub, nrms_mb_sub, T_inv, mdil_a, mask_a, dm_a, nrm_a, K, dist_thr=0.0075, cos_nrm_thr=0.50)
        bi_ray = 0.5 * (rf_ab + rf_ba)
        bi_conf = 0.5 * (cf_ab + cf_ba)
        mx_vl = max(vl_ab, vl_ba)
        col_err = _mean_nn_color_error(pcd_ma, pcd_mb, T_cand, 0.006) if colorful else 0.0
        sc_val = bi_ray - 3.5 * bi_conf - 4.5 * mx_vl - 14.0 * bi_rmse_val - (2.5 * col_err if colorful else 0.0)
        col_gate = (not colorful) or (col_err <= 0.28)
        ok_val = (bi_ray >= 0.54) and (mx_vl <= 0.038) and (bi_conf <= 0.065) and (bi_rmse_val <= 0.0065) and col_gate
        return ok_val, sc_val, bi_ray, bi_rmse_val, mx_vl

    # Phase 1: Pure unconstrained 6-DoF ICP
    if scored_coarse:
        scored_coarse.sort(key=lambda x: -x[0])
        for _, T_init in scored_coarse[:8]:
            T_fin = T_init
            try:
                rf1 = o3d.pipelines.registration.registration_icp(pcd_ma, pcd_mb, 0.010, T_fin, pt2pl, crit_fine)
                if rf1.fitness >= 0.15:
                    T_fin = np.asarray(rf1.transformation, dtype=np.float64)
                rf2 = o3d.pipelines.registration.registration_icp(pcd_ma, pcd_mb, 0.0045, T_fin, pt2pl, crit_fine)
                if rf2.fitness >= 0.15:
                    T_fin = np.asarray(rf2.transformation, dtype=np.float64)
                if colorful:
                    try:
                        rc = o3d.pipelines.registration.registration_icp(
                            pcd_ma, pcd_mb, 0.0045, T_fin,
                            o3d.pipelines.registration.TransformationEstimationForColoredICP(), crit_fine)
                        if rc.fitness >= 0.20:
                            T_fin = np.asarray(rc.transformation, dtype=np.float64)
                    except RuntimeError:
                        pass
            except Exception:
                continue
            ok_c, sc_c, fit_c, rmse_c, _ = _eval_fine(T_fin)
            if ok_c and sc_c > best_sc:
                best_sc = sc_c
                best_T = T_fin
                best_fit = fit_c
                best_rmse = rmse_c

    # Phase 2: Yaw-locked translation-only rescue STRICTLY if Phase 1 failed & allow_ambiguous
    if best_T is None and allow_ambiguous:
        locked_coarse: List[Tuple[float, np.ndarray]] = []
        for T_s in seeds:
            t_lk = _icp_translation_only(pts_ca, T_s[:3, 3], T_s[:3, :3], pts_cb, nrms_cb, tree_cb, max_dist=0.022, iters=10)
            T_lk = np.eye(4, dtype=np.float64)
            T_lk[:3, :3] = T_s[:3, :3]
            T_lk[:3, 3] = t_lk
            ok_lk, sc_lk = _score_coarse(T_lk)
            if ok_lk:
                locked_coarse.append((sc_lk, T_lk))
        locked_coarse.sort(key=lambda x: -x[0])
        for _, T_init in locked_coarse[:4]:
            t_f_lk = _icp_translation_only(
                pts_ma_sub, T_init[:3, 3], T_init[:3, :3], pts_mb_sub, nrms_mb_sub, tree_mb, max_dist=0.010, iters=10)
            T_fin_lk = np.eye(4, dtype=np.float64)
            T_fin_lk[:3, :3] = T_init[:3, :3]
            T_fin_lk[:3, 3] = t_f_lk
            cands_lk = [T_fin_lk]
            try:
                r3 = o3d.pipelines.registration.registration_icp(pcd_ma, pcd_mb, 0.004, T_fin_lk, pt2pl, crit_tiny)
                if r3.fitness >= 0.15:
                    cands_lk.insert(0, np.asarray(r3.transformation, dtype=np.float64))
            except Exception:
                pass
            for T_cand in cands_lk:
                ok_c, sc_c, fit_c, rmse_c, _ = _eval_fine(T_cand)
                if ok_c and sc_c > best_sc:
                    best_sc = sc_c
                    best_T = T_cand
                    best_fit = fit_c
                    best_rmse = rmse_c

    if best_T is None:
        return None, 0.0, 999.0, False

    is_ambiguous = False
    if (not colorful) and (metas[a].get("has_table", False) or metas[b].get("has_table", False)):
        n_ref_am = metas[a]["plane_abcd"][:3] if metas[a].get("has_table", False) else metas[b]["plane_abcd"][:3]
        n_up_am = np.asarray(n_ref_am, dtype=np.float64)
        n_up_am /= max(1e-9, float(np.linalg.norm(n_up_am)))
        R_best = best_T[:3, :3]
        for d_deg in (-35.0, 35.0):
            R_pert = SciR.from_rotvec(math.radians(d_deg) * n_up_am).as_matrix() @ R_best
            t_pert = _icp_translation_only(
                pts_ca, c_b - R_pert @ c_a, R_pert, pts_cb, nrms_cb, tree_cb, max_dist=0.022, iters=10)
            T_pert = np.eye(4, dtype=np.float64)
            T_pert[:3, :3] = R_pert
            T_pert[:3, 3] = t_pert
            rf_p1, cf_p1, vl_p1, _ = _projective_surface_score(
                pts_ca, nrms_ca, T_pert, mdil_b, mask_b, dm_b, nrm_b, K, dist_thr=0.009, cos_nrm_thr=0.48)
            rf_p2, cf_p2, vl_p2, _ = _projective_surface_score(
                pts_cb, nrms_cb, np.linalg.inv(T_pert), mdil_a, mask_a, dm_a, nrm_a, K, dist_thr=0.009, cos_nrm_thr=0.48)
            if (0.5 * (rf_p1 + rf_p2) >= best_fit - 0.045) and (max(vl_p1, vl_p2) <= 0.038) and (0.5 * (cf_p1 + cf_p2) <= 0.065):
                is_ambiguous = True
                break
    if is_ambiguous and (not allow_ambiguous):
        return None, 0.0, 999.0, True
    return best_T, best_fit, best_rmse, is_ambiguous


def _is_mechanical_planar_mesh(mesh: o3d.geometry.TriangleMesh) -> bool:
    """Detect whether a TSDF mesh is dominated by sharp planar CAD faces after local normal smoothing."""
    tris = np.asarray(mesh.triangles, dtype=np.int64)
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    if len(tris) < 80:
        return False
    v0, v1, v2 = verts[tris[:, 0]], verts[tris[:, 1]], verts[tris[:, 2]]
    cr = np.cross(v1 - v0, v2 - v0)
    areas = 0.5 * np.linalg.norm(cr, axis=1)
    tot_a = float(np.sum(areas))
    if tot_a <= 1e-10:
        return False
    norms = cr / np.maximum(2.0 * areas[:, None], 1e-12)

    # 2 iterations of area-weighted face-neighbor normal smoothing to suppress Marching-Cubes staircases
    v_to_f: List[List[int]] = [[] for _ in range(len(verts))]
    for fi, (a_i, b_i, c_i) in enumerate(tris):
        v_to_f[a_i].append(fi); v_to_f[b_i].append(fi); v_to_f[c_i].append(fi)
    src_idx, dst_idx = [], []
    for fi, (a_i, b_i, c_i) in enumerate(tris):
        nbrs = (set(v_to_f[a_i]) | set(v_to_f[b_i]) | set(v_to_f[c_i])) - {fi}
        if nbrs:
            src_idx.extend([fi] * len(nbrs))
            dst_idx.extend(nbrs)
    if src_idx:
        src_arr = np.asarray(src_idx, dtype=np.int64)
        dst_arr = np.asarray(dst_idx, dtype=np.int64)
        for _ in range(2):
            accum = norms * np.maximum(areas[:, None], 1e-12)
            np.add.at(accum, src_arr, norms[dst_arr] * np.maximum(areas[dst_arr, None], 1e-12))
            norms = accum / np.maximum(np.linalg.norm(accum, axis=1, keepdims=True), 1e-12)

    q = np.round(norms * 3.5).astype(np.int32)
    bins_area: Dict[Tuple[int, int, int], float] = {}
    bins_vec: Dict[Tuple[int, int, int], np.ndarray] = {}
    for b_key, a_val, n_val in zip(map(tuple, q), areas, norms):
        bins_area[b_key] = bins_area.get(b_key, 0.0) + float(a_val)
        if b_key not in bins_vec:
            bins_vec[b_key] = float(a_val) * n_val
        else:
            bins_vec[b_key] = bins_vec[b_key] + float(a_val) * n_val

    ranked = sorted(bins_area.items(), key=lambda kv: -kv[1])
    top8_frac = sum(a for _, a in ranked[:8]) / tot_a
    if top8_frac < 0.50:
        return False

    major_dirs = []
    for b_key, a_val in ranked:
        if a_val < 0.08 * tot_a:
            break
        v_dir = bins_vec[b_key]
        vn = float(np.linalg.norm(v_dir))
        if vn > 1e-9:
            major_dirs.append(v_dir / vn)

    for ii in range(len(major_dirs)):
        for jj in range(ii + 1, len(major_dirs)):
            if abs(float(np.dot(major_dirs[ii], major_dirs[jj]))) <= 0.28:
                return True
    return False


def _bilateral_crease_smooth(
    mesh: o3d.geometry.TriangleMesh,
    normal_iters: int = 4,
    vertex_iters: int = 6,
    sigma_deg: float = 25.0,
) -> o3d.geometry.TriangleMesh:
    """Crease-preserving Sun bilateral normal filter in pure NumPy (keeps vertex_colors intact)."""
    verts = np.asarray(mesh.vertices, dtype=np.float64).copy()
    tris = np.asarray(mesh.triangles, dtype=np.int64)
    if len(tris) < 20:
        return mesh
    v_to_f: List[List[int]] = [[] for _ in range(len(verts))]
    for fi, (a, b, c) in enumerate(tris):
        v_to_f[a].append(fi); v_to_f[b].append(fi); v_to_f[c].append(fi)
    src, dst = [], []
    for fi, (a, b, c) in enumerate(tris):
        nbrs = (set(v_to_f[a]) | set(v_to_f[b]) | set(v_to_f[c])) - {fi}
        if nbrs:
            src.extend([fi] * len(nbrs))
            dst.extend(nbrs)
    if not src:
        return mesh
    src = np.asarray(src, dtype=np.int64)
    dst = np.asarray(dst, dtype=np.int64)
    v0, v1, v2 = verts[tris[:, 0]], verts[tris[:, 1]], verts[tris[:, 2]]
    centroids = (v0 + v1 + v2) / 3.0
    cr = np.cross(v1 - v0, v2 - v0)
    areas = 0.5 * np.linalg.norm(cr, axis=1)
    normals = cr / np.maximum(2.0 * areas[:, None], 1e-12)
    sigma_s = max(float(np.median(np.linalg.norm(v1 - v0, axis=1))) * 2.0, 1e-4)
    sigma_r = 2.0 * math.sin(math.radians(sigma_deg) * 0.5)
    w_spatial = np.exp(-np.sum((centroids[src] - centroids[dst]) ** 2, axis=1) / (2.0 * sigma_s ** 2)) * np.maximum(areas[dst], 1e-10)
    for _ in range(normal_iters):
        dn = normals[src] - normals[dst]
        w = w_spatial * np.exp(-np.sum(dn * dn, axis=1) / (2.0 * sigma_r ** 2))
        accum = normals * np.maximum(areas[:, None], 1e-10)
        np.add.at(accum, src, normals[dst] * w[:, None])
        normals = accum / np.maximum(np.linalg.norm(accum, axis=1, keepdims=True), 1e-12)
    vf_v = tris.reshape(-1)
    vf_f = np.repeat(np.arange(len(tris), dtype=np.int64), 3)
    v_deg = np.maximum(np.bincount(vf_v, minlength=len(verts)).astype(np.float64), 1.0)
    for _ in range(vertex_iters):
        c_cur = (verts[tris[:, 0]] + verts[tris[:, 1]] + verts[tris[:, 2]]) / 3.0
        proj = np.sum((c_cur[vf_f] - verts[vf_v]) * normals[vf_f], axis=1)
        disp = np.zeros_like(verts)
        np.add.at(disp, vf_v, normals[vf_f] * proj[:, None])
        verts += disp / v_deg[:, None]
    mesh.vertices = o3d.utility.Vector3dVector(verts)
    mesh.compute_vertex_normals()
    return mesh


def _align_unit_vec(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Return proper 3x3 Rodrigues rotation aligning unit vector a to unit vector b."""
    au = np.asarray(a, dtype=np.float64)
    bu = np.asarray(b, dtype=np.float64)
    au = au / max(1e-9, float(np.linalg.norm(au)))
    bu = bu / max(1e-9, float(np.linalg.norm(bu)))
    v = np.cross(au, bu)
    s = float(np.linalg.norm(v))
    c = float(np.dot(au, bu))
    if s < 1e-7:
        if c >= 0.0:
            return np.eye(3, dtype=np.float64)
        perp = np.array([1.0, 0.0, 0.0], dtype=np.float64) if abs(au[0]) < 0.8 else np.array([0.0, 1.0, 0.0], dtype=np.float64)
        ax = np.cross(au, perp)
        ax /= max(1e-9, float(np.linalg.norm(ax)))
        return 2.0 * np.outer(ax, ax) - np.eye(3, dtype=np.float64)
    vx = np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]], dtype=np.float64)
    return np.eye(3, dtype=np.float64) + vx + (vx @ vx) * ((1.0 - c) / (s * s))


def _merge_component_by_flip_and_fpfh(
    pcd_target: o3d.geometry.PointCloud,
    pcd_source: o3d.geometry.PointCloud,
    fallback_T_list: List[np.ndarray],
    plane1_w: Optional[Tuple[np.ndarray, float, float]] = None,
    plane2_s: Optional[Tuple[np.ndarray, float, float]] = None,
    is_cross_pass: bool = False,
) -> Tuple[Optional[np.ndarray], float, float]:
    """Align Pass-2 cloud (source) onto Pass-1 cloud (target) via LightGlue priors + FPFH + 24-way Colored ICP."""
    src_ds = pcd_source.voxel_down_sample(0.003)
    dst_ds = pcd_target.voxel_down_sample(0.003)
    if len(src_ds.points) < 60 or len(dst_ds.points) < 60:
        return None, 0.0, 999.0
    src_ds.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=0.012, max_nn=30))
    dst_ds.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=0.012, max_nn=30))

    # Track (T_init, from_direct_fallback) so visual priors are never discarded while bogus unflipped OBB seeds are filtered
    candidates: List[Tuple[np.ndarray, bool]] = [(T_fb, True) for T_fb in fallback_T_list]

    # FPFH Global RANSAC candidate
    try:
        src_fpfh = o3d.pipelines.registration.compute_fpfh_feature(
            src_ds, o3d.geometry.KDTreeSearchParamHybrid(radius=0.018, max_nn=60))
        dst_fpfh = o3d.pipelines.registration.compute_fpfh_feature(
            dst_ds, o3d.geometry.KDTreeSearchParamHybrid(radius=0.018, max_nn=60))
        fpfh_res = o3d.pipelines.registration.registration_ransac_based_on_feature_matching(
            src_ds, dst_ds, src_fpfh, dst_fpfh, True, 0.009,
            o3d.pipelines.registration.TransformationEstimationPointToPoint(False), 3,
            [
                o3d.pipelines.registration.CorrespondenceCheckerBasedOnEdgeLength(0.9),
                o3d.pipelines.registration.CorrespondenceCheckerBasedOnDistance(0.009),
            ],
            o3d.pipelines.registration.RANSACConvergenceCriteria(25000, 0.999),
        )
        if fpfh_res.fitness > 0.05:
            candidates.append((np.asarray(fpfh_res.transformation, dtype=np.float64), False))
    except Exception:
        pass

    # 24-way OBB-Aligned Proper Cube Rotations (invariant to camera tilt!) + Tabletop-Normal Flip Sweep
    pts_src_arr = np.asarray(src_ds.points)
    pts_dst_arr = np.asarray(dst_ds.points)
    c_src = 0.5 * (pts_src_arr.min(axis=0) + pts_src_arr.max(axis=0))
    c_dst = 0.5 * (pts_dst_arr.min(axis=0) + pts_dst_arr.max(axis=0))

    def _proper_cube_rotations_24():
        rots = []
        axes = [0, 1, 2]
        from itertools import permutations, product
        for p in permutations(axes):
            for sx, sy, sz in product((-1.0, 1.0), repeat=3):
                M = np.zeros((3, 3), dtype=np.float64)
                M[0, p[0]] = sx
                M[1, p[1]] = sy
                M[2, p[2]] = sz
                if np.linalg.det(M) > 0.5:
                    rots.append(M)
        return rots

    try:
        obb_src_R = np.asarray(src_ds.get_oriented_bounding_box().R, dtype=np.float64)
        obb_dst_R = np.asarray(dst_ds.get_oriented_bounding_box().R, dtype=np.float64)
        for S_24 in _proper_cube_rotations_24():
            R_h = obb_dst_R @ S_24 @ obb_src_R.T
            if is_cross_pass and plane1_w is not None and plane2_s is not None:
                if float(np.dot(R_h @ plane2_s[0], plane1_w[0])) > 0.50:
                    continue
            T_h = np.eye(4, dtype=np.float64)
            T_h[:3, :3] = R_h
            T_h[:3, 3] = c_dst - R_h @ c_src
            candidates.append((T_h, False))
    except Exception:
        pass

    src_wall = None
    dst_wall = None
    c_sw = None
    if plane1_w is not None and plane2_s is not None:
        n1_w, d1_w, H1 = plane1_w
        n2_s, d2_s, H2 = plane2_s
        H_max = max(H1, H2)
        H_est = 0.5 * (H1 + H2) if abs(H1 - H2) <= 0.010 else H_max
        p2_on_tbl = c_src - (float(np.dot(n2_s, c_src)) + d2_s) * n2_s
        hs_own = pts_src_arr @ n2_s + d2_s
        hd_own = pts_dst_arr @ n1_w + d1_w
        sw_idx = np.where((hs_own >= 0.008) & (hs_own <= H2 - 0.008))[0]
        dw_idx = np.where((hd_own >= 0.008) & (hd_own <= H1 - 0.008))[0]
        if len(sw_idx) >= 50 and len(dw_idx) >= 50:
            src_wall = src_ds.select_by_index(sw_idx)
            dst_wall = dst_ds.select_by_index(dw_idx)
            c_sw = np.asarray(src_wall.points).mean(axis=0)

    from scipy.spatial import cKDTree
    tree_dst = cKDTree(pts_dst_arr)
    tree_src = cKDTree(pts_src_arr)
    best_T, best_score, best_fit, best_rmse = None, -1e9, 0.0, 999.0
    crit = o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=35)
    for T_init, is_direct_fb in candidates:
        init_dot_fl = (
            float(np.dot(T_init[:3, :3] @ n2_s, n1_w))
            if (plane1_w is not None and plane2_s is not None)
            else 0.0
        )
        use_table_locked_flip = (
            plane1_w is not None
            and plane2_s is not None
            and init_dot_fl < -0.75
            and abs(H1 - H2) <= 0.012
            and src_wall is not None
            and dst_wall is not None
        )

        if use_table_locked_flip:
            T_cur = np.array(T_init, dtype=np.float64, copy=True)
            for max_d in (0.012, 0.006):
                r_w = o3d.pipelines.registration.registration_icp(
                    src_wall, dst_wall, max_d, T_cur,
                    o3d.pipelines.registration.TransformationEstimationPointToPlane(), crit)
                if r_w.fitness < 0.12:
                    continue
                T_cur = np.array(r_w.transformation, dtype=np.float64, copy=True)
                R_corr = _align_unit_vec(T_cur[:3, :3] @ n2_s, -n1_w)
                p_piv = T_cur[:3, :3] @ c_sw + T_cur[:3, 3]
                T_cur[:3, :3] = R_corr @ T_cur[:3, :3]
                T_cur[:3, 3] = p_piv - T_cur[:3, :3] @ c_sw
                h_tbl2 = float(np.dot(n1_w, T_cur[:3, :3] @ p2_on_tbl + T_cur[:3, 3]) + d1_w)
                if abs(h_tbl2 - H_est) > 0.0020:
                    h_clamped = float(np.clip(h_tbl2, H_est - 0.0020, H_est + 0.0020))
                    T_cur[:3, 3] += (h_clamped - h_tbl2) * n1_w
            try:
                rc = o3d.pipelines.registration.registration_icp(
                    src_wall, dst_wall, 0.005, T_cur,
                    o3d.pipelines.registration.TransformationEstimationForColoredICP(), crit)
                ev_b = o3d.pipelines.registration.evaluate_registration(src_wall, dst_wall, 0.005, T_cur)
                if rc.fitness >= max(0.25, ev_b.fitness - 0.02) and rc.inlier_rmse <= ev_b.inlier_rmse + 1e-4:
                    T_cand = np.array(rc.transformation, dtype=np.float64, copy=True)
                    R_corr = _align_unit_vec(T_cand[:3, :3] @ n2_s, -n1_w)
                    p_piv = T_cand[:3, :3] @ c_sw + T_cand[:3, 3]
                    T_cand[:3, :3] = R_corr @ T_cand[:3, :3]
                    T_cand[:3, 3] = p_piv - T_cand[:3, :3] @ c_sw
                    h_tbl2 = float(np.dot(n1_w, T_cand[:3, :3] @ p2_on_tbl + T_cand[:3, 3]) + d1_w)
                    if abs(h_tbl2 - H_est) > 0.0020:
                        h_clamped = float(np.clip(h_tbl2, H_est - 0.0020, H_est + 0.0020))
                        T_cand[:3, 3] += (h_clamped - h_tbl2) * n1_w
                    T_cur = T_cand
            except RuntimeError:
                pass
            T_fin_arr = T_cur
        else:
            res0 = o3d.pipelines.registration.registration_icp(
                src_ds, dst_ds, 0.024, T_init,
                o3d.pipelines.registration.TransformationEstimationPointToPlane(), crit)
            if res0.fitness < 0.10:
                continue
            res1 = o3d.pipelines.registration.registration_icp(
                src_ds, dst_ds, 0.010, res0.transformation,
                o3d.pipelines.registration.TransformationEstimationPointToPlane(), crit)
            T_fin = res1.transformation if res1.fitness >= 0.12 else res0.transformation
            res_tight = o3d.pipelines.registration.registration_icp(
                src_ds, dst_ds, 0.005, T_fin,
                o3d.pipelines.registration.TransformationEstimationPointToPlane(), crit)
            if res_tight.fitness >= 0.14:
                T_fin = res_tight.transformation
            try:
                res2 = o3d.pipelines.registration.registration_icp(
                    src_ds, dst_ds, 0.005, T_fin,
                    o3d.pipelines.registration.TransformationEstimationForColoredICP(), crit)
                if res2.fitness >= 0.18:
                    T_fin = res2.transformation
            except RuntimeError:
                pass
            T_fin_arr = np.array(T_fin, dtype=np.float64, copy=True)

        plane_pen = 0.0
        bottom_bonus = 0.0
        obs1_mask = np.ones(len(pts_src_arr), dtype=bool)
        obs2_mask = np.ones(len(pts_dst_arr), dtype=bool)
        if plane1_w is not None and plane2_s is not None:
            dot_fl = float(np.dot(T_fin_arr[:3, :3] @ n2_s, n1_w))
            if is_cross_pass and init_dot_fl <= 0.25 and dot_fl > 0.25:
                # Reject ICP accidentally rolling a flipped/side-laid cross-pass seed into an upright/tilted duplicate
                continue
            if is_cross_pass and (not is_direct_fb) and dot_fl > 0.25:
                continue
            if is_cross_pass and abs(dot_fl) <= 0.45 and len(pts_dst_arr) >= 200:
                u2_w = T_fin_arr[:3, :3] @ n2_s
                proj_dst = pts_dst_arr @ u2_w
                span_dst_u2 = float(np.percentile(proj_dst, 99.0) - np.percentile(proj_dst, 1.0))
                if abs(span_dst_u2 - H2) > 0.0095:
                    continue
            if dot_fl < -0.92 and abs(H1 - H2) <= 0.010:
                p2_tbl_w = T_fin_arr[:3, :3] @ p2_on_tbl + T_fin_arr[:3, 3]
                h_tbl2 = float(np.dot(n1_w, p2_tbl_w) + d1_w)
                if abs(h_tbl2 - H_est) > 0.0025:
                    h_clamped = float(np.clip(h_tbl2, H_est - 0.0025, H_est + 0.0025))
                    T_fin_arr[:3, 3] += (h_clamped - h_tbl2) * n1_w
                p2_tbl_w = T_fin_arr[:3, :3] @ p2_on_tbl + T_fin_arr[:3, 3]
                h_tbl2 = float(np.dot(n1_w, p2_tbl_w) + d1_w)
                plane_pen = 8.0 * abs(h_tbl2 - H_est)

            T_inv = np.linalg.inv(T_fin_arr)
            h1_vals = ((pts_src_arr @ T_fin_arr[:3, :3].T) + T_fin_arr[:3, 3]) @ n1_w + d1_w
            h2_vals = ((pts_dst_arr @ T_inv[:3, :3].T) + T_inv[:3, 3]) @ n2_s + d2_s
            if (
                float(np.percentile(h1_vals, 1.5)) < -0.006
                or float(np.percentile(h1_vals, 98.5)) > H_max + 0.012
                or float(np.percentile(h2_vals, 1.5)) < -0.006
                or float(np.percentile(h2_vals, 98.5)) > H_max + 0.012
            ):
                continue
            if is_cross_pass:
                obs1_mask = h1_vals >= 0.0085
                obs2_mask = h2_vals >= 0.0085
                if int(np.count_nonzero(obs1_mask)) < 40 or int(np.count_nonzero(obs2_mask)) < 40:
                    continue
                new_bot_frac = float(np.mean((h1_vals >= -0.003) & (h1_vals < 0.0085)))
                bottom_bonus = 0.16 * min(1.0, new_bot_frac / 0.10)
        else:
            T_inv = np.linalg.inv(T_fin_arr)

        pts_s_tf = (pts_src_arr[obs1_mask] @ T_fin_arr[:3, :3].T) + T_fin_arr[:3, 3]
        pts_d_tf = (pts_dst_arr[obs2_mask] @ T_inv[:3, :3].T) + T_inv[:3, 3]
        d_s2d, _ = tree_dst.query(pts_s_tf)
        d_d2s, _ = tree_src.query(pts_d_tf)
        bi_fit = 0.5 * (float(np.mean(d_s2d <= 0.006)) + float(np.mean(d_d2s <= 0.006)))
        bi_fit35 = 0.5 * (float(np.mean(d_s2d <= 0.0035)) + float(np.mean(d_d2s <= 0.0035)))
        inl_s = d_s2d[d_s2d <= 0.006]
        inl_d = d_d2s[d_d2s <= 0.006]
        if len(inl_s) < 20 or len(inl_d) < 20:
            continue
        bi_rmse = 0.5 * (float(np.sqrt(np.mean(inl_s ** 2))) + float(np.sqrt(np.mean(inl_d ** 2))))
        bi_p95 = min(0.04, 0.5 * (float(np.percentile(d_s2d, 95)) + float(np.percentile(d_d2s, 95))))
        src_eval_col = src_ds.select_by_index(np.nonzero(obs1_mask)[0]) if not np.all(obs1_mask) else src_ds
        col_err = _mean_nn_color_error(src_eval_col, dst_ds, T_fin_arr, 0.006)
        if is_cross_pass and plane1_w is not None and plane2_s is not None:
            dot_fl_chk = float(np.dot(T_fin_arr[:3, :3] @ n2_s, n1_w))
            if dot_fl_chk > 0.25 and (bi_rmse > 0.0015 or col_err > 0.07):
                continue
        sc = 0.65 * bi_fit + 0.35 * bi_fit35 + bottom_bonus - 18.0 * bi_rmse - 12.0 * bi_p95 - 2.5 * col_err - plane_pen
        if sc > best_score:
            best_score = sc
            best_T = T_fin_arr
            best_fit = bi_fit
            best_rmse = bi_rmse

    if best_T is not None and best_fit >= 0.28 and best_rmse <= 0.007:
        return best_T, best_fit, best_rmse
    return None, best_fit, best_rmse


def _keep_main_mesh_component(mesh: o3d.geometry.TriangleMesh) -> o3d.geometry.TriangleMesh:
    labels, counts, _ = mesh.cluster_connected_triangles()
    counts = np.asarray(counts)
    if len(counts) <= 1:
        return mesh
    labels = np.asarray(labels)
    best_c = int(np.argmax(counts))
    drop = labels != best_c
    mesh.remove_triangles_by_mask(drop)
    mesh.remove_unreferenced_vertices()
    return mesh


def _compute_cam_normal_map_smooth(
    dep_mm: np.ndarray,
    mask: np.ndarray,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    depth_scale: float,
) -> np.ndarray:
    """Compute de-quantized camera-facing 3D surface normals (H, W, 3) via normalized Gaussian smoothing."""
    h, w = dep_mm.shape
    out = np.zeros((h, w, 3), dtype=np.float32)
    if h < 7 or w < 7:
        return out
    z = dep_mm.astype(np.float32) / float(depth_scale)
    val = ((mask > 0) & (z > 0.08)).astype(np.float32)
    num = cv2.GaussianBlur(z * val, (7, 7), 1.5)
    den = cv2.GaussianBlur(val, (7, 7), 1.5)
    zs = np.where(den > 0.35, num / np.maximum(den, 1e-5), 0.0)
    u = np.arange(w, dtype=np.float32)[None, :]
    v = np.arange(h, dtype=np.float32)[:, None]
    P = np.stack([(u - np.float32(cx)) * zs / np.float32(fx),
                  (v - np.float32(cy)) * zs / np.float32(fy),
                  zs], axis=-1)
    s = 2
    du = P[s:-s, 2 * s:] - P[s:-s, :-2 * s]
    dv = P[2 * s:, s:-s] - P[:-2 * s, s:-s]
    cr = np.cross(dv, du)
    ln = np.linalg.norm(cr, axis=-1, keepdims=True)
    ok = (
        (val[s:-s, s:-s] > 0)
        & (val[s:-s, 2 * s:] > 0)
        & (val[s:-s, :-2 * s] > 0)
        & (val[2 * s:, s:-s] > 0)
        & (val[:-2 * s, s:-s] > 0)
        & (den[s:-s, s:-s] > 0.35)
        & (np.abs(zs[s:-s, 2 * s:] - zs[s:-s, :-2 * s]) < 0.022)
        & (np.abs(zs[2 * s:, s:-s] - zs[:-2 * s, s:-s]) < 0.022)
        & (ln[..., 0] > 1e-9)
    )
    cr = cr / np.maximum(ln, 1e-9)
    dots = np.sum(cr * (-P[s:-s, s:-s]), axis=-1, keepdims=True)
    cr = np.where(dots < 0.0, -cr, cr)
    out[s:-s, s:-s] = np.where(ok[..., None], cr, 0.0)
    return out


def _stabilize_session_table_planes(
    depth_np: List[np.ndarray],
    metas: List[dict],
    K: np.ndarray,
    depth_scale: float,
    fg_masks: Optional[List[Optional[np.ndarray]]] = None,
) -> None:
    """Stabilize tabletop plane via foreground-excluded background RANSAC consensus + SVD."""
    if not depth_np or not metas:
        return
    fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
    h_img, w_img = depth_np[0].shape
    y0_s, y1_s = h_img // 3, max(h_img // 3 + 8, h_img - 12)
    x0_s, x1_s = min(24, w_img // 8), max(w_img - 24, (w_img * 7) // 8)
    ys_sub = np.arange(y0_s, y1_s, 4, dtype=np.float32)[:, None]
    xs_sub = np.arange(x0_s, x1_s, 4, dtype=np.float32)[None, :]
    dil_fg_k = np.ones((15, 15), np.uint8)

    bg_planes: List[Tuple[int, np.ndarray]] = []
    for i, dep in enumerate(depth_np):
        d_s = dep[y0_s:y1_s:4, x0_s:x1_s:4].astype(np.float32) / float(depth_scale)
        val = (d_s >= 0.15) & (d_s <= 0.65)
        if fg_masks is not None and i < len(fg_masks) and fg_masks[i] is not None:
            m_dil = cv2.dilate((fg_masks[i] > 0).astype(np.uint8), dil_fg_k, iterations=1)
            val &= (m_dil[y0_s:y1_s:4, x0_s:x1_s:4] == 0)
        if int(np.count_nonzero(val)) < 220:
            continue
        X_s = ((xs_sub - np.float32(cx)) * d_s / np.float32(fx))[val]
        Y_s = ((ys_sub - np.float32(cy)) * d_s / np.float32(fy))[val]
        Z_s = d_s[val]
        pts = np.stack([X_s, Y_s, Z_s], axis=1).astype(np.float64)
        n_pts = len(pts)
        rng = np.random.default_rng(100 + i)
        best_cnt, best_inl = 0, None
        for _ in range(90):
            idx = rng.choice(n_pts, size=3, replace=False)
            n = np.cross(pts[idx[1]] - pts[idx[0]], pts[idx[2]] - pts[idx[0]])
            nn = float(np.linalg.norm(n))
            if nn < 1e-6:
                continue
            n /= nn
            dd = -float(np.dot(n, pts[idx[0]]))
            if dd < 0.0:
                n = -n
                dd = -dd
            if n[1] > -0.45:
                continue
            s_v = pts @ n + dd
            if int(np.count_nonzero(s_v < -0.015)) > max(12, int(0.08 * n_pts)):
                continue
            inl = np.abs(s_v) < 0.006
            cnt = int(np.count_nonzero(inl))
            if cnt > best_cnt:
                best_cnt = cnt
                best_inl = inl
        if best_inl is not None and best_cnt >= 180:
            in_pts = pts[best_inl]
            mu = in_pts.mean(axis=0)
            _, _, vt = np.linalg.svd(in_pts - mu, full_matrices=False)
            n = vt[-1]
            n /= max(1e-9, float(np.linalg.norm(n)))
            dd = -float(np.dot(n, mu))
            if dd < 0.0:
                n = -n
                dd = -dd
            bg_planes.append((best_cnt, np.array([n[0], n[1], n[2], dd], dtype=np.float64)))

    used_bg_ransac = False
    if len(bg_planes) >= max(2, int(math.ceil(0.30 * len(metas)))):
        bg_planes.sort(key=lambda x: -x[0])
        top_k = max(2, len(bg_planes) // 2)
        pls_u = np.vstack([p for _, p in bg_planes[:top_k]])
        med_pl = np.median(pls_u, axis=0)
        med_n_len = float(np.linalg.norm(med_pl[:3]))
        if med_n_len >= 1e-6:
            med_pl = med_pl / med_n_len
            angs = np.degrees(np.arccos(np.clip(pls_u[:, :3] @ med_pl[:3], -1.0, 1.0)))
            in_ang = angs <= 8.0
            if int(np.count_nonzero(in_ang)) >= max(2, int(0.50 * len(pls_u))):
                med_pl = np.median(pls_u[in_ang], axis=0)
                med_pl = med_pl / max(1e-9, float(np.linalg.norm(med_pl[:3])))
                used_bg_ransac = True

    if not used_bg_ransac:
        pls = [
            np.asarray(mt["plane_abcd"], dtype=np.float64)
            for mt in metas
            if mt.get("has_table", False) and len(mt.get("plane_abcd", [])) == 4
        ]
        if len(pls) < 2 or len(pls) < max(2, int(math.ceil(0.35 * len(metas)))):
            return
        pls_arr = np.vstack(pls)
        norms = np.linalg.norm(pls_arr[:, :3], axis=1, keepdims=True)
        ok_n = norms[:, 0] > 1e-6
        if int(np.count_nonzero(ok_n)) < 2:
            return
        pls_u = pls_arr[ok_n] / norms[ok_n]
        med_pl = np.median(pls_u, axis=0)
        med_n_len = float(np.linalg.norm(med_pl[:3]))
        if med_n_len < 1e-6:
            return
        med_pl = med_pl / med_n_len
        angs = np.degrees(np.arccos(np.clip(pls_u[:, :3] @ med_pl[:3], -1.0, 1.0)))
        in_ang = angs <= 8.0
        if int(np.count_nonzero(in_ang)) < max(2, int(0.50 * len(pls_u))):
            return
        med_pl = np.median(pls_u[in_ang], axis=0)
        med_pl = med_pl / max(1e-9, float(np.linalg.norm(med_pl[:3])))

    xs = np.arange(w_img, dtype=np.float32)[None, :]
    ys = np.arange(h_img, dtype=np.float32)[:, None]

    for i, dep in enumerate(depth_np):
        zm = dep.astype(np.float32) / float(depth_scale)
        X = (xs - np.float32(cx)) * zm / np.float32(fx)
        Y = (ys - np.float32(cy)) * zm / np.float32(fy)
        dist = med_pl[0] * X + med_pl[1] * Y + med_pl[2] * zm + med_pl[3]
        inl = (zm >= 0.14) & (zm <= 0.68) & (np.abs(dist) <= 0.0080)
        if fg_masks is not None and i < len(fg_masks) and fg_masks[i] is not None:
            m_dil = cv2.dilate((fg_masks[i] > 0).astype(np.uint8), dil_fg_k, iterations=1)
            inl &= (m_dil == 0)
        if int(np.count_nonzero(inl)) >= 900:
            pts_in = np.stack([X[inl], Y[inl], zm[inl]], axis=1).astype(np.float64)
            mu = pts_in.mean(axis=0)
            _, _, vt = np.linalg.svd(pts_in - mu, full_matrices=False)
            n = vt[-1]
            n /= max(1e-9, float(np.linalg.norm(n)))
            dd = -float(np.dot(n, mu))
            if dd < 0.0:
                n = -n
                dd = -dd
            if float(np.dot(n, med_pl[:3])) >= math.cos(math.radians(6.0)):
                metas[i]["has_table"] = True
                metas[i]["plane_abcd"] = [float(n[0]), float(n[1]), float(n[2]), float(dd)]
                continue
        if used_bg_ransac or metas[i].get("has_table", False):
            metas[i]["has_table"] = True
            metas[i]["plane_abcd"] = [float(med_pl[0]), float(med_pl[1]), float(med_pl[2]), float(med_pl[3])]


def _analyze_single_frame_axisymmetry(
    i: int,
    color_np: List[np.ndarray],
    depth_np: List[np.ndarray],
    masks: List[Optional[np.ndarray]],
    metas: List[dict],
    K: np.ndarray,
    depth_scale: float,
    colorful_flag: bool,
) -> dict:
    """Inspect a single keyframe for upright tabletop axisymmetry vs hand tilt vs radial handle protrusion."""
    info = {
        "idx": i,
        "is_axisym": False,
        "is_upright_table": False,
        "has_handle_protrusion": False,
        "tilt_deg": 90.0,
        "mask_px": 0,
        "kf_data": None,
        "reject": "",
    }
    m_i = masks[i]
    if m_i is None:
        info["reject"] = "no_mask"
        return info
    m_u8 = (m_i > 0).astype(np.uint8)
    mask_px = int(np.count_nonzero(m_u8))
    info["mask_px"] = mask_px
    if mask_px < 300 or not metas[i].get("has_table", False):
        info["reject"] = "small_mask" if mask_px < 300 else "no_table"
        return info

    pl = np.asarray(metas[i]["plane_abcd"], dtype=np.float64)
    n_tbl = pl[:3]
    nn = float(np.linalg.norm(n_tbl))
    if nn < 1e-6:
        return info
    n_tbl = n_tbl / nn
    d_tbl = float(pl[3]) / nn

    fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
    h_img, w_img = depth_np[0].shape
    xs_g = np.arange(w_img, dtype=np.float32)[None, :]
    ys_g = np.arange(h_img, dtype=np.float32)[:, None]

    nrm_cam = _compute_cam_normal_map_smooth(depth_np[i], m_u8, fx, fy, cx, cy, depth_scale)
    z_m = depth_np[i].astype(np.float32) / float(depth_scale)
    valid = (m_u8 > 0) & (z_m >= 0.10) & (z_m <= 1.10) & (np.linalg.norm(nrm_cam, axis=-1) > 0.5)
    info["depth_hole_frac"] = round(float(np.mean(z_m[m_u8 > 0] <= 0.08)), 3)
    if int(np.count_nonzero(valid)) < 120:
        info["reject"] = "few_depth_px"
        return info

    ref = np.array([1.0, 0.0, 0.0], dtype=np.float64) if abs(n_tbl[0]) < 0.8 else np.array([0.0, 1.0, 0.0], dtype=np.float64)
    u_tbl = np.cross(ref, n_tbl)
    u_tbl /= max(1e-9, float(np.linalg.norm(u_tbl)))
    v_tbl = np.cross(n_tbl, u_tbl)
    R_tbl = np.vstack([u_tbl, v_tbl, n_tbl])

    X_c = (xs_g - np.float32(cx)) * z_m / np.float32(fx)
    Y_c = (ys_g - np.float32(cy)) * z_m / np.float32(fy)
    pts_c = np.stack([X_c, Y_c, z_m], axis=-1)[valid].astype(np.float64)
    nrm_c = nrm_cam[valid].astype(np.float64)
    bgr_v = color_np[i][valid]

    pts_t = pts_c @ R_tbl.T
    pts_t[:, 2] += d_tbl
    nrm_t = nrm_c @ R_tbl.T
    nrm_t /= np.maximum(1e-9, np.linalg.norm(nrm_t, axis=1, keepdims=True))
    cam_t = np.array([0.0, 0.0, d_tbl], dtype=np.float64)

    core_m = cv2.erode(m_u8, np.ones((9, 9), np.uint8), iterations=1)
    if int(np.count_nonzero(core_m)) < 80:
        core_m = m_u8
    is_core = core_m[valid] > 0

    side_3d = nrm_t[is_core & (np.abs(nrm_t[:, 2]) < 0.85)]
    if len(side_3d) >= 50:
        _, evecs = np.linalg.eigh((side_3d.T @ side_3d) / float(len(side_3d)))
        tilt_deg = float(math.degrees(math.acos(float(np.clip(abs(evecs[2, 0]), 0.0, 1.0)))))
    else:
        tilt_deg = 90.0
    info["tilt_deg"] = tilt_deg

    hand_ratio = float(metas[i].get("hand_ratio", 0.0))
    is_upright = (tilt_deg <= 13.5) and (hand_ratio < 0.02)
    info["is_upright_table"] = is_upright
    if colorful_flag or not is_upright:
        info["reject"] = "colorful" if colorful_flag else f"not_upright(tilt={tilt_deg:.1f},hand={hand_ratio:.3f})"
        return info

    H_i = float(np.percentile(pts_t[:, 2], 99.9))
    if H_i < 0.020 or H_i > 0.40:
        info["reject"] = f"height({H_i*1000:.1f}mm)"
        return info

    n_xy_len = np.hypot(nrm_t[:, 0], nrm_t[:, 1])
    side = is_core & (pts_t[:, 2] >= 0.14 * H_i) & (pts_t[:, 2] <= 0.86 * H_i) & (n_xy_len >= 0.55)
    if int(np.count_nonzero(side)) < 80:
        info["reject"] = "few_side_pts"
        return info

    p_s = pts_t[side, :2]
    n_s = nrm_t[side, :2]
    nl_s = n_xy_len[side]
    t_k = np.column_stack([-n_s[:, 1] / nl_s, n_s[:, 0] / nl_s])

    T_cov = (t_k.T @ t_k) / float(len(t_k))
    eigs = np.linalg.eigvalsh(T_cov)
    eig_ratio = float(eigs.min()) / max(1e-9, float(eigs.max()))
    if eig_ratio < 0.075:
        info["reject"] = f"eig_ratio({eig_ratio:.3f})"
        return info

    w_h = np.ones(len(t_k), dtype=np.float64)
    c_xy = np.zeros(2, dtype=np.float64)
    for _ in range(4):
        wt = t_k * w_h[:, None]
        A = wt.T @ t_k + 1e-9 * np.eye(2)
        tdp = np.sum(t_k * p_s, axis=1)
        b = wt.T @ tdp
        c_xy = np.linalg.solve(A, b)
        res_d = np.abs(np.sum(t_k * (p_s - c_xy[None, :]), axis=1))
        w_h = np.where(res_d <= 0.004, 1.0, 0.004 / np.maximum(res_d, 1e-6))

    pts_t[:, 0] -= c_xy[0]
    pts_t[:, 1] -= c_xy[1]
    cam_t[0] -= c_xy[0]
    cam_t[1] -= c_xy[1]

    p_sc = pts_t[side, :2]
    d_perp = np.abs(np.sum(t_k * p_sc, axis=1))
    r_sc = np.hypot(p_sc[:, 0], p_sc[:, 1])
    r_med_s = float(np.median(r_sc))
    if r_med_s < 0.010 or r_med_s > 0.16:
        info["reject"] = f"radius({r_med_s*1000:.1f}mm)"
        return info

    rad_dot = pts_t[:, 0] * nrm_t[:, 0] + pts_t[:, 1] * nrm_t[:, 1]
    r_all = np.hypot(pts_t[:, 0], pts_t[:, 1])
    outer_sw = (rad_dot > 0.0) & (n_xy_len >= 0.45) & (pts_t[:, 2] >= 0.10 * H_i) & (pts_t[:, 2] <= 0.92 * H_i)
    if int(np.count_nonzero(outer_sw)) < 80:
        info["reject"] = "few_outer_pts"
        return info

    r_out = r_all[outer_sw]
    z_out = pts_t[outer_sw, 2]
    r_med_o = float(np.median(r_out))
    pop_bins = 0
    max_std = 0.0
    max_p98_diff = 0.0
    z_edges = np.linspace(0.10 * H_i, 0.92 * H_i, 11)
    for bi in range(10):
        in_bin = (z_out >= z_edges[bi]) & (z_out < z_edges[bi + 1])
        if int(np.count_nonzero(in_bin)) < 15:
            continue
        pop_bins += 1
        rb = r_out[in_bin]
        max_std = max(max_std, float(np.std(rb)))
        max_p98_diff = max(max_p98_diff, float(np.percentile(rb, 98)) - float(np.median(rb)))

    hand_boxes = metas[i].get("hand_boxes") or []
    ybox = metas[i].get("yolo_box")
    hand_box_near = False
    if hand_boxes:
        if ybox is not None:
            hand_box_near = any(_box_overlap_frac_of_a(ybox, hb) > 0.0 for hb in hand_boxes)
        else:
            ys_m, xs_m = np.nonzero(m_u8 > 0)
            mbox = [int(xs_m.min()), int(ys_m.min()), int(xs_m.max()), int(ys_m.max())]
            hand_box_near = any(_box_overlap_frac_of_a(mbox, hb) > 0.0 for hb in hand_boxes)

    if (not hand_box_near) and (max_p98_diff > max(0.0085, 0.20 * r_med_o)):
        info["has_handle_protrusion"] = True

    if float(np.median(d_perp)) > max(0.0046, 0.16 * r_med_s):
        info["reject"] = f"axis_resid_med({np.median(d_perp)*1000:.1f}mm)"
        return info
    if float(np.mean(d_perp <= max(0.0052, 0.18 * r_med_s))) < 0.50:
        info["reject"] = "axis_inlier_frac"
        return info
    if pop_bins < 4:
        info["reject"] = f"pop_bins({pop_bins})"
        return info
    if max_std > max(0.0026, 0.065 * r_med_o) or max_p98_diff > max(0.0056, 0.14 * r_med_o):
        info["reject"] = f"ring_spread(std={max_std*1000:.1f},p98={max_p98_diff*1000:.1f}mm,r={r_med_o*1000:.1f})"
        return info
    coef_rz = np.polyfit(z_out, r_out, 1)
    cone_rmse = float(np.sqrt(np.mean((r_out - np.polyval(coef_rz, z_out)) ** 2)))
    if cone_rmse > max(0.0030, 0.090 * r_med_o):
        info["reject"] = f"cone_rmse({cone_rmse*1000:.1f}mm)"
        return info

    bgr_sw = bgr_v[outer_sw]
    lab_sw = cv2.cvtColor(bgr_sw.reshape(-1, 1, 3), cv2.COLOR_BGR2Lab).reshape(-1, 3).astype(np.float32)
    if float(np.max(np.std(lab_sw[:, 1:3], axis=0))) > 7.0:
        info["reject"] = "chroma_std"
        return info

    info["is_axisym"] = True
    info["kf_data"] = {
        "idx": i,
        "pts_t": pts_t,
        "nrm_t": nrm_t,
        "cam_t": cam_t,
        "R_tbl": R_tbl,
        "bgr": bgr_v,
        "height_m": H_i,
        "r_med": r_med_o,
    }
    return info


def _analyze_pass_axisymmetry(
    p_ids: List[int],
    color_np: List[np.ndarray],
    depth_np: List[np.ndarray],
    masks: List[Optional[np.ndarray]],
    metas: List[dict],
    K: np.ndarray,
    depth_scale: float,
    colorful_flags: List[bool],
) -> Tuple[bool, Optional[List[dict]], float]:
    """Detect whether all keyframes in a pass depict a low-texture axisymmetric object on a tabletop."""
    if not p_ids:
        return False, None, 0.0
    aligned_kfs: List[dict] = []
    heights: List[float] = []
    med_radii: List[float] = []
    for i in p_ids:
        inf = _analyze_single_frame_axisymmetry(
            i, color_np, depth_np, masks, metas, K, depth_scale, colorful_flags[i])
        if not inf["is_axisym"] or inf["kf_data"] is None:
            return False, None, 0.0
        kd = inf["kf_data"]
        aligned_kfs.append(kd)
        heights.append(kd["height_m"])
        med_radii.append(kd["r_med"])

    H_pass = float(np.median(heights))
    r_pass = float(np.median(med_radii))
    if max(abs(h - H_pass) for h in heights) > max(0.005, 0.10 * H_pass):
        return False, None, 0.0
    if max(abs(r - r_pass) for r in med_radii) > max(0.004, 0.10 * r_pass):
        return False, None, 0.0
    return True, aligned_kfs, H_pass


def _revolve_closed_profile_mesh(prof_arr: np.ndarray, n_seg: int = 96) -> Optional[o3d.geometry.TriangleMesh]:
    """Revolve a closed (r, z) meridian profile around +Z into an outward-wound watertight mesh."""
    if len(prof_arr) < 6:
        return None
    pa = prof_arr.copy()
    pa[pa[:, 0] < 1e-6, 0] = 0.0
    pa_dedup = [pa[0]]
    for pt in pa[1:]:
        if math.hypot(float(pt[0] - pa_dedup[-1][0]), float(pt[1] - pa_dedup[-1][1])) > 1e-5:
            pa_dedup.append(pt)
    while len(pa_dedup) > 2 and math.hypot(
        float(pa_dedup[-1][0] - pa_dedup[0][0]),
        float(pa_dedup[-1][1] - pa_dedup[0][1]),
    ) <= 1e-5:
        pa_dedup.pop()
    if len(pa_dedup) < 6:
        return None
    pa = np.asarray(pa_dedup, dtype=np.float64)
    area_signed = 0.5 * float(np.sum(pa[:, 0] * np.roll(pa[:, 1], -1) - np.roll(pa[:, 0], -1) * pa[:, 1]))
    if area_signed < 0.0:
        pa = pa[::-1].copy()

    thetas = np.linspace(0.0, 2.0 * np.pi, n_seg, endpoint=False)
    verts = []
    vid_grid = np.empty((len(pa), n_seg), dtype=np.int32)
    for pi, (rv, zv) in enumerate(pa):
        if rv <= 1e-6:
            vid = len(verts)
            verts.append([0.0, 0.0, float(zv)])
            vid_grid[pi, :] = vid
        else:
            for pj, th in enumerate(thetas):
                vid_grid[pi, pj] = len(verts)
                verts.append([float(rv) * math.cos(th), float(rv) * math.sin(th), float(zv)])

    tris = []
    m_cnt = len(pa)
    for pi in range(m_cnt):
        pnext = (pi + 1) % m_cnt
        for pj in range(n_seg):
            pjn = (pj + 1) % n_seg
            a, b = int(vid_grid[pi, pj]), int(vid_grid[pi, pjn])
            c, d = int(vid_grid[pnext, pjn]), int(vid_grid[pnext, pj])
            if a == b and c == d:
                continue
            if a == b:
                tris.append([a, d, c])
            elif c == d:
                tris.append([a, b, c])
            else:
                tris.append([a, b, c])
                tris.append([a, c, d])

    mesh = o3d.geometry.TriangleMesh(
        o3d.utility.Vector3dVector(np.asarray(verts, dtype=np.float64)),
        o3d.utility.Vector3iVector(np.asarray(tris, dtype=np.int32)),
    )
    mesh.remove_degenerate_triangles()
    mesh.remove_duplicated_triangles()
    mesh.remove_unreferenced_vertices()
    vv = np.asarray(mesh.vertices)
    tt = np.asarray(mesh.triangles)
    if len(tt) == 0:
        return None
    svol = float(np.sum(vv[tt[:, 0]] * np.cross(vv[tt[:, 1]] - vv[tt[:, 0]], vv[tt[:, 2]] - vv[tt[:, 0]]))) / 6.0
    if svol < 0.0:
        mesh.triangles = o3d.utility.Vector3iVector(tt[:, [0, 2, 1]])
    mesh.compute_vertex_normals()
    return mesh


def _protrusion_profile_y(bw_ext: np.ndarray, res_2d: float, half_thick_y: float) -> np.ndarray:
    """Half-thickness field y(x, z) of a handle/protrusion from its 2D (x, z) occupancy (elliptical bevel)."""
    bw_clean = cv2.morphologyEx(bw_ext.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    dt_in = cv2.distanceTransform(bw_clean, cv2.DIST_L2, 5).astype(np.float64) * float(res_2d)
    dt_in = cv2.GaussianBlur(dt_in.astype(np.float32), (5, 5), 1.0).astype(np.float64)
    bevel_r = min(float(half_thick_y), 0.0045)
    return float(half_thick_y) * np.sqrt(np.clip(dt_in / max(1e-6, bevel_r), 0.0, 1.0))


def _union_body_and_protrusion_sdf(
    body: o3d.geometry.TriangleMesh,
    profile_y: np.ndarray,
    xs_2d: np.ndarray,
    zs_2d: np.ndarray,
    color_source: o3d.geometry.TriangleMesh,
    voxel: float = 0.0008,
    max_tris: int = 70000,
) -> Optional[o3d.geometry.TriangleMesh]:
    """Watertight boolean union of a closed revolved body and a bevelled planar protrusion via SDF min + marching cubes.

    Concatenating the two meshes (old behaviour) leaves two intersecting shells, which is not a valid solid.
    Returns None when the inputs do not allow a clean union (caller keeps the old result).
    """
    try:
        import pyvista as pv
    except Exception:
        return None
    if not (body.is_edge_manifold(allow_boundary_edges=False) and body.is_vertex_manifold()):
        return None
    vb = np.asarray(body.vertices)
    has_h = profile_y > 1e-4
    if not np.any(has_h):
        return None
    zi, xi = np.nonzero(has_h)
    y_max = float(profile_y.max())
    lo = np.minimum(vb.min(axis=0), [xs_2d[xi.min()], -y_max, zs_2d[zi.min()]]) - 3 * voxel
    hi = np.maximum(vb.max(axis=0), [xs_2d[xi.max()], y_max, zs_2d[zi.max()]]) + 3 * voxel
    dims = np.ceil((hi - lo) / voxel).astype(int) + 1
    if int(np.prod(dims)) > 14_000_000:
        voxel = float(voxel * (np.prod(dims) / 14_000_000.0) ** (1.0 / 3.0))
        dims = np.ceil((hi - lo) / voxel).astype(int) + 1
    gx = lo[0] + np.arange(dims[0]) * voxel
    gy = lo[1] + np.arange(dims[1]) * voxel
    gz = lo[2] + np.arange(dims[2]) * voxel
    # VTK ImageData point order: x fastest, then y, then z
    Z, Y, X = np.meshgrid(gz, gy, gx, indexing="ij")
    pts = np.column_stack([X.ravel(), Y.ravel(), Z.ravel()]).astype(np.float32)

    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(body))
    sdf_b = np.empty(len(pts), dtype=np.float32)
    for st in range(0, len(pts), 2_000_000):
        en = min(len(pts), st + 2_000_000)
        sdf_b[st:en] = scene.compute_signed_distance(o3d.core.Tensor(pts[st:en])).numpy()

    # Protrusion: inside where |y| < profile_y(x, z); bilinear lookup on the 2D grid, empty outside it
    res_x = float(xs_2d[1] - xs_2d[0]) if len(xs_2d) > 1 else voxel
    res_z = float(zs_2d[1] - zs_2d[0]) if len(zs_2d) > 1 else voxel
    fx_i = (pts[:, 0] - xs_2d[0]) / res_x
    fz_i = (pts[:, 2] - zs_2d[0]) / res_z
    from scipy.ndimage import map_coordinates as _map_coords
    py = _map_coords(profile_y.astype(np.float32), np.vstack([fz_i, fx_i]), order=1, mode="constant", cval=0.0)
    sdf_h = np.where(py > 1e-5, np.abs(pts[:, 1]) - py, voxel * 4.0).astype(np.float32)
    sdf = np.minimum(sdf_b, sdf_h)
    # Keep grid values away from exactly zero: MC vertices landing on grid nodes create zero-area slivers
    # that later show up as spurious self-intersections.
    eps_sdf = np.float32(0.02 * voxel)
    near0 = np.abs(sdf) < eps_sdf
    sdf[near0] = np.where(sdf[near0] >= 0.0, eps_sdf, -eps_sdf)

    grid = pv.ImageData(dimensions=tuple(int(d) for d in dims), spacing=(voxel, voxel, voxel), origin=tuple(lo))
    grid.point_data["sdf"] = sdf
    surf = grid.contour([0.0], scalars="sdf").triangulate().clean()
    if surf.n_cells == 0:
        return None
    faces = surf.faces.reshape(-1, 4)[:, 1:]
    out = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(np.asarray(surf.points, dtype=np.float64)),
                                    o3d.utility.Vector3iVector(faces.astype(np.int32)))
    out.remove_degenerate_triangles()
    out.remove_duplicated_triangles()
    out.remove_unreferenced_vertices()
    labels, counts, _ = out.cluster_connected_triangles()
    if len(counts) > 1:
        out.remove_triangles_by_mask(np.asarray(labels) != int(np.argmax(counts)))
        out.remove_unreferenced_vertices()
    if max_tris and len(out.triangles) > max_tris:
        dec = out.simplify_quadric_decimation(max_tris)
        dec.remove_degenerate_triangles()
        dec.remove_unreferenced_vertices()
        if dec.is_edge_manifold(allow_boundary_edges=False) and dec.is_vertex_manifold():
            out = dec
    # Marching cubes on an SDF yields a closed, non-self-intersecting surface; only the cheap topology
    # checks are needed here (Open3D's is_watertight() also runs an O(n^2)-ish self-intersection test).
    if not (out.is_edge_manifold(allow_boundary_edges=False) and out.is_vertex_manifold()):
        return None
    # Orient outward
    vo, to = np.asarray(out.vertices), np.asarray(out.triangles)
    if float(np.sum(vo[to[:, 0]] * np.cross(vo[to[:, 1]] - vo[to[:, 0]], vo[to[:, 2]] - vo[to[:, 0]]))) < 0.0:
        out.triangles = o3d.utility.Vector3iVector(to[:, [0, 2, 1]])
    if color_source.has_vertex_colors():
        src_v = np.asarray(color_source.vertices)
        src_c = np.asarray(color_source.vertex_colors)
        from scipy.spatial import cKDTree as _KD
        _, nn = _KD(src_v).query(np.asarray(out.vertices), k=1)
        out.vertex_colors = o3d.utility.Vector3dVector(src_c[nn])
    out.compute_vertex_normals()
    return out


def _build_rounded_2d_protrusion_mesh(
    bw_ext: np.ndarray,
    xs_2d: np.ndarray,
    zs_2d: np.ndarray,
    res_2d: float,
    half_thick_y: float,
) -> Optional[o3d.geometry.TriangleMesh]:
    """Build a watertight 3D handle/protrusion mesh from a 2D (x, z) occupancy mask via elliptical distance bevel."""
    if bw_ext is None or int(np.count_nonzero(bw_ext)) < 40:
        return None
    bw_clean = cv2.morphologyEx(bw_ext.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    dt_in = cv2.distanceTransform(bw_clean, cv2.DIST_L2, 5).astype(np.float64) * float(res_2d)
    dt_in = cv2.GaussianBlur(dt_in.astype(np.float32), (5, 5), 1.0).astype(np.float64)
    bevel_r = min(float(half_thick_y), 0.0045)
    profile_y = float(half_thick_y) * np.sqrt(np.clip(dt_in / max(1e-6, bevel_r), 0.0, 1.0))

    step_g = 2
    sub_y = profile_y[::step_g, ::step_g].copy()
    sub_x = xs_2d[::step_g]
    sub_z = zs_2d[::step_g]
    h_s, w_s = sub_y.shape
    if h_s < 4 or w_s < 4:
        return None

    # Force zero thickness along grid borders and boundary contour so welded +y/-y sheets are watertight
    sub_y[0, :] = 0.0
    sub_y[-1, :] = 0.0
    sub_y[:, 0] = 0.0
    sub_y[:, -1] = 0.0
    sub_pos = sub_y > 1e-4
    sub_y[~sub_pos] = 0.0
    is_bnd = sub_pos & (~cv2.erode(sub_pos.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=1).astype(bool))
    sub_y[is_bnd] = 0.0

    active_quad = (sub_y[:-1, :-1] > 0.0) | (sub_y[:-1, 1:] > 0.0) | (sub_y[1:, 1:] > 0.0) | (sub_y[1:, :-1] > 0.0)
    if not np.any(active_quad):
        return None
    used_vert = np.zeros((h_s, w_s), dtype=bool)
    used_vert[:-1, :-1] |= active_quad
    used_vert[:-1, 1:] |= active_quad
    used_vert[1:, 1:] |= active_quad
    used_vert[1:, :-1] |= active_quad

    vid_front = np.full((h_s, w_s), -1, dtype=np.int32)
    vid_back = np.full((h_s, w_s), -1, dtype=np.int32)
    h_verts: List[List[float]] = []
    for iz in range(h_s):
        for ix in range(w_s):
            if not used_vert[iz, ix]:
                continue
            xv, zv, yv = float(sub_x[ix]), float(sub_z[iz]), float(sub_y[iz, ix])
            if yv <= 1e-6:
                v_id = len(h_verts)
                h_verts.append([xv, 0.0, zv])
                vid_front[iz, ix] = v_id
                vid_back[iz, ix] = v_id
            else:
                vid_front[iz, ix] = len(h_verts)
                h_verts.append([xv, +yv, zv])
                vid_back[iz, ix] = len(h_verts)
                h_verts.append([xv, -yv, zv])

    h_tris: List[List[int]] = []
    q_rows, q_cols = np.where(active_quad)
    for iz, ix in zip(q_rows.tolist(), q_cols.tolist()):
        f00, f10, f11, f01 = int(vid_front[iz, ix]), int(vid_front[iz, ix + 1]), int(vid_front[iz + 1, ix + 1]), int(vid_front[iz + 1, ix])
        h_tris.append([f00, f01, f11])
        h_tris.append([f00, f11, f10])
        b00, b10, b11, b01 = int(vid_back[iz, ix]), int(vid_back[iz, ix + 1]), int(vid_back[iz + 1, ix + 1]), int(vid_back[iz + 1, ix])
        h_tris.append([b00, b11, b01])
        h_tris.append([b00, b10, b11])

    if not h_tris:
        return None
    h_mesh = o3d.geometry.TriangleMesh(
        o3d.utility.Vector3dVector(np.asarray(h_verts, dtype=np.float64)),
        o3d.utility.Vector3iVector(np.asarray(h_tris, dtype=np.int32)),
    )
    h_mesh.remove_degenerate_triangles()
    h_mesh.remove_duplicated_triangles()
    h_mesh.remove_unreferenced_vertices()
    h_mesh = h_mesh.filter_smooth_taubin(number_of_iterations=6)
    vh = np.asarray(h_mesh.vertices)
    th = np.asarray(h_mesh.triangles)
    if len(th) == 0:
        return None
    svol = float(np.sum(vh[th[:, 0]] * np.cross(vh[th[:, 1]] - vh[th[:, 0]], vh[th[:, 2]] - vh[th[:, 0]]))) / 6.0
    if svol < 0.0:
        h_mesh.triangles = o3d.utility.Vector3iVector(th[:, [0, 2, 1]])
    h_mesh.compute_vertex_normals()
    return h_mesh


def _measure_cavity_from_tilted_views(
    used_indices: List[int],
    color_np: List[np.ndarray],
    depth_np: List[np.ndarray],
    masks: List[Optional[np.ndarray]],
    metas: List[dict],
    K: np.ndarray,
    depth_scale: float,
    H_med: float,
    shell_t: float,
    pocket_depth: float,
) -> Optional[float]:
    """Measure hollow inner bottom elevation z_in_floor directly from tilted interior views."""
    fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
    h_img, w_img = depth_np[0].shape
    xs_g = np.arange(w_img, dtype=np.float32)[None, :]
    ys_g = np.arange(h_img, dtype=np.float32)[:, None]

    cav_depths = []
    used_set = set(used_indices)
    for i, m in enumerate(masks):
        if m is None or i in used_set:
            continue
        m_u8 = (m > 0).astype(np.uint8)
        if int(np.count_nonzero(m_u8)) < 300:
            continue
        zm = depth_np[i].astype(np.float32) / float(depth_scale)
        nrm_cam = _compute_cam_normal_map_smooth(depth_np[i], m_u8, fx, fy, cx, cy, depth_scale)
        val = (m_u8 > 0) & (zm >= 0.10) & (zm <= 0.85) & (np.linalg.norm(nrm_cam, axis=-1) > 0.5)
        if int(np.count_nonzero(val)) < 300:
            continue
        pts_c = np.stack([((xs_g - np.float32(cx)) * zm / np.float32(fx))[val],
                          ((ys_g - np.float32(cy)) * zm / np.float32(fy))[val],
                          zm[val]], axis=-1).astype(np.float64)
        nrm_c = nrm_cam[val].astype(np.float64)
        _, evecs = np.linalg.eigh((nrm_c.T @ nrm_c) / float(len(nrm_c)))
        for ei in (2, 0, 1):
            ax = evecs[:, ei].copy()
            if float(np.dot(ax, pts_c.mean(axis=0))) > 0.0:
                ax = -ax
            proj = pts_c @ ax
            top_rim = float(np.percentile(proj, 98.5))
            ndot = nrm_c @ ax
            floor_cands = (ndot > 0.85) & (proj < top_rim - max(0.030, 0.40 * H_med))
            if int(np.count_nonzero(floor_cands)) >= 200:
                cav_d = top_rim - float(np.median(proj[floor_cands]))
                if 0.45 * H_med <= cav_d <= H_med - max(0.0020, pocket_depth + 0.0015):
                    cav_depths.append(cav_d)
                    break

    if not cav_depths:
        return None
    cav_med = float(np.median(cav_depths))
    return float(np.clip(H_med - cav_med, pocket_depth + shell_t, max(pocket_depth + shell_t, 0.28 * H_med)))


def _solve_azimuth_graph_so2(
    frame_ids: List[int],
    unary_angles: Dict[int, Tuple[float, float]],
    pair_edges: List[Tuple[int, int, float, float]],
) -> Dict[int, float]:
    """Solve 1D circular SO(2) azimuths over connected upright frames via weighted phasor synchronization."""
    if not frame_ids:
        return {}
    adj: Dict[int, List[Tuple[int, float, float]]] = {i: [] for i in frame_ids}
    for a, b, dth, w in pair_edges:
        if a in adj and b in adj:
            adj[a].append((b, dth, w))
            adj[b].append((a, -dth, w))

    # Build connected components and pick largest / most unary-anchored component
    visited = set()
    comps: List[List[int]] = []
    for i in frame_ids:
        if i in visited:
            continue
        if (i not in unary_angles) and (not adj[i]):
            continue
        comp = []
        q = deque([i])
        visited.add(i)
        while q:
            u = q.popleft()
            comp.append(u)
            for v, _, _ in adj[u]:
                if v not in visited:
                    visited.add(v)
                    q.append(v)
        # Also group all unary-anchored nodes together (even if LightGlue skipped a 180-deg flip!)
        comps.append(sorted(comp))

    # Merge any components that each contain a unary anchor into one global frame!
    anchored_nodes = [i for i in frame_ids if i in unary_angles]
    if len(anchored_nodes) >= 2:
        anchored_set = set(anchored_nodes)
        merged = set()
        for c in comps:
            if any(x in anchored_set for x in c):
                merged.update(c)
        other_comps = [c for c in comps if not any(x in anchored_set for x in c)]
        if merged:
            comps = [sorted(merged)] + other_comps

    if not comps:
        return {}
    comps.sort(key=lambda c: (-len(c), c[0]))
    comp = comps[0]
    comp_set = set(comp)

    theta: Dict[int, float] = {}
    q_init: deque = deque()
    if any(i in unary_angles for i in comp):
        for i in comp:
            if i in unary_angles:
                theta[i] = unary_angles[i][0]
                q_init.append(i)
    else:
        root = max(comp, key=lambda u: len(adj[u]))
        theta[root] = 0.0
        q_init.append(root)

    while q_init:
        u = q_init.popleft()
        for v, dth_uv, _ in adj[u]:
            if v in comp_set and v not in theta:
                theta[v] = math.atan2(math.sin(theta[u] + dth_uv), math.cos(theta[u] + dth_uv))
                q_init.append(v)

    for i in comp:
        theta.setdefault(i, 0.0)

    # Huber-weighted angular phasor synchronization
    for it in range(25):
        nxt: Dict[int, float] = {}
        for i in comp:
            acc = 0.0j
            if i in unary_angles:
                ang_u, w_u = unary_angles[i]
                acc += w_u * complex(math.cos(ang_u), math.sin(ang_u))
            for j, dth_ij, w_ij in adj[i]:
                if j not in theta:
                    continue
                pred_i = theta[j] - dth_ij
                err = math.atan2(math.sin(pred_i - theta[i]), math.cos(pred_i - theta[i]))
                w_hub = 1.0 if it < 5 or abs(err) <= 0.25 else (0.25 / max(1e-6, abs(err)))
                acc += (w_ij * w_hub) * complex(math.cos(pred_i), math.sin(pred_i))
            nxt[i] = math.atan2(acc.imag, acc.real) if abs(acc) > 1e-8 else theta[i]
        theta = nxt
    return theta


def _try_build_textured_or_handled_revolved_mesh(
    valid_ids: List[int],
    color_np: List[np.ndarray],
    depth_np: List[np.ndarray],
    masks: List[Optional[np.ndarray]],
    metas: List[dict],
    K: np.ndarray,
    depth_scale: float,
    eval_pair,
    out_ply: str,
    n_kf: int,
    t0: float,
    report_path: Optional[str] = None,
    raw_depth_np: Optional[List[np.ndarray]] = None,
) -> Optional[dict]:
    """Reconstruct multi-color / graphic / handled revolved vessels via 2-normal circle RANSAC + SO(2) alignment + 2.5D bevel protrusion."""
    if not valid_ids:
        return None
    med_mask_px = float(np.median([int(np.count_nonzero(masks[i] > 0)) for i in valid_ids if masks[i] is not None]))
    fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
    h_img, w_img = depth_np[0].shape
    xs_g = np.arange(w_img, dtype=np.float32)[None, :]
    ys_g = np.arange(h_img, dtype=np.float32)[:, None]

    upright_cands = 0
    per_kf: Dict[int, dict] = {}
    for i in valid_ids:
        m = masks[i]
        if m is None or int(np.count_nonzero(m > 0)) < 0.35 * med_mask_px:
            continue
        if not metas[i].get("has_table", False) or float(metas[i].get("hand_ratio", 0.0)) >= 0.22:
            continue
        pl = np.asarray(metas[i]["plane_abcd"], dtype=np.float64)
        n_tbl = pl[:3]
        nn = float(np.linalg.norm(n_tbl))
        if nn < 1e-6:
            continue
        n_tbl = n_tbl / nn
        d_tbl = float(pl[3]) / nn

        m_u8 = (m > 0).astype(np.uint8)
        nrm_cam = _compute_cam_normal_map_smooth(depth_np[i], m_u8, fx, fy, cx, cy, depth_scale)
        zm = depth_np[i].astype(np.float32) / float(depth_scale)
        val = (m_u8 > 0) & (zm >= 0.10) & (zm <= 0.90) & (np.linalg.norm(nrm_cam, axis=-1) > 0.5)
        if int(np.count_nonzero(val)) < 250:
            continue

        x_tbl = np.array([1.0, 0.0, 0.0], dtype=np.float64) - float(n_tbl[0]) * n_tbl
        xn = float(np.linalg.norm(x_tbl))
        if xn < 1e-4:
            x_tbl = np.array([0.0, 1.0, 0.0], dtype=np.float64) - float(n_tbl[1]) * n_tbl
            xn = float(np.linalg.norm(x_tbl))
        x_tbl /= max(1e-9, xn)
        y_tbl = np.cross(n_tbl, x_tbl)
        R_tbl = np.vstack([x_tbl, y_tbl, n_tbl])

        pts_c = np.stack([((xs_g - np.float32(cx)) * zm / np.float32(fx))[val],
                          ((ys_g - np.float32(cy)) * zm / np.float32(fy))[val],
                          zm[val]], axis=-1).astype(np.float64)
        nrm_c = nrm_cam[val].astype(np.float64)
        pts_t = pts_c @ R_tbl.T
        pts_t[:, 2] += d_tbl
        nrm_t = nrm_c @ R_tbl.T
        nrm_t /= np.maximum(1e-9, np.linalg.norm(nrm_t, axis=1, keepdims=True))

        core_m = cv2.erode(m_u8, np.ones((9, 9), np.uint8), iterations=1)
        if int(np.count_nonzero(core_m)) < 120:
            core_m = m_u8
        is_core = core_m[val] > 0

        side_3d = nrm_t[is_core & (np.abs(nrm_t[:, 2]) < 0.80)]
        if len(side_3d) < 80:
            continue
        _, evecs = np.linalg.eigh((side_3d.T @ side_3d) / float(len(side_3d)))
        tilt_deg = float(math.degrees(math.acos(float(np.clip(abs(evecs[2, 0]), 0.0, 1.0)))))
        if tilt_deg > 11.5:
            continue
        upright_cands += 1

        H_i = float(np.percentile(pts_t[:, 2], 99.6))
        if H_i < 0.025 or H_i > 0.36:
            continue
        n_xy = np.hypot(nrm_t[:, 0], nrm_t[:, 1])
        side = is_core & (pts_t[:, 2] >= 0.14 * H_i) & (pts_t[:, 2] <= 0.86 * H_i) & (n_xy >= 0.60)
        n_side = int(np.count_nonzero(side))
        if n_side < 100:
            continue

        p_s = pts_t[side, :2]
        n_s = nrm_t[side, :2] / n_xy[side, None]
        t_k = np.column_stack([-n_s[:, 1], n_s[:, 0]])
        eigs = np.linalg.eigvalsh((t_k.T @ t_k) / float(n_side))
        if float(eigs.min()) / max(1e-9, float(eigs.max())) < 0.065:
            continue

        rng = np.random.default_rng(42 + i)
        best_c, best_r, best_sc = None, 0.0, -1
        idx1 = rng.integers(0, n_side, size=240)
        idx2 = rng.integers(0, n_side, size=240)
        for k1, k2 in zip(idx1.tolist(), idx2.tolist()):
            det = t_k[k1, 0] * t_k[k2, 1] - t_k[k1, 1] * t_k[k2, 0]
            if abs(det) < 0.28:
                continue
            b1 = float(np.dot(t_k[k1], p_s[k1]))
            b2 = float(np.dot(t_k[k2], p_s[k2]))
            cx_c = (b1 * t_k[k2, 1] - b2 * t_k[k1, 1]) / det
            cy_c = (t_k[k1, 0] * b2 - t_k[k2, 0] * b1) / det
            dp = p_s - np.array([cx_c, cy_c], dtype=np.float64)
            inl = (np.abs(np.sum(t_k * dp, axis=1)) <= 0.0038) & (np.sum(n_s * dp, axis=1) > 0.0)
            if int(np.count_nonzero(inl)) < max(70, int(0.18 * n_side)):
                continue
            r_vals = np.hypot(dp[inl, 0], dp[inl, 1])
            r_med = float(np.median(r_vals))
            if r_med < 0.012 or r_med > 0.16:
                continue
            sc = int(np.count_nonzero(inl & (np.abs(np.hypot(dp[:, 0], dp[:, 1]) - r_med) <= 0.0045)))
            if sc > best_sc:
                best_sc = sc
                best_c = np.array([cx_c, cy_c], dtype=np.float64)
                best_r = r_med
        if best_c is None:
            continue

        dp = p_s - best_c
        r_dp = np.hypot(dp[:, 0], dp[:, 1])
        tight = (
            (np.abs(np.sum(t_k * dp, axis=1)) <= 0.0038)
            & (np.sum(n_s * dp, axis=1) > 0.0)
            & (np.abs(r_dp - best_r) <= 0.0045)
        )
        tight_frac = float(np.count_nonzero(tight)) / float(n_side)
        geom_circle_frac = float(np.mean(np.abs(r_dp - best_r) <= max(0.0042, 0.10 * best_r)))
        if tight_frac < 0.36 or geom_circle_frac < 0.60 or int(np.count_nonzero(tight)) < 70:
            continue

        best_c = np.linalg.solve(t_k[tight].T @ t_k[tight] + 1e-9 * np.eye(2), t_k[tight].T @ np.sum(t_k[tight] * p_s[tight], axis=1))
        dp_t = p_s[tight] - best_c
        r_tight = np.hypot(dp_t[:, 0], dp_t[:, 1])
        best_r = float(np.median(r_tight))
        if best_r < 0.012 or best_r > 0.16 or float(np.std(r_tight)) > max(0.0032, 0.08 * best_r):
            continue

        pts_ct = pts_t.copy()
        pts_ct[:, 0] -= best_c[0]
        pts_ct[:, 1] -= best_c[1]
        r_all = np.hypot(pts_ct[:, 0], pts_ct[:, 1])
        prot = (pts_ct[:, 2] >= 0.10 * H_i) & (pts_ct[:, 2] <= 0.92 * H_i) & (r_all > best_r + 0.0065) & (r_all < best_r + 0.055)
        n_prot = int(np.count_nonzero(prot))
        prot_az = math.atan2(float(np.median(pts_ct[prot, 1])), float(np.median(pts_ct[prot, 0]))) if n_prot >= 200 else None

        per_kf[i] = {
            "idx": i,
            "H": H_i,
            "R": best_r,
            "tight_frac": tight_frac,
            "c_xy": best_c,
            "R_tbl": R_tbl,
            "d_tbl": d_tbl,
            "pts_t": pts_ct,
            "nrm_t": nrm_t,
            "bgr": color_np[i][val],
            "n_prot": n_prot,
            "prot_az": prot_az,
        }

    if len(per_kf) < max(3, int(math.ceil(0.45 * max(1, upright_cands)))):
        return None

    med_H_0 = float(np.median([v["H"] for v in per_kf.values()]))
    med_R_0 = float(np.median([v["R"] for v in per_kf.values()]))
    kept_ids = [
        i for i, v in sorted(per_kf.items())
        if abs(v["H"] - med_H_0) <= max(0.006, 0.10 * med_H_0)
        and abs(v["R"] - med_R_0) <= max(0.004, 0.10 * med_R_0)
    ]
    if len(kept_ids) < 3:
        return None
    if float(np.std([per_kf[i]["R"] for i in kept_ids])) > max(0.0024, 0.055 * med_R_0):
        return None
    if float(np.std([per_kf[i]["H"] for i in kept_ids])) > max(0.0038, 0.055 * med_H_0):
        return None

    prot_frames = [i for i in kept_ids if per_kf[i]["prot_az"] is not None]
    has_protrusion = len(prot_frames) >= 3
    if not has_protrusion:
        if len(kept_ids) < max(3, int(math.ceil(0.65 * max(1, upright_cands)))):
            return None
        if float(np.median([per_kf[i]["tight_frac"] for i in kept_ids])) < 0.62:
            return None

    unary_angles: Dict[int, Tuple[float, float]] = {}
    if has_protrusion:
        for i in prot_frames:
            w_p = 1.5 * min(1.0, float(per_kf[i]["n_prot"]) / 1200.0)
            unary_angles[i] = (-float(per_kf[i]["prot_az"]), w_p)

    pair_edges: List[Tuple[int, int, float, float]] = []
    if eval_pair is not None:
        for idx_a, a in enumerate(kept_ids):
            for b in kept_ids[idx_a + 1:]:
                T_b_from_a, n_inl, _, _ = eval_pair(a, b, force_obj_only=True, min_inl=6)
                if T_b_from_a is None:
                    continue
                R_ba = per_kf[b]["R_tbl"] @ T_b_from_a[:3, :3] @ per_kf[a]["R_tbl"].T
                if float(R_ba[2, 2]) < 0.85:
                    continue
                dtheta_ab = -math.atan2(float(R_ba[1, 0]), float(R_ba[0, 0]))
                w_lg = 2.0 * min(1.0, float(n_inl) / 25.0)
                pair_edges.append((a, b, dtheta_ab, w_lg))

    theta_sol = _solve_azimuth_graph_so2(kept_ids, unary_angles, pair_edges)
    reg_ids = sorted(theta_sol.keys())
    if len(reg_ids) < 3:
        return None

    if has_protrusion:
        angs_s = sorted(math.degrees(theta_sol[i]) % 360.0 for i in reg_ids)
        gaps = [angs_s[k + 1] - angs_s[k] for k in range(len(angs_s) - 1)] + [360.0 - angs_s[-1] + angs_s[0]]
        if max(gaps) > 280.0:
            return None

    t_solve = time.perf_counter()
    aligned: List[dict] = []
    for i in reg_ids:
        v = per_kf[i]
        th = float(theta_sol[i])
        ca, sa = math.cos(th), math.sin(th)
        Rz = np.array([[ca, -sa, 0.0], [sa, ca, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        R_mc = Rz @ v["R_tbl"]
        t_mc = Rz @ np.array([-v["c_xy"][0], -v["c_xy"][1], v["d_tbl"]], dtype=np.float64)
        aligned.append({
            "idx": i,
            "H": v["H"],
            "R": v["R"],
            "ang_rad": -th,
            "pts_m": v["pts_t"] @ Rz.T,
            "nrm_m": v["nrm_t"] @ Rz.T,
            "bgr": v["bgr"],
            "R_cm": R_mc.T,
            "t_cm": -R_mc.T @ t_mc,
        })

    H_med = float(np.median([f["H"] for f in aligned]))
    R_med = float(np.median([f["R"] for f in aligned]))

    # Smooth meridian profile r_smooth(z) strictly from non-protrusion body points
    z_out_list, r_out_list, all_pts_list, all_nrm_list = [], [], [], []
    for f in aligned:
        pm, nm = f["pts_m"], f["nrm_m"]
        rm = np.hypot(pm[:, 0], pm[:, 1])
        az = np.arctan2(pm[:, 1], pm[:, 0])
        rad_n = (pm[:, 0] * nm[:, 0] + pm[:, 1] * nm[:, 1]) / np.maximum(1e-6, rm)
        n_xy = np.hypot(nm[:, 0], nm[:, 1])
        no_prot = (np.abs(az) >= math.radians(42.0)) if has_protrusion else np.ones(len(pm), dtype=bool)
        sel = no_prot & (pm[:, 2] >= 0.006) & (pm[:, 2] <= H_med - 0.003) & (rad_n > 0.35) & (n_xy >= 0.45) & (np.abs(rm - R_med) <= max(0.015, 0.35 * R_med))
        if np.any(sel):
            z_out_list.append(pm[sel, 2])
            r_out_list.append(rm[sel])
        all_pts_list.append(pm)
        all_nrm_list.append(nm)

    if not z_out_list:
        return None
    za = np.concatenate(z_out_list)
    ra = np.concatenate(r_out_list)
    nz_bins = max(48, int(round(H_med / 0.0014)))
    z_grid = np.linspace(0.0, H_med, nz_bins)
    r_raw = np.full(nz_bins, np.nan, dtype=np.float64)
    for kg, zg in enumerate(z_grid):
        is_end = (zg >= H_med - 0.005) or (zg <= 0.006)
        hw = 0.0018 if is_end else 0.0026
        sel_b = np.abs(za - zg) <= hw
        if int(np.count_nonzero(sel_b)) >= (6 if is_end else 15):
            r_raw[kg] = float(np.percentile(ra[sel_b], 75 if is_end else 55))
    ok_b = np.where(np.isfinite(r_raw))[0]
    if len(ok_b) < 6:
        return None
    r_interp = np.interp(np.arange(nz_bins), ok_b, r_raw[ok_b])
    r_smooth = r_interp.copy()
    for _ in range(2):
        nxt = r_smooth.copy()
        for kg in range(nz_bins):
            dz = z_grid - z_grid[kg]
            dr = r_smooth - r_smooth[kg]
            w = np.exp(-0.5 * (dz / 0.0032) ** 2 - 0.5 * (dr / 0.0020) ** 2)
            nxt[kg] = float(np.sum(w * r_smooth) / np.sum(w))
        r_smooth = nxt

    # Strict cross-sectional circularity check: reject non-round cross-sections (e.g. cuboids, irregular brackets)
    mid_chk = (za >= 0.14 * H_med) & (za <= 0.86 * H_med)
    if int(np.count_nonzero(mid_chk)) < 120:
        return None
    rad_rmse = float(np.sqrt(np.mean((ra[mid_chk] - np.interp(za[mid_chk], z_grid, r_smooth)) ** 2)))
    if rad_rmse > max(0.0026, 0.055 * R_med):
        return None

    pts_all = np.vstack(all_pts_list)
    nrm_all = np.vstack(all_nrm_list)
    r_all_m = np.hypot(pts_all[:, 0], pts_all[:, 1])
    rn_all = (pts_all[:, 0] * nrm_all[:, 0] + pts_all[:, 1] * nrm_all[:, 1]) / np.maximum(1e-6, r_all_m)

    in_wall_mask = (rn_all < -0.35) & (pts_all[:, 2] > 0.25 * H_med) & (pts_all[:, 2] < 0.94 * H_med) & (r_all_m < R_med + 0.002)
    top_lid_mask = (nrm_all[:, 2] > 0.65) & (r_all_m < 0.45 * float(r_smooth[-1])) & (pts_all[:, 2] > H_med - 0.006)
    is_hollow_top = (int(np.count_nonzero(in_wall_mask)) >= 50) and (int(np.count_nonzero(top_lid_mask)) < 35)

    # Check if tilted Pass-2 frames reveal a deep hollow interior floor even when upright frames only see upper inner wall
    mid_in = (rn_all < -0.45) & (pts_all[:, 2] > 0.35 * H_med) & (pts_all[:, 2] < 0.90 * H_med) & (r_all_m < R_med)
    if int(np.count_nonzero(mid_in)) >= 60:
        wall_deltas = np.interp(pts_all[mid_in, 2], z_grid, r_smooth) - r_all_m[mid_in]
        shell_t = float(np.clip(float(np.median(wall_deltas)), 0.0020, 0.0048))
    else:
        shell_t = 0.0032

    pocket_depth = 0.0
    cav_depth_np = raw_depth_np if raw_depth_np is not None else depth_np
    z_floor_tilted = _measure_cavity_from_tilted_views(
        reg_ids, color_np, cav_depth_np, masks, metas, K, depth_scale, H_med, shell_t, pocket_depth)
    in_floor1 = (nrm_all[:, 2] > 0.65) & (r_all_m < 0.50 * float(r_smooth[0])) & (pts_all[:, 2] < 0.65 * H_med)
    if z_floor_tilted is not None:
        is_hollow_top = True
        z_in_floor = z_floor_tilted
    elif int(np.count_nonzero(in_floor1)) >= 30:
        z_in_floor = max(pocket_depth + shell_t, float(np.median(pts_all[in_floor1, 2])))
    else:
        z_in_floor = max(pocket_depth + shell_t, 0.0055)
    z_in_floor = min(z_in_floor, max(pocket_depth + shell_t, H_med - 0.008))

    # Construct closed CCW meridian profile with smooth rounded lip
    prof: List[List[float]] = [[float(frac * r_smooth[0]), 0.0] for frac in np.linspace(0.0, 1.0, 20, endpoint=False)]
    for kg in range(nz_bins):
        prof.append([float(r_smooth[kg]), float(z_grid[kg])])
    if is_hollow_top:
        r_lip_mid = float(r_smooth[-1]) - 0.5 * shell_t
        for a_lip in np.linspace(0.0, math.pi, 7)[1:-1]:
            prof.append([float(r_lip_mid + 0.5 * shell_t * math.cos(a_lip)), float(H_med + 0.45 * shell_t * math.sin(a_lip))])
        idx_in = np.where(z_grid >= z_in_floor)[0]
        for kg in idx_in[::-1]:
            prof.append([max(0.002, float(r_smooth[kg]) - shell_t), float(z_grid[kg])])
        r_fl_in = max(0.002, float(np.interp(z_in_floor, z_grid, r_smooth)) - shell_t)
        for frac in np.linspace(1.0, 0.0, 20, endpoint=True):
            prof.append([float(frac * r_fl_in), float(z_in_floor)])
    else:
        for frac in np.linspace(1.0, 0.0, 20, endpoint=True)[1:]:
            prof.append([float(frac * r_smooth[-1]), float(H_med)])

    mug_body = _revolve_closed_profile_mesh(np.asarray(prof, dtype=np.float64), n_seg=180)
    if mug_body is None:
        return None

    # Compute seamless diffuse base color & per-frame exposure-normalized multi-view RGB texture projection
    body_bgr_samples = []
    for f in aligned:
        pm, nm, bg = f["pts_m"], f["nrm_m"], f["bgr"]
        rm = np.hypot(pm[:, 0], pm[:, 1])
        az = np.arctan2(pm[:, 1], pm[:, 0])
        rad_n = (pm[:, 0] * nm[:, 0] + pm[:, 1] * nm[:, 1]) / np.maximum(1e-6, rm)
        no_prot = (np.abs(az) >= math.radians(42.0)) if has_protrusion else np.ones(len(pm), dtype=bool)
        sel_b = no_prot & (rad_n >= 0.25) & (pm[:, 2] >= 0.08 * H_med) & (pm[:, 2] <= 0.92 * H_med) & (np.abs(rm - R_med) <= 0.008)
        if int(np.count_nonzero(sel_b)) >= 40:
            body_bgr_samples.append(bg[sel_b])
    if not body_bgr_samples:
        body_bgr_samples = [f["bgr"] for f in aligned]

    all_body_bgr = np.vstack(body_bgr_samples)
    base_rgb = np.median(all_body_bgr[:, [2, 1, 0]].astype(np.float64) / 255.0, axis=0)
    hsv_b = cv2.cvtColor(all_body_bgr.reshape(-1, 1, 3), cv2.COLOR_BGR2HSV).reshape(-1, 3)
    diff_px = ~((hsv_b[:, 2] >= 238) & (hsv_b[:, 1] < 85))
    global_gain = 1.0
    if np.any(diff_px):
        p90_c = float(np.percentile(all_body_bgr[diff_px].max(axis=1), 90)) / 255.0
        if p90_c < 0.78:
            global_gain = float(np.clip(0.88 / max(0.38, p90_c), 1.0, 1.38))
    base_rgb = np.clip(base_rgb * global_gain, 0.0, 1.0)

    vb = np.asarray(mug_body.vertices)
    nb = np.asarray(mug_body.vertex_normals)
    rb_xy = np.hypot(vb[:, 0], vb[:, 1])
    is_outer_wall = (rb_xy >= R_med - 0.006) & ((vb[:, 0] * nb[:, 0] + vb[:, 1] * nb[:, 1]) / np.maximum(1e-6, rb_xy) > 0.35)

    # Blend seamlessly with weak global base_rgb prior so unobserved/grazing sectors have zero hard seams
    prior_w = 0.06
    col_acc = np.tile(base_rgb * prior_w, (len(vb), 1))
    w_sum = np.full(len(vb), prior_w, dtype=np.float64)

    for g, b_samp in zip(aligned, body_bgr_samples if len(body_bgr_samples) == len(aligned) else [all_body_bgr] * len(aligned)):
        idx_g = g["idx"]
        med_g = np.median(b_samp[:, [2, 1, 0]].astype(np.float64) / 255.0, axis=0)
        rel_gain = np.clip(base_rgb / np.maximum(0.08, med_g), 0.78, 1.28)
        m_er = cv2.erode((masks[idx_g] > 0).astype(np.uint8), np.ones((7, 7), np.uint8), iterations=1)
        dm_g = depth_np[idx_g].astype(np.float32) / float(depth_scale)
        rgb_g = np.clip((cv2.cvtColor(color_np[idx_g], cv2.COLOR_BGR2RGB).astype(np.float64) / 255.0) * rel_gain[None, None, :], 0.0, 1.0)

        pc_g = (vb @ g["R_cm"].T) + g["t_cm"]
        nc_g = nb @ g["R_cm"].T
        ray_d = -pc_g / np.maximum(1e-9, np.linalg.norm(pc_g, axis=1, keepdims=True))
        cos_v = np.sum(nc_g * ray_d, axis=1)
        ug = np.round(pc_g[:, 0] * fx / np.maximum(1e-6, pc_g[:, 2]) + cx).astype(np.int32)
        vg = np.round(pc_g[:, 1] * fy / np.maximum(1e-6, pc_g[:, 2]) + cy).astype(np.int32)
        ok = is_outer_wall & (cos_v > 0.38) & (ug >= 0) & (ug < w_img) & (vg >= 0) & (vg < h_img)
        if has_protrusion:
            # Avoid handle front shadow/occlusion artifact onto wall near handle azimuth
            v_az = np.arctan2(vb[:, 1], vb[:, 0])
            ok &= (np.abs(v_az) >= math.radians(16.0))
        ok_idx = np.where(ok)[0]
        if len(ok_idx) == 0:
            continue
        u_o, v_o = ug[ok_idx], vg[ok_idx]
        z_o = pc_g[ok_idx, 2]
        d_o = dm_g[v_o, u_o]
        vis_ok = (m_er[v_o, u_o] > 0) & (d_o > 0.08) & (np.abs(z_o - d_o) <= 0.0065)
        v_idx = ok_idx[vis_ok]
        if len(v_idx) == 0:
            continue
        w_v = ((cos_v[v_idx] - 0.38) / 0.62) ** 3.0
        col_acc[v_idx] += w_v[:, None] * rgb_g[vg[v_idx], ug[v_idx]]
        w_sum[v_idx] += w_v

    v_rgb = col_acc / w_sum[:, None]
    is_inner = (rb_xy < R_med - 0.5 * shell_t) & (vb[:, 2] >= z_in_floor - 1e-4)
    v_rgb[is_inner] = base_rgb * 0.92
    mug_body.vertex_colors = o3d.utility.Vector3dVector(np.clip(v_rgb, 0.0, 1.0))

    full_mesh = mug_body
    mode_str = "axisymmetric_textured"
    if has_protrusion:
        broadside = [f for f in aligned if abs(math.cos(f["ang_rad"])) >= 0.65]
        if broadside:
            gx_min, gx_max = max(0.004, R_med - 0.55 * shell_t), R_med + 0.056
            gz_min, gz_max = 0.0, H_med
            res_2d = 0.0005
            nx_g = int(round((gx_max - gx_min) / res_2d))
            nz_g = int(round((gz_max - gz_min) / res_2d))
            xs_2d = gx_min + (np.arange(nx_g) + 0.5) * res_2d
            zs_2d = gz_min + (np.arange(nz_g) + 0.5) * res_2d
            XX, ZZ = np.meshgrid(xs_2d, zs_2d)
            P_plane = np.column_stack([XX.ravel(), np.zeros(XX.size), ZZ.ravel()])

            occ_votes = np.zeros(XX.size, dtype=np.float64)
            tot_votes = np.zeros(XX.size, dtype=np.float64)
            for g in broadside:
                pc_g = (P_plane @ g["R_cm"].T) + g["t_cm"]
                ug = np.round(pc_g[:, 0] * fx / np.maximum(1e-6, pc_g[:, 2]) + cx).astype(np.int32)
                vg = np.round(pc_g[:, 1] * fy / np.maximum(1e-6, pc_g[:, 2]) + cy).astype(np.int32)
                inb = (ug >= 0) & (ug < w_img) & (vg >= 0) & (vg < h_img) & (pc_g[:, 2] > 0.08)
                wb = abs(math.cos(g["ang_rad"])) ** 2
                tot_votes[inb] += wb
                mg_b = masks[g["idx"]] > 0
                occ_votes[inb] += wb * mg_b[vg[inb], ug[inb]].astype(np.float64)

            occ_prob = np.where(tot_votes > 0, occ_votes / np.maximum(1e-6, tot_votes), 0.0).reshape(nz_g, nx_g)
            occ_smooth = cv2.GaussianBlur(occ_prob.astype(np.float32), (7, 7), 1.4)
            bw_h = (occ_smooth >= 0.52).astype(np.uint8)
            outside_col = min(nx_g - 2, max(1, int(round((R_med + 0.001 - gx_min) / res_2d))))
            bw_ext = bw_h.copy()
            bw_ext[:, :outside_col] = 0
            num_c, lbl_c, st_c, _ = cv2.connectedComponentsWithStats(bw_ext, connectivity=8)
            if num_c > 1:
                best_cid = 1 + int(np.argmax(st_c[1:, cv2.CC_STAT_AREA]))
                bw_ext = (lbl_c == best_cid).astype(np.uint8)
                root_rows = np.where(bw_ext[:, outside_col] > 0)[0]
                if len(root_rows) > 0:
                    bw_ext[root_rows[:, None], :outside_col] = 1
                y_samples = []
                for f in aligned:
                    if abs(math.sin(f["ang_rad"])) >= 0.50:
                        pm = f["pts_m"]
                        sel_h = (pm[:, 0] > R_med + 0.008) & (pm[:, 2] > 0.15 * H_med) & (pm[:, 2] < 0.85 * H_med)
                        if int(np.count_nonzero(sel_h)) >= 80:
                            y_samples.append(0.5 * float(np.percentile(pm[sel_h, 1], 92) - np.percentile(pm[sel_h, 1], 8)))
                half_thick_y = float(np.clip(np.median(y_samples) if y_samples else 0.0062, 0.0040, 0.0110))
                h_mesh = _build_rounded_2d_protrusion_mesh(bw_ext, xs_2d, zs_2d, res_2d, half_thick_y)
                if h_mesh is not None:
                    h_mesh.paint_uniform_color(base_rgb.tolist())
                    full_mesh = mug_body + h_mesh
                    mode_str = "revolved_with_protrusion"
                    # Proper solid union (body + handle) instead of two intersecting shells
                    try:
                        prof_y = _protrusion_profile_y(bw_ext, res_2d, half_thick_y)
                        un_mesh = _union_body_and_protrusion_sdf(mug_body, prof_y, xs_2d, zs_2d, full_mesh)
                    except Exception as exc:  # keep previous behaviour on any failure
                        print(f"   [Revolve] SDF union failed ({exc}); keeping concatenated body+handle")
                        un_mesh = None
                    if un_mesh is not None:
                        full_mesh = un_mesh

    rev_views = []
    for f in aligned:
        idx_f = int(f["idx"])
        if masks[idx_f] is None:
            continue
        T_cm = np.eye(4, dtype=np.float64)
        T_cm[:3, :3] = f["R_cm"]
        T_cm[:3, 3] = f["t_cm"]
        rev_views.append({
            "idx": idx_f,
            "T_cam_from_mesh": T_cm,
            "depth_m": depth_np[idx_f].astype(np.float32) / float(depth_scale),
            "mask_u8": (masks[idx_f] > 0).astype(np.uint8),
            "pts_mesh": f["pts_m"],
        })
    surf_metrics = _evaluate_mesh_surface_observations(full_mesh, rev_views, K)
    per_view_res_mm = surf_metrics["per_view_residual_mm"]

    vv_f = np.asarray(full_mesh.vertices)
    bmin, bmax = vv_f.min(axis=0), vv_f.max(axis=0)
    full_mesh.translate(-0.5 * (bmin + bmax))
    full_mesh.compute_vertex_normals()

    merged_pids = sorted({metas[i]["pass_id"] for i in reg_ids})
    input_passes = sorted({int(m.get("pass_id", 1)) for m in metas})
    return _evaluate_and_finalize_quality_report(
        mode=mode_str,
        title=f"Revolved Vessel ({mode_str})",
        mesh=full_mesh,
        out_ply=out_ply,
        report_path=report_path,
        n_input_kf=n_kf,
        n_valid_stage1_kf=len(valid_ids),
        reg_ids=sorted(reg_ids),
        input_passes=input_passes,
        passes_merged=merged_pids,
        num_verified_edges=None,
        num_graph_components=1,
        num_mesh_components_raw=1,
        per_view_residual_mm=per_view_res_mm,
        mesh_observed_coverage=surf_metrics["observed_surface_ratio"],
        extra_fields={"underside_or_multipass_constrained": bool(len(merged_pids) >= 2)},
        t0=t0,
        stage_sec=time.perf_counter() - t_solve,
        surface_observation_metrics=surf_metrics,
    )


def _try_build_axisymmetric_lathe_mesh(
    valid_ids: List[int],
    color_np: List[np.ndarray],
    depth_np: List[np.ndarray],
    masks: List[Optional[np.ndarray]],
    metas: List[dict],
    K: np.ndarray,
    depth_scale: float,
    colorful_flags: List[bool],
    out_ply: str,
    n_kf: int,
    t0: float,
    report_path: Optional[str] = None,
    eval_pair=None,
    raw_depth_np: Optional[List[np.ndarray]] = None,
) -> Optional[dict]:
    """Reconstruct watertight smooth thin-walled hollow axisymmetric or graphic/handled revolved vessel."""
    if not valid_ids:
        return None
    med_mask_px = float(np.median([int(np.count_nonzero(masks[i] > 0)) for i in valid_ids if masks[i] is not None]))

    per_frame_infos: List[dict] = []
    for i in valid_ids:
        if masks[i] is None or int(np.count_nonzero(masks[i] > 0)) < 0.35 * med_mask_px:
            continue
        inf = _analyze_single_frame_axisymmetry(
            i, color_np, depth_np, masks, metas, K, depth_scale, colorful_flags[i])
        per_frame_infos.append(inf)

    def _try_general_revolved_fallback():
        return _try_build_textured_or_handled_revolved_mesh(
            valid_ids, color_np, depth_np, masks, metas, K, depth_scale,
            eval_pair, out_ply, n_kf, t0, report_path=report_path, raw_depth_np=raw_depth_np,
        )

    n_prot_up = sum(1 for inf in per_frame_infos if inf["is_upright_table"] and inf["has_handle_protrusion"])
    n_up_tot = max(1, sum(1 for inf in per_frame_infos if inf["is_upright_table"]))
    n_axi = sum(1 for inf in per_frame_infos if inf["is_axisym"])
    rej_counts: Dict[str, int] = {}
    for inf in per_frame_infos:
        if not inf["is_axisym"]:
            key = (inf.get("reject") or "?").split("(")[0]
            rej_counts[key] = rej_counts.get(key, 0) + 1
    print(
        f"   [Lathe-Classifier] frames={len(per_frame_infos)} upright={sum(1 for i in per_frame_infos if i['is_upright_table'])} "
        f"axisym={n_axi} protrusion={n_prot_up} rejects={rej_counts}"
    )
    if os.environ.get("Z2C_DEBUG_LATHE"):
        for inf in per_frame_infos:
            print(f"      kf{inf['idx']:02d} pass={metas[inf['idx']].get('pass_id')} up={inf['is_upright_table']} "
                  f"tilt={inf['tilt_deg']:.1f} axi={inf['is_axisym']} prot={inf['has_handle_protrusion']} "
                  f"depth_holes={inf.get('depth_hole_frac')} reject={inf.get('reject')}")
    if n_prot_up >= max(2, int(math.ceil(0.20 * n_up_tot))):
        return _try_general_revolved_fallback()

    upright_infos = [inf for inf in per_frame_infos if inf["is_upright_table"]]
    axisym_infos = [inf for inf in upright_infos if inf["is_axisym"] and inf["kf_data"] is not None]
    if not axisym_infos or len(axisym_infos) < 0.65 * max(1, len(upright_infos)):
        return _try_general_revolved_fallback()

    all_kfs_raw = [inf["kf_data"] for inf in axisym_infos if inf["kf_data"] is not None]
    if not all_kfs_raw:
        return None
    med_H_all = float(np.median([k["height_m"] for k in all_kfs_raw]))
    med_R_all = float(np.median([k["r_med"] for k in all_kfs_raw]))
    kept_all = [
        k for k in all_kfs_raw
        if abs(k["height_m"] - med_H_all) <= max(0.008, 0.14 * med_H_all)
        and abs(k["r_med"] - med_R_all) <= max(0.006, 0.15 * med_R_all)
    ]
    if not kept_all:
        return None
    kept_all.sort(key=lambda k: k["idx"])

    t_lathe = time.perf_counter()

    def _extract_outer_zr(kfs_list: List[dict], flip_H: Optional[float] = None):
        pts = np.vstack([kf["pts_t"] for kf in kfs_list])
        nrm = np.vstack([kf["nrm_t"] for kf in kfs_list])
        H_loc = float(np.median([kf["height_m"] for kf in kfs_list]))
        r = np.hypot(pts[:, 0], pts[:, 1])
        n_xy = np.hypot(nrm[:, 0], nrm[:, 1])
        rad_n = (pts[:, 0] * nrm[:, 0] + pts[:, 1] * nrm[:, 1]) / np.maximum(1e-6, r)
        sel = (pts[:, 2] >= 0.0055) & (pts[:, 2] <= H_loc - 0.0020) & (rad_n > 0.35) & (n_xy >= 0.45)
        z_out = (flip_H - pts[sel, 2]) if flip_H is not None else pts[sel, 2]
        return z_out, r[sel]

    def _eval_outer_grid(z_pts: np.ndarray, r_pts: np.ndarray, z_grid_e: np.ndarray) -> np.ndarray:
        prof_r = np.full(len(z_grid_e), np.nan, dtype=np.float64)
        for k_g, zg in enumerate(z_grid_e):
            in_b = np.abs(z_pts - zg) <= 0.0028
            if int(np.count_nonzero(in_b)) >= 12:
                prof_r[k_g] = float(np.percentile(r_pts[in_b], 65))
        return prof_r

    # Classify every frame into upright base_kfs vs upside-down flip_kfs regardless of pass_id!
    pos_kfs: List[dict] = []
    neg_kfs: List[dict] = []
    valid_slopes: List[Tuple[int, float]] = []
    for kf in kept_all:
        zk, rk = _extract_outer_zr([kf], None)
        mid_k = (zk >= 0.12 * kf["height_m"]) & (zk <= 0.88 * kf["height_m"])
        if int(np.count_nonzero(mid_k)) >= 30:
            sl_k = float(np.polyfit(zk[mid_k], rk[mid_k], 1)[0])
            valid_slopes.append((kf["idx"], sl_k))
            if sl_k >= 0.0:
                pos_kfs.append(kf)
            else:
                neg_kfs.append(kf)

    base_kfs: List[dict] = []
    flip_kfs: List[dict] = []
    if valid_slopes and float(np.median([abs(s) for _, s in valid_slopes])) >= 0.025:
        if pos_kfs and neg_kfs:
            # Prefer Pass 1 majority, breaking ties toward earliest observed orientation (kept_all[0])
            pos_p1 = sum(1 for k in pos_kfs if int(metas[k["idx"]].get("pass_id", 1)) == 1)
            neg_p1 = sum(1 for k in neg_kfs if int(metas[k["idx"]].get("pass_id", 1)) == 1)
            first_idx = valid_slopes[0][0]
            first_is_pos = (valid_slopes[0][1] >= 0.0)
            if first_is_pos or pos_p1 > neg_p1:
                base_kfs = pos_kfs
                flip_kfs = neg_kfs
            else:
                base_kfs = neg_kfs
                flip_kfs = pos_kfs
            base_set = {k["idx"] for k in base_kfs}
            flip_set = {k["idx"] for k in flip_kfs}
            for k in kept_all:
                if k["idx"] not in base_set and k["idx"] not in flip_set:
                    base_kfs.append(k)
        else:
            base_kfs = list(kept_all)
    else:
        first_pid = int(metas[kept_all[0]["idx"]].get("pass_id", 1))
        base_kfs = [k for k in kept_all if int(metas[k["idx"]].get("pass_id", 1)) == first_pid]
        cand_flip = [k for k in kept_all if int(metas[k["idx"]].get("pass_id", 1)) != first_pid]
        if cand_flip:
            z1_t, r1_t = _extract_outer_zr(base_kfs, None)
            H1_t = float(np.median([k["height_m"] for k in base_kfs]))
            ze_t = np.linspace(0.08 * H1_t, 0.92 * H1_t, 24)
            rp1_t = _eval_outer_grid(z1_t, r1_t, ze_t)
            H_mid_t = 0.5 * (H1_t + float(np.median([k["height_m"] for k in cand_flip])))
            z2_s, r2_s = _extract_outer_zr(cand_flip, None)
            rp2_s = _eval_outer_grid(z2_s, r2_s, ze_t)
            ok_s = np.isfinite(rp1_t) & np.isfinite(rp2_s)
            err_s = float(np.mean(np.abs(rp1_t[ok_s] - rp2_s[ok_s]))) if int(np.count_nonzero(ok_s)) >= 6 else 0.0
            z2_f, r2_f = _extract_outer_zr(cand_flip, H_mid_t)
            rp2_f = _eval_outer_grid(z2_f, r2_f, ze_t)
            ok_f = np.isfinite(rp1_t) & np.isfinite(rp2_f)
            err_f = float(np.mean(np.abs(rp1_t[ok_f] - rp2_f[ok_f]))) if int(np.count_nonzero(ok_f)) >= 6 else 0.0
            if first_pid != 2 or err_f < err_s - 0.0005:
                flip_kfs = cand_flip
            else:
                base_kfs.extend(cand_flip)

    if not base_kfs:
        base_kfs = list(kept_all)
        flip_kfs = []

    H1 = float(np.median([k["height_m"] for k in base_kfs]))
    z1_o, r1_o = _extract_outer_zr(base_kfs, None)
    if len(z1_o) < 60:
        return None
    z_eval = np.linspace(0.08 * H1, 0.92 * H1, 24)
    r_prof1 = _eval_outer_grid(z1_o, r1_o, z_eval)

    z_all_outer = [z1_o]
    r_all_outer = [r1_o]
    p2_flipped_kfs: List[dict] = []
    combined_raw_kfs: List[dict] = list(base_kfs)
    H_align = H1

    if flip_kfs:
        Hf_med = float(np.median([kf["height_m"] for kf in flip_kfs]))
        Hf_mid = 0.5 * (H1 + Hf_med)
        best_H, best_err = Hf_mid, 1e9
        for dh in np.linspace(-0.006, 0.006, 61):
            Hc = Hf_mid + float(dh)
            z2_fl, r2_fl = _extract_outer_zr(flip_kfs, Hc)
            r_fl = _eval_outer_grid(z2_fl, r2_fl, z_eval)
            ok_f = np.isfinite(r_prof1) & np.isfinite(r_fl)
            if int(np.count_nonzero(ok_f)) < 6:
                continue
            err_f = float(np.mean(np.abs(r_prof1[ok_f] - r_fl[ok_f]))) + 0.15 * abs(float(dh))
            if err_f < best_err:
                best_err = err_f
                best_H = Hc
        H_use = best_H if best_err < 1e8 else Hf_mid
        H_align = 0.5 * (H1 + H_use)
        z2_u, r2_u = _extract_outer_zr(flip_kfs, H_use)
        z_all_outer.append(z2_u)
        r_all_outer.append(r2_u)
        p2_flipped_kfs.extend(flip_kfs)
        for kf in flip_kfs:
            pts_m = kf["pts_t"].copy()
            nrm_m = kf["nrm_t"].copy()
            cam_m = kf["cam_t"].copy()
            pts_m[:, 1] = -pts_m[:, 1]
            pts_m[:, 2] = H_use - pts_m[:, 2]
            nrm_m[:, 1] = -nrm_m[:, 1]
            nrm_m[:, 2] = -nrm_m[:, 2]
            cam_m[1] = -cam_m[1]
            cam_m[2] = H_use - cam_m[2]
            combined_raw_kfs.append({
                "idx": kf["idx"],
                "pts_t": pts_m,
                "nrm_t": nrm_m,
                "cam_t": cam_m,
                "R_tbl": kf["R_tbl"],
                "is_flipped": True,
                "bgr": kf["bgr"],
                "height_m": kf["height_m"],
                "r_med": kf["r_med"],
            })

    nz_bins = max(48, int(round(H_align / 0.0015)))
    z_grid = np.linspace(0.0, H_align, nz_bins)
    za = np.concatenate(z_all_outer)
    ra = np.concatenate(r_all_outer)

    r_raw = np.full(nz_bins, np.nan, dtype=np.float64)
    for k_g, zg in enumerate(z_grid):
        sel = np.abs(za - zg) <= 0.0028
        if int(np.count_nonzero(sel)) >= 10:
            r_raw[k_g] = float(np.percentile(ra[sel], 65))
    ok_b = np.where(np.isfinite(r_raw))[0]
    if len(ok_b) < 6:
        return None

    r_interp = np.interp(np.arange(nz_bins), ok_b, r_raw[ok_b])
    if ok_b[0] > 0 and len(ok_b) >= 6:
        k0, k1 = int(ok_b[0]), int(ok_b[min(len(ok_b) - 1, 5)])
        slope_lo = (r_raw[k1] - r_raw[k0]) / max(1, k1 - k0)
        for kk in range(0, k0):
            r_interp[kk] = max(0.005, r_raw[k0] + slope_lo * (kk - k0))
    if ok_b[-1] < nz_bins - 1 and len(ok_b) >= 6:
        k0, k1 = int(ok_b[max(0, len(ok_b) - 6)]), int(ok_b[-1])
        slope_hi = (r_raw[k1] - r_raw[k0]) / max(1, k1 - k0)
        for kk in range(k1 + 1, nz_bins):
            r_interp[kk] = max(0.005, r_raw[k1] + slope_hi * (kk - k1))

    # Smooth C1 Gaussian filter prevents abrupt shelves so inner offset never crosses outer wall
    r_smooth = r_interp.copy()
    for _ in range(2):
        nxt = r_smooth.copy()
        for k_g in range(nz_bins):
            dz = z_grid - z_grid[k_g]
            w = np.exp(-0.5 * (dz / 0.0038) ** 2)
            nxt[k_g] = float(np.sum(w * r_smooth) / np.sum(w))
        r_smooth = nxt

    pts1 = np.vstack([kf["pts_t"] for kf in base_kfs])
    nrm1 = np.vstack([kf["nrm_t"] for kf in base_kfs])
    r1_all = np.hypot(pts1[:, 0], pts1[:, 1])
    rn1 = (pts1[:, 0] * nrm1[:, 0] + pts1[:, 1] * nrm1[:, 1]) / np.maximum(1e-6, r1_all)

    in_wall_mask = (rn1 < -0.25) & (pts1[:, 2] > 0.18 * H_align) & (pts1[:, 2] < 0.95 * H_align)
    top_lid_mask = (nrm1[:, 2] > 0.65) & (r1_all < 0.45 * r_smooth[-1]) & (pts1[:, 2] > H_align - 0.006)
    is_hollow_top = (int(np.count_nonzero(in_wall_mask)) >= 25) and (int(np.count_nonzero(top_lid_mask)) < 35)

    pocket_depth = 0.0
    if p2_flipped_kfs:
        pts2 = np.vstack([kf["pts_t"] for kf in p2_flipped_kfs])
        nrm2 = np.vstack([kf["nrm_t"] for kf in p2_flipped_kfs])
        H2_med = float(np.median([kf["height_m"] for kf in p2_flipped_kfs]))
        r2_all = np.hypot(pts2[:, 0], pts2[:, 1])
        bot_cap2 = (nrm2[:, 2] > 0.55) & (r2_all < 0.65 * r_smooth[0]) & (pts2[:, 2] > 0.78 * H2_med) & (pts2[:, 2] < H2_med - 0.0012)
        if int(np.count_nonzero(bot_cap2)) >= 35:
            pocket_depth = float(np.clip(H2_med - float(np.median(pts2[bot_cap2, 2])), 0.0, min(0.014, 0.18 * H_align)))

    mid_in = (rn1 < -0.45) & (pts1[:, 2] > 0.25 * H_align) & (pts1[:, 2] < 0.82 * H_align)
    if int(np.count_nonzero(mid_in)) >= 60:
        wall_deltas = np.interp(pts1[mid_in, 2], z_grid, r_smooth) - r1_all[mid_in]
        shell_t = float(np.clip(float(np.median(wall_deltas)), 0.0020, 0.0045))
    else:
        shell_t = 0.0020

    cav_depth_np = raw_depth_np if raw_depth_np is not None else depth_np
    used_upright_ids = [k["idx"] for k in combined_raw_kfs]
    z_floor_tilted = _measure_cavity_from_tilted_views(
        used_upright_ids, color_np, cav_depth_np, masks, metas, K, depth_scale, H_align, shell_t, pocket_depth)
    in_floor1 = (nrm1[:, 2] > 0.65) & (r1_all < 0.50 * r_smooth[0]) & (pts1[:, 2] < 0.65 * H_align)
    if not is_hollow_top and z_floor_tilted is None:
        fx_p, fy_p, cx_p, cy_p = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
        h_im, w_im = cav_depth_np[0].shape
        angs_p = np.linspace(0.0, 2.0 * np.pi, 32, endpoint=False)
        rads_p = np.linspace(0.05, 0.70, 12) * float(r_smooth[-1])
        RR_p, AA_p = np.meshgrid(rads_p, angs_p)
        P_lid_tbl = np.column_stack([
            RR_p.ravel() * np.cos(AA_p.ravel()),
            RR_p.ravel() * np.sin(AA_p.ravel()),
            np.full(RR_p.size, H_align, dtype=np.float64),
        ])
        deep_fracs: List[float] = []
        for kf_b in base_kfs:
            if float(kf_b["cam_t"][2]) <= H_align + 0.015 or "R_tbl" not in kf_b:
                continue
            R_tb = kf_b["R_tbl"]
            P_cam_b = (P_lid_tbl - kf_b["cam_t"][None, :]) @ R_tb
            ok_z = P_cam_b[:, 2] > 0.08
            if not np.any(ok_z):
                continue
            u_b = np.round(P_cam_b[:, 0] * fx_p / np.maximum(1e-6, P_cam_b[:, 2]) + cx_p).astype(np.int32)
            v_b = np.round(P_cam_b[:, 1] * fy_p / np.maximum(1e-6, P_cam_b[:, 2]) + cy_p).astype(np.int32)
            in_im = ok_z & (u_b >= 0) & (u_b < w_im) & (v_b >= 0) & (v_b < h_im)
            if int(np.count_nonzero(in_im)) < 80:
                continue
            d_obs = cav_depth_np[kf_b["idx"]][v_b[in_im], u_b[in_im]].astype(np.float64) / float(depth_scale)
            Xc_o = (u_b[in_im].astype(np.float64) - cx_p) * d_obs / fx_p
            Yc_o = (v_b[in_im].astype(np.float64) - cy_p) * d_obs / fy_p
            Po_tbl = np.column_stack([Xc_o, Yc_o, d_obs]) @ R_tb.T + kf_b["cam_t"][None, :]
            ro_b = np.hypot(Po_tbl[:, 0], Po_tbl[:, 1])
            zo_b = Po_tbl[:, 2]
            deep_hit = (d_obs > 0.05) & (ro_b <= float(r_smooth[-1]) + 0.005) & ((H_align - zo_b) >= 0.0065)
            deep_fracs.append(float(np.mean(deep_hit)))
        if deep_fracs and float(np.median(deep_fracs)) >= 0.15:
            is_hollow_top = True
    if z_floor_tilted is not None:
        is_hollow_top = True
        z_in_floor = z_floor_tilted
    elif int(np.count_nonzero(in_floor1)) >= 30:
        z_in_floor = max(pocket_depth + shell_t, float(np.median(pts1[in_floor1, 2])))
    elif is_hollow_top:
        z_in_floor = max(pocket_depth + shell_t, 0.0060)
    else:
        z_in_floor = pocket_depth + shell_t
    z_in_floor = min(z_in_floor, max(pocket_depth + shell_t, H_align - 0.008))

    # Build strictly non-overlapping CCW float64 closed meridian contour (guaranteed watertight!)
    prof: List[List[float]] = []
    if pocket_depth >= 0.0012:
        r_skirt_in = max(0.004, float(r_smooth[0]) - shell_t)
        for frac in np.linspace(0.0, 1.0, 14, endpoint=False):
            prof.append([float(frac * r_skirt_in), pocket_depth])
        n_sk = max(3, int(round(pocket_depth / 0.0012)))
        for zz in np.linspace(pocket_depth, 0.0, n_sk, endpoint=False):
            prof.append([r_skirt_in, float(zz)])
        prof.append([r_skirt_in, 0.0])
    else:
        for frac in np.linspace(0.0, 1.0, 16, endpoint=False):
            prof.append([float(frac * r_smooth[0]), 0.0])

    for k_g in range(nz_bins):
        prof.append([float(r_smooth[k_g]), float(z_grid[k_g])])

    if is_hollow_top:
        r_top_out = float(r_smooth[-1])
        r_top_in = max(0.002, r_top_out - shell_t)
        r_lip_mid = 0.5 * (r_top_out + r_top_in)
        r_lip_half = 0.5 * (r_top_out - r_top_in)
        for a_lip in np.linspace(0.0, math.pi, 7)[1:-1]:
            prof.append([float(r_lip_mid + r_lip_half * math.cos(a_lip)), float(H_align + 0.35 * shell_t * math.sin(a_lip))])
        prof.append([float(r_top_in), float(H_align)])
        idx_inner = np.where((z_grid > z_in_floor + 0.0010) & (z_grid < H_align - 0.0010))[0]
        for k_g in idx_inner[::-1]:
            prof.append([max(0.002, float(r_smooth[k_g]) - shell_t), float(z_grid[k_g])])
        r_fl_in = max(0.002, float(np.interp(z_in_floor, z_grid, r_smooth)) - shell_t)
        for frac in np.linspace(1.0, 0.0, 16, endpoint=True):
            prof.append([float(frac * r_fl_in), float(z_in_floor)])
    else:
        for frac in np.linspace(1.0, 0.0, 16, endpoint=True)[1:]:
            prof.append([float(frac * r_smooth[-1]), float(H_align)])

    merged_pids = sorted(
        {int(metas[k["idx"]].get("pass_id", 1)) for k in combined_raw_kfs}
        | ({2} if z_floor_tilted is not None and any(int(metas[i].get("pass_id", 1)) == 2 for i in valid_ids) else set())
    )

    mesh = _revolve_closed_profile_mesh(np.asarray(prof, dtype=np.float64), n_seg=72)
    if mesh is None:
        return None
    vv = np.asarray(mesh.vertices)

    # Smooth 16-bin height-profiled diffuse RGB colors (zero horizontal lighting bands)
    pts_all = np.vstack([kf["pts_t"] for kf in combined_raw_kfs])
    nrm_all = np.vstack([kf["nrm_t"] for kf in combined_raw_kfs])
    bgr_all = np.vstack([kf["bgr"] for kf in combined_raw_kfs])
    r_all_c = np.hypot(pts_all[:, 0], pts_all[:, 1])
    rn_c = (pts_all[:, 0] * nrm_all[:, 0] + pts_all[:, 1] * nrm_all[:, 1]) / np.maximum(1e-6, r_all_c)
    ext_sel = (rn_c >= -0.25) | (pts_all[:, 2] >= H_align - 0.008) | (pts_all[:, 2] <= 0.008)
    if int(np.count_nonzero(ext_sel)) < 60:
        ext_sel = np.ones(len(pts_all), dtype=bool)

    rgb_ext = bgr_all[ext_sel][:, [2, 1, 0]].astype(np.float64) / 255.0
    z_ext = pts_all[ext_sel, 2]
    hsv_e = cv2.cvtColor(bgr_all[ext_sel].reshape(-1, 1, 3), cv2.COLOR_BGR2HSV).reshape(-1, 3)
    diff_px = ~((hsv_e[:, 2] >= 238) & (hsv_e[:, 1] < 85))
    if np.any(diff_px):
        p90 = float(np.percentile(bgr_all[ext_sel][diff_px].max(axis=1), 90)) / 255.0
        if p90 < 0.78:
            gain = float(np.clip(0.90 / max(0.38, p90), 1.0, 1.55))
            x_r = rgb_ext * gain
            rgb_ext = np.where(x_r <= 0.84, x_r, 1.0 - 0.16 * np.exp(-(x_r - 0.84) / 0.16))

    rgb_med_global = np.median(rgb_ext, axis=0)
    n_cbins = 16
    c_z_edges = np.linspace(0.0, H_align, n_cbins + 1)
    c_z_centers = 0.5 * (c_z_edges[:-1] + c_z_edges[1:])
    c_bins = np.empty((n_cbins, 3), dtype=np.float64)
    for bi in range(n_cbins):
        in_b = (z_ext >= c_z_edges[bi]) & (z_ext <= c_z_edges[bi + 1])
        c_bins[bi] = np.median(rgb_ext[in_b], axis=0) if int(np.count_nonzero(in_b)) >= 20 else rgb_med_global
    # 5-tap Gaussian smooth along height
    kern = np.array([0.1, 0.2, 0.4, 0.2, 0.1], dtype=np.float64)
    c_pad = np.pad(c_bins, ((2, 2), (0, 0)), mode="edge")
    c_smooth = np.zeros_like(c_bins)
    for ki, kv in enumerate(kern):
        c_smooth += kv * c_pad[ki : ki + n_cbins]

    vz = np.clip(vv[:, 2], 0.0, H_align)
    v_cols = np.column_stack([
        np.interp(vz, c_z_centers, c_smooth[:, 0]),
        np.interp(vz, c_z_centers, c_smooth[:, 1]),
        np.interp(vz, c_z_centers, c_smooth[:, 2]),
    ])
    vn = np.asarray(mesh.vertex_normals)
    vr = np.hypot(vv[:, 0], vv[:, 1])
    vnr = (vv[:, 0] * vn[:, 0] + vv[:, 1] * vn[:, 1]) / np.maximum(1e-6, vr)
    is_inner_v = (vnr < -0.30) | ((vn[:, 2] > 0.50) & (vv[:, 2] < 0.50 * H_align))
    ao = np.where(is_inner_v, 0.94, 1.0)[:, None]
    mesh.vertex_colors = o3d.utility.Vector3dVector(np.clip(v_cols * ao, 0.0, 1.0))

    R_flip_180x = np.diag([1.0, -1.0, -1.0])
    lathe_views = []
    for kf in combined_raw_kfs:
        idx_k = int(kf["idx"])
        if masks[idx_k] is None:
            continue
        R_tbl_k = np.asarray(kf["R_tbl"], dtype=np.float64)
        cam_k = np.asarray(kf["cam_t"], dtype=np.float64)
        R_cm_k = (R_tbl_k.T @ R_flip_180x) if kf.get("is_flipped", False) else R_tbl_k.T
        t_cm_k = -(R_cm_k @ cam_k)
        T_cm_k = np.eye(4, dtype=np.float64)
        T_cm_k[:3, :3] = R_cm_k
        T_cm_k[:3, 3] = t_cm_k
        lathe_views.append({
            "idx": idx_k,
            "T_cam_from_mesh": T_cm_k,
            "depth_m": depth_np[idx_k].astype(np.float32) / float(depth_scale),
            "mask_u8": (masks[idx_k] > 0).astype(np.uint8),
            "pts_mesh": kf["pts_t"],
        })
    surf_metrics = _evaluate_mesh_surface_observations(mesh, lathe_views, K)
    per_view_res_mm = surf_metrics["per_view_residual_mm"]

    bmin, bmax = vv.min(axis=0), vv.max(axis=0)
    mesh.translate(-0.5 * (bmin + bmax))
    mesh.compute_vertex_normals()

    reg_indices = sorted(kf["idx"] for kf in combined_raw_kfs)
    input_passes = sorted({int(m.get("pass_id", 1)) for m in metas})
    return _evaluate_and_finalize_quality_report(
        mode="axisymmetric_thin_shell",
        title="Axisymmetric Thin-Shell Lathe",
        mesh=mesh,
        out_ply=out_ply,
        report_path=report_path,
        n_input_kf=n_kf,
        n_valid_stage1_kf=len(valid_ids),
        reg_ids=reg_indices,
        input_passes=input_passes,
        passes_merged=merged_pids,
        num_verified_edges=None,
        num_graph_components=1,
        num_mesh_components_raw=1,
        per_view_residual_mm=per_view_res_mm,
        mesh_observed_coverage=surf_metrics["observed_surface_ratio"],
        extra_fields={"underside_or_multipass_constrained": bool(len(p2_flipped_kfs) > 0 or len(merged_pids) >= 2)},
        t0=t0,
        stage_sec=time.perf_counter() - t_lathe,
        surface_observation_metrics=surf_metrics,
    )


def build_smart_multiview_mesh(
    session_dir: str,
    out_ply: str,
    voxel: float = 0.0018,
    max_keyframes: int = 30,
    report_path: Optional[str] = None,
    pipeline_version: str = "v2",
    target_tris: int = 8000,
    allow_default_intrinsics: bool = False,
) -> dict:
    t0 = time.perf_counter()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    K_o3d, K, depth_scale = _load_intrinsics(session_dir, allow_default=allow_default_intrinsics)
    color_np, depth_np, init_masks, metas = _load_or_select_keyframes(
        session_dir, K, depth_scale, max_keyframes=max_keyframes)
    n_kf = len(color_np)
    if n_kf < 2:
        raise RuntimeError(f"Only {n_kf} valid keyframes available; need at least 2 views.")
    exp_hw = (int(K_o3d.height), int(K_o3d.width))
    for idx, (rgb_i, dep_i) in enumerate(zip(color_np, depth_np)):
        if rgb_i.shape[:2] != exp_hw or dep_i.shape[:2] != exp_hw:
            raise ValueError(
                f"Keyframe #{idx} resolution (rgb={rgb_i.shape[:2]}, depth={dep_i.shape[:2]}) "
                f"does not match intrinsics.json {exp_hw}."
            )
    print(f"[SmartBuilder] Loaded {n_kf} keyframes across passes {sorted({m['pass_id'] for m in metas})}")
    _stabilize_session_table_planes(depth_np, metas, K, depth_scale, fg_masks=init_masks)

    # ── Stage 1: SAM2ImagePredictor + Tabletop Subtraction + Hand Peel -> Unload ──
    t1 = time.perf_counter()
    masks = _refine_masks_stage1_sam2(color_np, depth_np, init_masks, metas, K, depth_scale, device)
    valid_ids = [i for i, m in enumerate(masks) if m is not None]
    if len(valid_ids) < 2:
        raise RuntimeError("Fewer than 2 valid masked keyframes after Stage 1.")

    raw_depth_np = [d.copy() for d in depth_np]
    clean_px = [int(np.count_nonzero(masks[i] > 0)) for i in valid_ids if not metas[i].get("hand_detected", False)]
    if len(clean_px) >= 2:
        med_clean_px = float(np.median(clean_px))
        for i in list(valid_ids):
            if len([k for k in valid_ids if masks[k] is not None]) <= 2:
                break
            px_i = int(np.count_nonzero(masks[i] > 0))
            if metas[i].get("hand_detected", False) and px_i > 1.60 * med_clean_px:
                masks[i] = None
                print(f"   [Stage 1] Pruned hand/arm outlier keyframe #{i} ({px_i} px vs median {med_clean_px:.0f} px)")
        valid_ids = [i for i, m in enumerate(masks) if m is not None]
    if len(valid_ids) < 2:
        raise RuntimeError("Fewer than 2 valid masked keyframes after Stage 1 QC.")
    print(f"   [Stage 1] Topology-safe 3D-anchored masks done in {time.perf_counter() - t1:.2f}s ({len(valid_ids)}/{n_kf} valid)")

    # ── Stage 2: Uncertainty-Weighted Screened Poisson Depth-Normal Integration ──
    fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
    stage2_normals: Dict[int, np.ndarray] = {}
    stage2_confs: Dict[int, np.ndarray] = {}
    if pipeline_version == "v3":
        from depth_normal_integrator import integrate_multiview_depth_normals

        depth_np, stage2_normals, stage2_confs, _s2_diag = integrate_multiview_depth_normals(
            color_np=color_np,
            depth_np=raw_depth_np,
            masks=masks,
            K=K,
            depth_scale=depth_scale,
            valid_indices=valid_ids,
            normal_backend="auto",
            device=device,
        )
    else:
        dpf = DepthPreFilter(
            surface_smoothing="normal", gap_filling="normal", noise_removal="strong",
            outlier_removal_level=1, normal_outlier_removal="normal",
            edge_artifact_removal=True, depth_min_mm=80.0, depth_max_mm=1200.0,
        )
        for i in valid_ids:
            depth_np[i] = dpf.process_frame(
                depth_np[i], mask=masks[i], fx=fx, fy=fy, cx=cx, cy=cy, depth_scale=depth_scale)

    _stabilize_session_table_planes(depth_np, metas, K, depth_scale, fg_masks=masks)

    if pipeline_version == "v3":
        from multicue_pose_estimator import estimate_multicue_poses
        from surfel_pose_ba import optimize_and_reconstruct_surfel_ba

        # Cuboid runs strictly in Pose-Prior mode (never overwrites open cavities, recesses or hybrid shapes!)
        cuboid_prior_info = None
        cuboid_prior = detect_and_solve_cuboid(
            color_np, depth_np, masks, metas, K, depth_scale, pose_prior_only=True
        )
        if cuboid_prior is not None:
            _, cuboid_prior_info = cuboid_prior

        helper_fns = {
            "make_o3d_cloud": _make_o3d_cloud,
            "extract_and_match_stage2": _extract_and_match_stage2,
            "refine_pair_icp": _refine_pair_icp,
            "mean_nn_color_error": _mean_nn_color_error,
            "projective_surface_score": _projective_surface_score,
            "solve_geometric_pair_6dof": _solve_geometric_pair_6dof,
            "solve_component_pgo": _solve_component_pgo,
            "merge_component_by_flip_and_fpfh": _merge_component_by_flip_and_fpfh,
            "solve_kabsch": _solve_kabsch,
            "ransac_kabsch_3d": _ransac_kabsch_3d,
            "compute_cam_normal_map": _compute_cam_normal_map,
        }
        T_w_from_cam, passes_merged, virtual_surfels, s3_diag = estimate_multicue_poses(
            color_np=color_np,
            depth_np=depth_np,
            stage2_normals=stage2_normals,
            masks=masks,
            metas=metas,
            K=K,
            K_o3d=K_o3d,
            depth_scale=depth_scale,
            valid_ids=valid_ids,
            device=device,
            helper_fns=helper_fns,
            cuboid_prior_info=cuboid_prior_info,
        )

        t4 = time.perf_counter()
        mesh, T_w_from_cam, s4_diag = optimize_and_reconstruct_surfel_ba(
            color_np=color_np,
            depth_np=depth_np,
            raw_depth_np=raw_depth_np,
            stage2_normals=stage2_normals,
            stage2_confs=stage2_confs,
            masks=masks,
            metas=metas,
            T_w_from_cam=T_w_from_cam,
            virtual_surfels=virtual_surfels,
            passes_merged=passes_merged,
            K=K,
            depth_scale=depth_scale,
            voxel=voxel,
            device=device,
            tight_prior=(int(s3_diag.get("cuboid_prior_edges", 0)) > 0),
        )
        reg_ids = sorted(T_w_from_cam.keys())
        _cad_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "cad_postprocess"))
        if _cad_dir not in sys.path:
            sys.path.insert(0, _cad_dir)
        from crystallize_cad import canonicalize_area_weighted, crystallize_mesh_hybrid

        bake_inputs = {
            "reg_ids": reg_ids,
            "T_w_from_cam": T_w_from_cam,
            "color_np": color_np,
            "depth_np": depth_np,
            "masks": masks,
            "metas": metas,
            "K": K,
            "depth_scale": depth_scale,
        }
        mesh, s5_diag = crystallize_mesh_hybrid(
            mesh=mesh,
            target_tris=target_tris,
            smooth=True,
            snap_primitives=True,
            snap_radius_mm=2.2,
            ortho_tol_deg=4.0,
            canonicalize=False,  # Align Z-up first, then canonicalize_area_weighted
            bake_inputs=bake_inputs,
            known_watertight=bool(s4_diag.get("watertight", False)),
        )
        tsdf_mode = "v3_hybrid_brep"
        is_wt_final = bool(s5_diag.get("watertight", False))
        print(
            f"   [Stage 5] Hybrid B-Rep ({s5_diag['elapsed_sec']:.2f}s): "
            f"planes={s5_diag['planes_snapped']}, cyl={s5_diag['cylinders_snapped']}, "
            f"cone={s5_diag['cones_snapped']}, sph={s5_diag['spheres_snapped']}, "
            f"bspline={s5_diag['bsplines_snapped']}, free={s5_diag['freeform_patches']} | "
            f"datums={s5_diag['datums_ortho_locked']} | seams={s5_diag['seam_verts_snapped']} | "
            f"tris={len(mesh.triangles)} | WT={is_wt_final}"
        )

        # Align Z-up using first registered Pass-1 table normal & canonicalize metric center (0,0,0)
        pass1_table_refs = [idx for idx in reg_ids if metas[idx]["pass_id"] == 1 and metas[idx]["has_table"]]
        if pass1_table_refs:
            ref_i = pass1_table_refs[0]
            n_world = T_w_from_cam[ref_i][:3, :3] @ metas[ref_i]["plane_abcd"][:3]
            n_world /= max(1e-9, float(np.linalg.norm(n_world)))
            z_target = np.array([0.0, 0.0, 1.0], dtype=np.float64)
            v_cr = np.cross(n_world, z_target)
            s_cr = float(np.linalg.norm(v_cr))
            c_dot = float(np.dot(n_world, z_target))
            if s_cr > 1e-6:
                vx = np.array([[0.0, -v_cr[2], v_cr[1]], [v_cr[2], 0.0, -v_cr[0]], [-v_cr[1], v_cr[0], 0.0]])
                R_up = np.eye(3) + vx + (vx @ vx) * ((1.0 - c_dot) / (s_cr * s_cr))
                mesh.rotate(R_up, center=(0.0, 0.0, 0.0))
            elif c_dot < -0.99:
                mesh.rotate(np.diag([1.0, -1.0, -1.0]), center=(0.0, 0.0, 0.0))

        mesh = canonicalize_area_weighted(mesh)

        verts_c = np.asarray(mesh.vertices)
        extents_mm = ((verts_c.max(axis=0) - verts_c.min(axis=0)) * 1000.0).tolist()
        os.makedirs(os.path.dirname(os.path.abspath(out_ply)), exist_ok=True)
        o3d.io.write_triangle_mesh(out_ply, mesh, write_ascii=False)

        peak_vram_mb = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0) if torch.cuda.is_available() else 0.0
        elapsed_sec = time.perf_counter() - t0
        report = {
            "ok": bool(is_wt_final),
            "quality_status": "complete" if is_wt_final else "partial",
            "quality_reasons": [] if is_wt_final else ["non_watertight_mesh"],
            "mode": tsdf_mode,
            "output_ply": os.path.abspath(out_ply),
            "num_input_keyframes": n_kf,
            "num_valid_keyframes": len(valid_ids),
            "num_registered_keyframes": len(reg_ids),
            "registration_ratio": round(float(len(reg_ids)) / float(max(1, n_kf)), 4),
            "input_passes": sorted({int(m.get("pass_id", 1)) for m in metas}),
            "passes_merged": passes_merged,
            "vertices": len(mesh.vertices),
            "triangles": len(mesh.triangles),
            "watertight": is_wt_final,
            "extents_mm": [round(float(x), 2) for x in extents_mm],
            "peak_vram_mb": round(float(peak_vram_mb), 1),
            "elapsed_sec": round(float(elapsed_sec), 2),
            "tsdf_stage_sec": round(float(time.perf_counter() - t4), 2),
            "stage3_diag": s3_diag,
            "stage4_diag": s4_diag,
            "stage5_diag": s5_diag,
        }
        rep_file = report_path or os.path.join(os.path.dirname(os.path.abspath(out_ply)), "smart_scan_report.json")
        with open(rep_file, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        print(
            f"[SmartBuilder-v3] Done in {report['elapsed_sec']:.2f}s | Peak VRAM={report['peak_vram_mb']:.1f} MB | "
            f"WT={report['watertight']} | Registered={len(reg_ids)}/{n_kf} | Size={report['extents_mm']} mm -> {out_ply}"
        )
        return report

    # Early Cuboid Gate: for clean planar cuboids (fixed-camera turns OR 2-pass tabletop orbit),
    # solve exact volumetric cuboid pose & multi-view textures before loading SuperPoint+LightGlue.
    cuboid_out = detect_and_solve_cuboid(color_np, depth_np, masks, metas, K, depth_scale)
    if cuboid_out is not None:
        mesh, cinfo = cuboid_out
        reg_indices = list(cinfo.get("registered_indices", []))
        faces_obs = list(cinfo.get("faces_observed", []))
        min_cuboid_views = max(3, int(math.ceil(0.45 * len(valid_ids))))
        if len(reg_indices) < min_cuboid_views or len(faces_obs) < 3:
            print(
                f"   [CuboidSolver] Insufficient multi-view cuboid consensus ({len(reg_indices)}/{len(valid_ids)} views, "
                f"{len(faces_obs)}/6 faces) -> falling back to Stage 2 TSDF."
            )
            cuboid_out = None
    if cuboid_out is not None:
        mesh, cinfo = cuboid_out
        verts_c = np.asarray(mesh.vertices)
        bmin = verts_c.min(axis=0)
        bmax = verts_c.max(axis=0)
        mesh.translate(-0.5 * (bmin + bmax))
        mesh.compute_vertex_normals()
        reg_indices = list(cinfo.get("registered_indices", valid_ids))
        input_passes = sorted({int(m.get("pass_id", 1)) for m in metas})
        merged_passes = sorted({int(metas[idx].get("pass_id", 1)) for idx in reg_indices})
        return _evaluate_and_finalize_quality_report(
            mode="cuboid_volumetric",
            title=f"Cuboid solved (Faces={len(cinfo['faces_observed'])}/6)",
            mesh=mesh,
            out_ply=out_ply,
            report_path=report_path,
            n_input_kf=n_kf,
            n_valid_stage1_kf=len(valid_ids),
            reg_ids=reg_indices,
            input_passes=input_passes,
            passes_merged=merged_passes,
            num_verified_edges=None,
            num_graph_components=1,
            num_mesh_components_raw=1,
            per_view_residual_mm=cinfo.get("per_view_residual_mm", {}),
            mesh_observed_coverage=cinfo.get("mesh_observed_coverage"),
            extra_fields={"faces_observed": cinfo["faces_observed"]},
            t0=t0,
            stage_sec=0.0,
            surface_observation_metrics=cinfo.get("surface_observation_metrics"),
        )

    # ── Stage 2: SuperPoint + LightGlue All-Pairs -> Unload ──
    t2 = time.perf_counter()
    pcds_obj = [
        _make_o3d_cloud(color_np[i], depth_np[i], K_o3d, depth_scale, masks[i], False, voxel=0.0022)
        if masks[i] is not None
        else None
        for i in range(n_kf)
    ]
    pair_matches, pass_scene_anchored, eval_pair, colorful_flags = _extract_and_match_stage2(
        color_np, depth_np, masks, metas, K, depth_scale, pcds_obj, device)

    lathe_rep = _try_build_axisymmetric_lathe_mesh(
        valid_ids, color_np, depth_np, masks, metas, K, depth_scale, colorful_flags,
        out_ply, n_kf, t0, report_path=report_path, eval_pair=eval_pair, raw_depth_np=raw_depth_np,
    )
    if lathe_rep is not None:
        return lathe_rep

    pcds_scene = [
        _make_o3d_cloud(color_np[i], depth_np[i], K_o3d, depth_scale, masks[i], True, voxel=0.003)
        if (masks[i] is not None and pass_scene_anchored.get(metas[i]["pass_id"], False))
        else None
        for i in range(n_kf)
    ]

    edges: List[Tuple[int, int, np.ndarray, float]] = []
    cross_pass_fallbacks: List[Tuple[int, int, np.ndarray]] = []

    # Prebuild Stage-2 projective cache upfront so ALL object-mode eval_pair edges undergo free-space validation
    geom_cache = {}
    dil_k = np.ones((9, 9), np.uint8)
    fx_k, fy_k, cx_k, cy_k = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
    for idx in valid_ids:
        if pcds_obj[idx] is None or len(pcds_obj[idx].points) < 40:
            continue
        pc_m = pcds_obj[idx].voxel_down_sample(0.0025)
        pc_m.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=0.010, max_nn=30))
        pc_m.orient_normals_towards_camera_location(np.array([0.0, 0.0, 0.0], dtype=np.float64))
        pc_c = pc_m.voxel_down_sample(0.0040)
        pc_c.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=0.014, max_nn=30))
        pc_c.orient_normals_towards_camera_location(np.array([0.0, 0.0, 0.0], dtype=np.float64))
        pts_c = np.asarray(pc_c.points)
        nrms_c = np.asarray(pc_c.normals)
        c_vol = _estimate_volumetric_center_3d(pts_c, metas[idx]["has_table"], metas[idx]["plane_abcd"])
        mask_i = (masks[idx] > 0).astype(np.uint8)
        mdil = cv2.dilate(mask_i, dil_k, iterations=1)
        dm = depth_np[idx].astype(np.float32) / float(depth_scale)
        nrm_map_i = _compute_cam_normal_map(depth_np[idx], mask_i, fx_k, fy_k, cx_k, cy_k, depth_scale)
        fpfh_c = None
        if len(pts_c) >= 40:
            try:
                fpfh_c = o3d.pipelines.registration.compute_fpfh_feature(
                    pc_c, o3d.geometry.KDTreeSearchParamHybrid(radius=0.018, max_nn=50))
            except Exception:
                fpfh_c = None
        geom_cache[idx] = (pc_c, pc_m, pts_c, nrms_c, c_vol, mdil, mask_i, dm, nrm_map_i, fpfh_c)

    for i in valid_ids:
        for j in valid_ids:
            if j <= i:
                continue
            same_pass = (metas[i]["pass_id"] == metas[j]["pass_id"])
            if same_pass:
                T_j_from_i, n_inl, rmse, used_scene = eval_pair(i, j, force_obj_only=False, min_inl=6)
                if T_j_from_i is not None:
                    ps = pcds_scene[i] if used_scene else pcds_obj[i]
                    pd = pcds_scene[j] if used_scene else pcds_obj[j]
                    T_ref, fit, icp_rmse = _refine_pair_icp(ps, pd, T_j_from_i, colorful_flags[i] or colorful_flags[j])
                    ev_obj = o3d.pipelines.registration.evaluate_registration(pcds_obj[i], pcds_obj[j], 0.008, T_ref)
                    col_ok = True
                    if colorful_flags[i] or colorful_flags[j]:
                        col_ok = (_mean_nn_color_error(pcds_obj[i], pcds_obj[j], T_ref, 0.006) <= 0.24)
                    if used_scene and col_ok:
                        col_ok = (_mean_nn_color_error(ps, pd, T_ref, 0.008) <= 0.25)
                    proj_ok = True
                    if (not used_scene) and (i in geom_cache) and (j in geom_cache):
                        _, pc_mi, _, _, _, md_i, mk_i, dm_i, nm_i, _ = geom_cache[i]
                        _, pc_mj, _, _, _, md_j, mk_j, dm_j, nm_j, _ = geom_cache[j]
                        rf_ab, cf_ab, vl_ab, _ = _projective_surface_score(
                            np.asarray(pc_mi.points), np.asarray(pc_mi.normals), T_ref,
                            md_j, mk_j, dm_j, nm_j, K, dist_thr=0.008, cos_nrm_thr=0.48)
                        rf_ba, cf_ba, vl_ba, _ = _projective_surface_score(
                            np.asarray(pc_mj.points), np.asarray(pc_mj.normals), np.linalg.inv(T_ref),
                            md_i, mk_i, dm_i, nm_i, K, dist_thr=0.008, cos_nrm_thr=0.48)
                        proj_ok = (0.5 * (rf_ab + rf_ba) >= 0.55) and (max(vl_ab, vl_ba) <= 0.038) and (0.5 * (cf_ab + cf_ba) <= 0.065)
                    if proj_ok and col_ok and fit >= 0.16 and icp_rmse <= 0.0075 and ev_obj.fitness >= 0.25 and ev_obj.inlier_rmse <= 0.0075:
                        edges.append((i, j, T_ref, float(n_inl) * fit))
            else:
                # Keep cross-pass LightGlue priors separately (sorted by inliers) for Stage 3 full-cloud merging
                T_soft, n_inl, _, _ = eval_pair(i, j, force_obj_only=True, min_inl=5)
                if T_soft is not None:
                    cross_pass_fallbacks.append((n_inl, i, j, T_soft))

    # Unified Pivot-Free Geometric 6-DoF Fallback (consecutive, skip-1 & loop-closure within each pass)
    # Handles BOTH stationary-camera manual uneven object turns/shifts AND textureless tabletop orbits!
    existing_pairs = {(min(e[0], e[1]), max(e[0], e[1])) for e in edges}
    missing_geom_pairs = []
    consec_geom_pairs = set()
    for pid in sorted({metas[i]["pass_id"] for i in valid_ids}):
        p_ids = [i for i in valid_ids if metas[i]["pass_id"] == pid]
        consec_list = list(zip(p_ids[:-1], p_ids[1:]))
        for a, b in consec_list:
            consec_geom_pairs.add((a, b))
        cand_pairs = consec_list + list(zip(p_ids[:-2], p_ids[2:]))
        if len(p_ids) >= 4:
            cand_pairs.append((p_ids[-1], p_ids[0]))
        for a, b in cand_pairs:
            if (min(a, b), max(a, b)) not in existing_pairs:
                missing_geom_pairs.append((a, b))

    for a, b in missing_geom_pairs:
        if (min(a, b), max(a, b)) in existing_pairs or a not in geom_cache or b not in geom_cache:
            continue
        is_consec = (a, b) in consec_geom_pairs
        T_geo, g_fit, g_rmse, is_ambig = _solve_geometric_pair_6dof(
            a, b, geom_cache, metas, K, colorful_flags[a] or colorful_flags[b], allow_ambiguous=is_consec)
        if T_geo is not None:
            w_geo = (5.0 if is_ambig else 28.0) * g_fit
            edges.append((a, b, T_geo, w_geo))
            existing_pairs.add((min(a, b), max(a, b)))

    print(f"   [Stage 2+Edges] {len(edges)} verified geometric edges in {time.perf_counter() - t2:.2f}s")

    # ── Stage 3: Per-Component PGO + Cross-Pass Flip Merger ──
    t3 = time.perf_counter()
    adj_set = {i: set() for i in valid_ids}
    for i, j, _, _ in edges:
        adj_set[i].add(j)
        adj_set[j].add(i)

    visited = set()
    components: List[List[int]] = []
    for i in valid_ids:
        if i in visited:
            continue
        comp = []
        q = deque([i])
        visited.add(i)
        while q:
            u = q.popleft()
            comp.append(u)
            for v in adj_set[u]:
                if v not in visited:
                    visited.add(v)
                    q.append(v)
        components.append(sorted(comp))

    # Pick largest connected component (preferring Pass 1) as base coordinate world
    components.sort(key=lambda c: (-len(c), min(metas[k]["pass_id"] for k in c)))
    comp_poses_list = [
        _solve_component_pgo(c, edges, pcds_scene, pcds_obj, pass_scene_anchored)
        for c in components
    ]

    T_w_from_cam: Dict[int, np.ndarray] = dict(comp_poses_list[0])
    base_cloud = o3d.geometry.PointCloud()
    for k in components[0]:
        pc = o3d.geometry.PointCloud(pcds_obj[k])
        pc.transform(T_w_from_cam[k])
        base_cloud += pc

    passes_merged = sorted({metas[k]["pass_id"] for k in components[0]})
    for c_idx in range(1, len(components)):
        comp = components[c_idx]
        comp_pids = {metas[k]["pass_id"] for k in comp}
        if len(comp) < 2 and len(valid_ids) > 4 and comp_pids.issubset(set(passes_merged)):
            continue
        sub_poses = comp_poses_list[c_idx]
        sub_cloud = o3d.geometry.PointCloud()
        for k in comp:
            pc = o3d.geometry.PointCloud(pcds_obj[k])
            pc.transform(sub_poses[k])
            sub_cloud += pc

        # Map top cross-pass LightGlue priors (sorted by inlier count!) + Tabletop 180-deg flip sweep
        cross_pass_fallbacks.sort(key=lambda x: -x[0])
        fb_list = []
        comp0_set = set(T_w_from_cam.keys())
        comp_set = set(comp)
        for _, fi, fj, T_j_from_i in cross_pass_fallbacks:
            if fi in comp0_set and fj in comp_set:
                fb_list.append(T_w_from_cam[fi] @ np.linalg.inv(T_j_from_i) @ np.linalg.inv(sub_poses[fj]))
            elif fj in comp0_set and fi in comp_set:
                fb_list.append(T_w_from_cam[fj] @ T_j_from_i @ np.linalg.inv(sub_poses[fi]))
            if len(fb_list) >= 8:
                break

        # Also add exact tabletop-normal 180-deg flip + 90-deg side-lay sweeps & table-height constraints
        p1_tbl = [k for k in components[0] if metas[k]["has_table"]]
        p2_tbl = [k for k in comp if metas[k]["has_table"]]
        plane1_w = None
        plane2_s = None
        if p1_tbl and p2_tbl:
            from scipy.spatial.transform import Rotation as SciR
            k1, k2 = p1_tbl[0], p2_tbl[0]
            T1, T2 = T_w_from_cam[k1], sub_poses[k2]
            abcd1 = metas[k1]["plane_abcd"]
            abcd2 = metas[k2]["plane_abcd"]
            n1 = T1[:3, :3] @ abcd1[:3]
            nn1 = max(1e-9, float(np.linalg.norm(n1)))
            n1 /= nn1
            d1_w = float(abcd1[3]) / nn1 - float(np.dot(n1, T1[:3, 3]))

            n2 = T2[:3, :3] @ abcd2[:3]
            nn2 = max(1e-9, float(np.linalg.norm(n2)))
            n2 /= nn2
            d2_s = float(abcd2[3]) / nn2 - float(np.dot(n2, T2[:3, 3]))

            pts_b_arr = np.asarray(base_cloud.points)
            pts_s_arr = np.asarray(sub_cloud.points)
            H1 = max(0.015, float(np.percentile(pts_b_arr @ n1 + d1_w, 99.5)))
            H2 = max(0.015, float(np.percentile(pts_s_arr @ n2 + d2_s, 99.5)))
            H_est = 0.5 * (H1 + H2) if abs(H1 - H2) <= 0.010 else max(H1, H2)
            plane1_w = (n1, d1_w, H1)
            plane2_s = (n2, d2_s, H2)

            # Flip so n2 aligns to -n1 (upside down on the table!)
            v_f = np.cross(n2, -n1)
            s_f = float(np.linalg.norm(v_f))
            c_f = float(np.dot(n2, -n1))
            if s_f > 1e-5:
                vx = np.array([[0, -v_f[2], v_f[1]], [v_f[2], 0, -v_f[0]], [-v_f[1], v_f[0], 0]])
                R_flip_up = np.eye(3) + vx + (vx @ vx) * ((1.0 - c_f) / (s_f * s_f))
            elif c_f < -0.99:
                perp = np.array([1.0, 0.0, 0.0]) if abs(n2[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
                axis_p = np.cross(n2, perp); axis_p /= np.linalg.norm(axis_p)
                R_flip_up = SciR.from_rotvec(np.pi * axis_p).as_matrix()
            else:
                R_flip_up = np.eye(3)

            c1_pt = 0.5 * (pts_b_arr.min(axis=0) + pts_b_arr.max(axis=0))
            c2_pt = 0.5 * (pts_s_arr.min(axis=0) + pts_s_arr.max(axis=0))
            p2_on_tbl = c2_pt - (float(np.dot(n2, c2_pt)) + d2_s) * n2
            for yaw_deg in range(0, 360, 10):
                R_yaw = SciR.from_rotvec(np.radians(yaw_deg) * n1).as_matrix()
                R_h = R_yaw @ R_flip_up
                t_lat = (c1_pt - R_h @ c2_pt)
                t_lat = t_lat - float(np.dot(n1, t_lat)) * n1
                h_cur = float(np.dot(n1, R_h @ p2_on_tbl) + d1_w)
                T_h = np.eye(4, dtype=np.float64)
                T_h[:3, :3] = R_h
                T_h[:3, 3] = t_lat + (H_est - h_cur) * n1
                fb_list.append(T_h)

            # 90-deg side-lay seeds (when pass 2 rests on a side face instead of upside down)
            u_tan = np.cross(n1, np.array([1.0, 0.0, 0.0]) if abs(n1[0]) < 0.8 else np.array([0.0, 1.0, 0.0]))
            u_tan /= max(1e-9, float(np.linalg.norm(u_tan)))
            v_tan = np.cross(n1, u_tan)
            for s_deg in range(0, 360, 45):
                target_n = math.cos(math.radians(s_deg)) * u_tan + math.sin(math.radians(s_deg)) * v_tan
                v_s = np.cross(n2, target_n)
                s_s = float(np.linalg.norm(v_s))
                c_s = float(np.dot(n2, target_n))
                if s_s > 1e-5:
                    vx_s = np.array([[0, -v_s[2], v_s[1]], [v_s[2], 0, -v_s[0]], [-v_s[1], v_s[0], 0]])
                    R_side = np.eye(3) + vx_s + (vx_s @ vx_s) * ((1.0 - c_s) / (s_s * s_s))
                else:
                    R_side = np.eye(3)
                rot_pts = pts_s_arr @ R_side.T
                min_h_s = float(np.percentile(rot_pts @ n1, 1.5))
                t_lat_s = (c1_pt - R_side @ c2_pt)
                t_lat_s = t_lat_s - float(np.dot(n1, t_lat_s)) * n1
                T_s = np.eye(4, dtype=np.float64)
                T_s[:3, :3] = R_side
                T_s[:3, 3] = t_lat_s + (0.005 - min_h_s - d1_w) * n1
                fb_list.append(T_s)

        T_base_from_sub, m_fit, m_rmse = _merge_component_by_flip_and_fpfh(
            base_cloud,
            sub_cloud,
            fb_list,
            plane1_w=plane1_w,
            plane2_s=plane2_s,
            is_cross_pass=(not comp_pids.issubset(set(passes_merged))),
        )
        if T_base_from_sub is not None:
            print(f"   [Stage 3] Merged secondary component ({len(comp)} views): fitness={m_fit:.3f}, rmse={m_rmse*1000:.2f}mm")
            for k in comp:
                T_w_from_cam[k] = T_base_from_sub @ sub_poses[k]
                pc = o3d.geometry.PointCloud(pcds_obj[k])
                pc.transform(T_w_from_cam[k])
                base_cloud += pc
                passes_merged.append(metas[k]["pass_id"])
        else:
            print(f"   [Stage 3] Skipped unaligned component ({len(comp)} views, fit={m_fit:.3f}, rmse={m_rmse*1000:.2f}mm)")

    passes_merged = sorted(set(passes_merged))
    input_passes = sorted({int(m.get("pass_id", 1)) for m in metas})
    reg_ids = sorted(T_w_from_cam.keys())
    print(f"   [Stage 3] Registered {len(reg_ids)}/{n_kf} keyframes in {time.perf_counter() - t3:.2f}s")

    if len(edges) < 1 or len(reg_ids) < 2:
        _evaluate_and_finalize_quality_report(
            mode="tsdf_failed",
            title="Pose Graph Registration Failed",
            mesh=o3d.geometry.TriangleMesh(),
            out_ply=out_ply,
            report_path=report_path,
            n_input_kf=n_kf,
            n_valid_stage1_kf=len(valid_ids),
            reg_ids=reg_ids,
            input_passes=input_passes,
            passes_merged=passes_merged,
            num_verified_edges=len(edges),
            num_graph_components=len(components),
            num_mesh_components_raw=0,
            per_view_residual_mm={},
            mesh_observed_coverage=0.0,
            extra_fields=None,
            t0=t0,
            stage_sec=0.0,
        )

    # ── Stage 4: ScalableTSDFVolume + Thin-Wall Adaptive Guard + Clean Centered Metric Mesh ──
    t4 = time.perf_counter()
    eff_voxel = float(voxel)
    eff_trunc = max(0.008, 4.5 * float(voxel))
    if len(base_cloud.points) >= 120 and base_cloud.has_normals():
        from scipy.spatial import cKDTree
        raw_pts = np.asarray(base_cloud.points, dtype=np.float64)
        raw_nrm = np.asarray(base_cloud.normals, dtype=np.float64)
        bc_stride = max(1, len(raw_pts) // 12000)
        bc_pts = raw_pts[::bc_stride]
        bc_nrm = raw_nrm[::bc_stride]
        if len(bc_pts) >= 60:
            sub_step = max(1, len(bc_pts) // 2500)
            q_pts = bc_pts[::sub_step]
            q_nrm = bc_nrm[::sub_step]
            tree_bc = cKDTree(bc_pts)
            d_k, i_k = tree_bc.query(q_pts, k=min(10, len(bc_pts)), distance_upper_bound=0.0050)
            thin_hits = 0
            for qi in range(len(q_pts)):
                for di, ni in zip(d_k[qi], i_k[qi]):
                    if 0.0006 < di <= 0.0050 and ni < len(bc_nrm) and float(np.dot(q_nrm[qi], bc_nrm[ni])) < -0.65:
                        disp = q_pts[qi] - bc_pts[ni]
                        if float(np.dot(disp, q_nrm[qi])) >= 0.45 * di:
                            thin_hits += 1
                            break
            is_open_1pass = False
            if len(passes_merged) < 2 and thin_hits < 45:
                d_far, i_far = tree_bc.query(q_pts, k=min(16, len(bc_pts)), distance_upper_bound=0.12)
                opp_far = 0
                for qi in range(len(q_pts)):
                    for di, ni in zip(d_far[qi], i_far[qi]):
                        if di > 0.012 and ni < len(bc_nrm) and float(np.dot(q_nrm[qi], bc_nrm[ni])) < -0.55:
                            opp_far += 1
                            break
                is_open_1pass = opp_far < int(0.25 * len(q_pts))
            if thin_hits >= 45 or is_open_1pass:
                eff_voxel = min(float(voxel), 0.0014)
                eff_trunc = max(0.0032, 2.4 * eff_voxel)
                reason_tw = f"{thin_hits} thin-wall pairs" if thin_hits >= 45 else "1-pass open shell"
                print(f"   [Stage 4] Thin/open geometry ({reason_tw}) -> voxel={eff_voxel*1000:.2f}mm, trunc={eff_trunc*1000:.2f}mm")

    vol = o3d.pipelines.integration.ScalableTSDFVolume(
        voxel_length=eff_voxel,
        sdf_trunc=eff_trunc,
        color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8,
    )
    if len(reg_ids) >= 3:
        trans_clouds: Dict[int, o3d.geometry.PointCloud] = {}
        for j in reg_ids:
            if pcds_obj[j] is not None and len(pcds_obj[j].points) > 0:
                pc_j = o3d.geometry.PointCloud(pcds_obj[j])
                pc_j.transform(T_w_from_cam[j])
                trans_clouds[j] = pc_j
        crit_f2m = o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=20)
        anchor_id = reg_ids[0]
        for _f2m_it in range(2):
            if len(trans_clouds) < 2:
                break
            for idx in reg_ids:
                if idx == anchor_id or pcds_obj[idx] is None or len(pcds_obj[idx].points) < 50:
                    continue
                loo_pcd = o3d.geometry.PointCloud()
                for j in reg_ids:
                    if j != idx and j in trans_clouds:
                        loo_pcd += trans_clouds[j]
                if len(loo_pcd.points) < 60:
                    continue
                loo_pcd = loo_pcd.voxel_down_sample(0.0022)
                loo_pcd.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=0.010, max_nn=30))
                T0 = T_w_from_cam[idx]
                ev_before = o3d.pipelines.registration.evaluate_registration(
                    pcds_obj[idx], loo_pcd, 0.007, T0)
                r1 = o3d.pipelines.registration.registration_icp(
                    pcds_obj[idx], loo_pcd, 0.007, T0,
                    o3d.pipelines.registration.TransformationEstimationPointToPlane(), crit_f2m)
                T_new = np.asarray(r1.transformation, dtype=np.float64)
                try:
                    r2 = o3d.pipelines.registration.registration_icp(
                        pcds_obj[idx], loo_pcd, 0.0045, T_new,
                        o3d.pipelines.registration.TransformationEstimationForColoredICP(), crit_f2m)
                    if r2.fitness >= 0.40:
                        T_new = np.asarray(r2.transformation, dtype=np.float64)
                except RuntimeError:
                    pass
                ev_after = o3d.pipelines.registration.evaluate_registration(
                    pcds_obj[idx], loo_pcd, 0.007, T_new)
                rot_cos_f2m = 0.5 * (float(np.trace(T0[:3, :3].T @ T_new[:3, :3])) - 1.0)
                improved_cross = (
                    ev_after.fitness > ev_before.fitness + 0.01
                    or (ev_after.fitness >= ev_before.fitness - 0.01 and ev_after.inlier_rmse <= ev_before.inlier_rmse + 1e-4)
                )
                if (
                    ev_after.fitness >= 0.35
                    and improved_cross
                    and np.linalg.norm(T_new[:3, 3] - T0[:3, 3]) <= 0.012
                    and rot_cos_f2m >= math.cos(math.radians(6.0))
                ):
                    T_w_from_cam[idx] = T_new
                    pc_upd = o3d.geometry.PointCloud(pcds_obj[idx])
                    pc_upd.transform(T_new)
                    trans_clouds[idx] = pc_upd

        # Drop severe cross-view LOO outliers before TSDF fusion while preserving >= 2 views
        if len(reg_ids) >= 3 and len(trans_clouds) >= 3:
            from scipy.spatial import cKDTree
            dropped_outliers: List[Tuple[int, float, float]] = []
            for idx in reg_ids:
                if idx not in trans_clouds:
                    continue
                loo_chunks = [
                    np.asarray(trans_clouds[j].points, dtype=np.float64)
                    for j in reg_ids if j != idx and j in trans_clouds and len(trans_clouds[j].points) > 0
                ]
                if not loo_chunks:
                    continue
                loo_pts = np.vstack(loo_chunks)
                src_pts = np.asarray(trans_clouds[idx].points, dtype=np.float64)
                if len(loo_pts) < 40 or len(src_pts) < 20:
                    continue
                dists_loo, _ = cKDTree(loo_pts).query(src_pts)
                med_loo_mm = float(np.median(dists_loo) * 1000.0)
                fit_loo = float(np.mean(dists_loo <= 0.012))
                if med_loo_mm > 12.0 or (fit_loo < 0.15 and med_loo_mm > 8.0):
                    dropped_outliers.append((idx, med_loo_mm, fit_loo))
            if dropped_outliers and (len(reg_ids) - len(dropped_outliers)) >= 2:
                drop_set = {item[0] for item in dropped_outliers}
                reg_ids = [idx for idx in reg_ids if idx not in drop_set]
                passes_merged = sorted({metas[k]["pass_id"] for k in reg_ids})
                drop_desc = ", ".join(f"kf{idx}(med={mm:.1f}mm,fit={ft:.2f})" for idx, mm, ft in dropped_outliers)
                print(f"   [Stage 4] Dropped {len(dropped_outliers)} outlier view(s) before TSDF fusion: {drop_desc}")

    # Gentle diffuse white-point lift across general TSDF RGB frames if scene is backlit/underexposed
    tsdf_fg_vals = []
    for idx in reg_ids:
        m_u8 = (masks[idx] > 0).astype(np.uint8)
        hsv_i = cv2.cvtColor(color_np[idx], cv2.COLOR_BGR2HSV)
        diff_px = (m_u8 > 0) & ~((hsv_i[:, :, 2] >= 238) & (hsv_i[:, :, 1] < 85))
        if np.any(diff_px):
            tsdf_fg_vals.append(color_np[idx][diff_px].max(axis=1))
    tsdf_exp_gain = 1.0
    if tsdf_fg_vals:
        p90_tsdf = float(np.percentile(np.concatenate(tsdf_fg_vals), 90)) / 255.0
        if p90_tsdf < 0.75:
            tsdf_exp_gain = float(np.clip(0.88 / max(0.38, p90_tsdf), 1.0, 1.75))

    for idx in reg_ids:
        mask_u8 = (masks[idx] > 0).astype(np.uint8)
        d_m = depth_np[idx].astype(np.float32) / float(depth_scale)
        d_m[~np.isfinite(d_m)] = 0.0
        d_m[mask_u8 == 0] = 0.0
        d_m[(d_m < 0.10) | (d_m > 1.10)] = 0.0
        rgb_f = cv2.cvtColor(color_np[idx], cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        if tsdf_exp_gain > 1.02:
            x_r = rgb_f * tsdf_exp_gain
            rgb_f = np.where(x_r <= 0.84, x_r, 1.0 - 0.16 * np.exp(-(x_r - 0.84) / 0.16))
        rgb = np.clip(rgb_f * 255.0, 0.0, 255.0).astype(np.uint8)
        rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
            o3d.geometry.Image(rgb),
            o3d.geometry.Image(d_m),
            depth_scale=1.0,
            depth_trunc=1.15,
            convert_rgb_to_intensity=False,
        )
        extrinsic = np.linalg.inv(T_w_from_cam[idx])
        vol.integrate(rgbd, K_o3d, extrinsic)

    mesh = vol.extract_triangle_mesh()
    mesh.remove_duplicated_vertices()
    mesh.remove_degenerate_triangles()
    mesh.remove_duplicated_triangles()
    mesh.remove_non_manifold_edges()
    mesh.remove_unreferenced_vertices()
    if len(mesh.triangles) == 0:
        _evaluate_and_finalize_quality_report(
            mode="tsdf_failed",
            title="TSDF Empty Mesh",
            mesh=mesh,
            out_ply=out_ply,
            report_path=report_path,
            n_input_kf=n_kf,
            n_valid_stage1_kf=len(valid_ids),
            reg_ids=reg_ids,
            input_passes=input_passes,
            passes_merged=passes_merged,
            num_verified_edges=len(edges),
            num_graph_components=len(components),
            num_mesh_components_raw=0,
            per_view_residual_mm={},
            mesh_observed_coverage=0.0,
            extra_fields=None,
            t0=t0,
            stage_sec=time.perf_counter() - t4,
        )
    _, raw_comp_counts, _ = mesh.cluster_connected_triangles()
    raw_cc_arr = np.asarray(raw_comp_counts)
    n_large_cc = int(np.count_nonzero(raw_cc_arr >= 20))
    num_mesh_components_raw = n_large_cc if n_large_cc > 0 else (1 if len(raw_cc_arr) > 0 else 0)
    mesh = _keep_main_mesh_component(mesh)
    was_watertight = bool(mesh.is_watertight())
    v_pre_smooth = np.asarray(mesh.vertices, dtype=np.float64).copy()
    tris_pre_smooth = np.asarray(mesh.triangles, dtype=np.int32)
    if _is_mechanical_planar_mesh(mesh):
        mesh = _bilateral_crease_smooth(mesh, normal_iters=4, vertex_iters=6, sigma_deg=25.0)
        tsdf_mode = "tsdf_mechanical"
    else:
        if mesh.is_edge_manifold(allow_boundary_edges=False):
            mesh = mesh.filter_smooth_taubin(number_of_iterations=4, lambda_filter=0.35, mu=-0.36)
        else:
            mesh = mesh.filter_smooth_taubin(number_of_iterations=4)
        tsdf_mode = "tsdf_freeform"
    if was_watertight and (not mesh.is_watertight()) and len(tris_pre_smooth) == len(mesh.triangles):
        for _si_round in range(4):
            si_pairs = np.asarray(mesh.get_self_intersecting_triangles())
            if len(si_pairs) == 0:
                break
            bad_t = np.unique(si_pairs.ravel())
            bad_v = np.unique(tris_pre_smooth[bad_t].ravel())
            touch_t = np.any(np.isin(tris_pre_smooth, bad_v), axis=1)
            ring_v = np.unique(tris_pre_smooth[touch_t].ravel())
            v_cur = np.asarray(mesh.vertices, dtype=np.float64).copy()
            v_cur[ring_v] = v_pre_smooth[ring_v]
            mesh.vertices = o3d.utility.Vector3dVector(v_cur)
            if mesh.is_watertight():
                break
        if not mesh.is_watertight():
            mesh.vertices = o3d.utility.Vector3dVector(v_pre_smooth)
    if (
        (not mesh.is_watertight())
        and mesh.is_edge_manifold(allow_boundary_edges=False)
        and mesh.is_vertex_manifold()
    ):
        tris_cur = np.asarray(mesh.triangles, dtype=np.int32)
        for _si_relax in range(4):
            si_pairs = np.asarray(mesh.get_self_intersecting_triangles())
            if len(si_pairs) == 0 or len(si_pairs) > 250:
                break
            bad_v = np.unique(tris_cur[np.unique(si_pairs.ravel())].ravel())
            ring_v = np.unique(tris_cur[np.any(np.isin(tris_cur, bad_v), axis=1)].ravel())
            m_rel = mesh.filter_smooth_simple(number_of_iterations=1)
            v_cur = np.asarray(mesh.vertices, dtype=np.float64).copy()
            v_cur[ring_v] = np.asarray(m_rel.vertices, dtype=np.float64)[ring_v]
            mesh.vertices = o3d.utility.Vector3dVector(v_cur)
            if mesh.is_watertight():
                break
    mesh.compute_vertex_normals()

    # Evaluate exact BVH point-to-triangle depth residual & occlusion-aware surface coverage in world frame before Z-up alignment
    tsdf_views = []
    for idx in reg_ids:
        if masks[idx] is None:
            continue
        T_wc = T_w_from_cam[idx]
        T_cw = np.linalg.inv(T_wc)
        pts_w = None
        if pcds_obj[idx] is not None and len(pcds_obj[idx].points) > 0:
            pts_l = np.asarray(pcds_obj[idx].points, dtype=np.float64)
            pts_w = pts_l @ T_wc[:3, :3].T + T_wc[:3, 3]
        tsdf_views.append({
            "idx": int(idx),
            "T_cam_from_mesh": T_cw,
            "depth_m": depth_np[idx].astype(np.float32) / float(depth_scale),
            "mask_u8": (masks[idx] > 0).astype(np.uint8),
            "pts_mesh": pts_w,
        })
    surf_metrics = _evaluate_mesh_surface_observations(mesh, tsdf_views, K)
    per_view_res_mm = surf_metrics["per_view_residual_mm"]
    mesh_obs_cov = surf_metrics["observed_surface_ratio"]

    # Align Z-up using first registered Pass-1 table normal (if present), then center at exact 3D OBB center
    pass1_table_refs = [idx for idx in reg_ids if metas[idx]["pass_id"] == 1 and metas[idx]["has_table"]]
    if pass1_table_refs:
        ref_i = pass1_table_refs[0]
        n_cam = metas[ref_i]["plane_abcd"][:3]
        n_world = T_w_from_cam[ref_i][:3, :3] @ n_cam
        n_world /= max(1e-9, float(np.linalg.norm(n_world)))
        z_target = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        v_cr = np.cross(n_world, z_target)
        s_cr = float(np.linalg.norm(v_cr))
        c_dot = float(np.dot(n_world, z_target))
        if s_cr > 1e-6:
            vx = np.array([
                [0.0, -v_cr[2], v_cr[1]],
                [v_cr[2], 0.0, -v_cr[0]],
                [-v_cr[1], v_cr[0], 0.0],
            ])
            R_up = np.eye(3) + vx + (vx @ vx) * ((1.0 - c_dot) / (s_cr * s_cr))
            mesh.rotate(R_up, center=(0.0, 0.0, 0.0))
        elif c_dot < -0.99:
            mesh.rotate(np.diag([1.0, -1.0, -1.0]), center=(0.0, 0.0, 0.0))

    # Align principal horizontal axes: 4-fold normal clustering (+ small polish) for mechanical, 2D max-caliper for freeform
    verts_pre = np.asarray(mesh.vertices)
    if len(verts_pre) >= 20:
        from scipy.spatial.transform import Rotation as SciR
        if tsdf_mode == "tsdf_mechanical":
            mesh.compute_vertex_normals()
            vn_pre = np.asarray(mesh.vertex_normals)
            horiz = np.hypot(vn_pre[:, 0], vn_pre[:, 1]) > 0.72
            ang_rad = 0.0
            if int(np.count_nonzero(horiz)) >= 100:
                th = np.arctan2(vn_pre[horiz, 1], vn_pre[horiz, 0])
                c4 = float(np.mean(np.cos(4.0 * th)))
                s4 = float(np.mean(np.sin(4.0 * th)))
                if math.hypot(c4, s4) >= 0.22:
                    ang_rad = 0.25 * math.atan2(s4, c4)
            if abs(ang_rad) > 1e-6:
                R_z1 = SciR.from_rotvec((-ang_rad) * np.array([0.0, 0.0, 1.0])).as_matrix()
                mesh.rotate(R_z1, center=(0.0, 0.0, 0.0))
            rect = cv2.minAreaRect((np.asarray(mesh.vertices)[:, :2] * 1000.0).astype(np.float32))
            ang_deg = float(rect[2])
            if ang_deg > 45.0:
                ang_deg -= 90.0
            elif ang_deg < -45.0:
                ang_deg += 90.0
            if abs(ang_deg) <= 6.0 or abs(ang_rad) <= 1e-6:
                R_z2 = SciR.from_rotvec((-math.radians(ang_deg)) * np.array([0.0, 0.0, 1.0])).as_matrix()
                mesh.rotate(R_z2, center=(0.0, 0.0, 0.0))
        else:
            hull_pts = cv2.convexHull((verts_pre[:, :2] * 1000.0).astype(np.float32)).reshape(-1, 2)
            degs = np.linspace(0.0, 180.0, 360, endpoint=False)
            rads = np.radians(degs)
            proj = hull_pts @ np.vstack([np.cos(rads), np.sin(rads)])
            best_deg = float(degs[int(np.argmax(proj.max(axis=0) - proj.min(axis=0)))])
            R_z = SciR.from_rotvec((-math.radians(best_deg)) * np.array([0.0, 0.0, 1.0])).as_matrix()
            mesh.rotate(R_z, center=(0.0, 0.0, 0.0))

    verts = np.asarray(mesh.vertices)
    bmin = verts.min(axis=0)
    bmax = verts.max(axis=0)
    center = 0.5 * (bmin + bmax)
    mesh.translate(-center)
    mesh.compute_vertex_normals()

    return _evaluate_and_finalize_quality_report(
        mode=tsdf_mode,
        title=f"TSDF ({tsdf_mode})",
        mesh=mesh,
        out_ply=out_ply,
        report_path=report_path,
        n_input_kf=n_kf,
        n_valid_stage1_kf=len(valid_ids),
        reg_ids=reg_ids,
        input_passes=input_passes,
        passes_merged=passes_merged,
        num_verified_edges=len(edges),
        num_graph_components=len(components),
        num_mesh_components_raw=num_mesh_components_raw,
        per_view_residual_mm=per_view_res_mm,
        mesh_observed_coverage=mesh_obs_cov,
        extra_fields=None,
        t0=t0,
        stage_sec=time.perf_counter() - t4,
        surface_observation_metrics=surf_metrics,
    )


def main():
    parser = argparse.ArgumentParser(description="Zero-Click Multi-Pass Smart 3D Object Reconstructor")
    parser.add_argument("session_dir", help="Smart scan session dir or recorded RGB-D dir")
    parser.add_argument("-o", "--output", required=True, help="Output .ply path")
    parser.add_argument("--voxel", type=float, default=0.0018, help="TSDF voxel size in meters")
    parser.add_argument("--max-keyframes", type=int, default=30, help="Maximum keyframes to fuse")
    parser.add_argument("--report", default=None, help="Optional output JSON report path")
    parser.add_argument("--pipeline-version", choices=["v3", "v2"], default="v2",
                        help="Pipeline generation. 'v2' (default) uses dedicated cuboid/revolve builders and is "
                             "~1 mm Chamfer vs reference CAD; 'v3' is experimental and currently regresses "
                             "(see tools/eval_recon_vs_cad.py).")
    parser.add_argument("--target-tris", type=int, default=8000,
                        help="Target triangle budget for Stage-5 Hybrid B-Rep CAD decimation")
    parser.add_argument("--allow-default-intrinsics", action="store_true", default=False,
                        help="Explicitly allow uncalibrated fallback D435 intrinsics when intrinsics.json is absent")
    parser.add_argument("--require-complete", action="store_true", default=False,
                        help="Exit non-zero (code 3) if reconstruction quality_status is 'partial' instead of 'complete'")
    args = parser.parse_args()

    rep = build_smart_multiview_mesh(
        session_dir=args.session_dir,
        out_ply=args.output,
        voxel=args.voxel,
        max_keyframes=args.max_keyframes,
        report_path=args.report,
        pipeline_version=args.pipeline_version,
        target_tris=args.target_tris,
        allow_default_intrinsics=args.allow_default_intrinsics,
    )
    if args.require_complete and rep.get("quality_status") != "complete":
        print(
            f"[SmartBuilder] Reconstruction did not reach 'complete' status: "
            f"{rep.get('quality_status')} ({rep.get('quality_reasons')})",
            file=sys.stderr,
        )
        sys.exit(3)


if __name__ == "__main__":
    main()
