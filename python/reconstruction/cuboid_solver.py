# -*- coding: utf-8 -*-
"""Cuboid Volumetric Triad & 24-State Face-Color Solver + Multi-View Texture Baker.

Designed for fixed-camera / in-hand multi-angle scans of rectangular/cubic objects
(such as Rubik's cubes) where smooth/identical 3x3 grooves defeat keypoint matchers:
  1. Detects planar cuboid geometry per frame via RANSAC + 2D minAreaRect fill check.
  2. Estimates true box dimensions (L1, L2, L3) and offsets inward along face normals
     to find the true interior 3D volumetric center per frame (never flat-surface drift).
  3. Extracts circular HSV + CIE Lab face descriptors via 2D polygon re-projection inside
     clean SAM2 object masks (catching even grazing 15-deg top/side faces).
  4. Solves global 24-state SO(3)_cube pose alignment across all frames without color aliasing.
  5. Builds a watertight beveled cuboid mesh centered at (0,0,0) and bakes crisp multi-view RGB.
"""

from itertools import permutations, product
import math
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import open3d as o3d


def _build_proper_rotations_24() -> List[np.ndarray]:
    rots = []
    for perm in permutations((0, 1, 2)):
        for sx, sy, sz in product((-1.0, 1.0), repeat=3):
            M = np.zeros((3, 3), dtype=np.float64)
            M[0, perm[0]] = sx
            M[1, perm[1]] = sy
            M[2, perm[2]] = sz
            if np.linalg.det(M) > 0.5:
                rots.append(M)
    return rots


PROPER_ROTATIONS_24 = _build_proper_rotations_24()
LOCAL_FACE_NORMALS = np.array([
    [ 1.0,  0.0,  0.0],  # 0: +X (dominant front plane u1)
    [-1.0,  0.0,  0.0],  # 1: -X
    [ 0.0,  1.0,  0.0],  # 2: +Y (top/vertical u2)
    [ 0.0, -1.0,  0.0],  # 3: -Y
    [ 0.0,  0.0,  1.0],  # 4: +Z (side u3)
    [ 0.0,  0.0, -1.0],  # 5: -Z
], dtype=np.float64)


def _normal_to_face_id(n: np.ndarray) -> int:
    ax = int(np.argmax(np.abs(n)))
    return ax * 2 + (0 if n[ax] >= 0.0 else 1)


def _face_color_distance_and_dh(f1: dict, f2: dict) -> Tuple[float, float, float]:
    """Return (normalized distance, circular hue delta in deg, rgb-chroma diff) between two face descriptors."""
    n1 = bool(f1.get("is_white", False) or f1.get("is_neutral", False))
    n2 = bool(f2.get("is_white", False) or f2.get("is_neutral", False))
    d_lab = float(np.linalg.norm(f1["lab"] - f2["lab"])) / 28.0
    c1 = f1.get("rgb_chroma", f1["rgb_med"] / max(0.08, float(np.max(f1["rgb_med"]))))
    c2 = f2.get("rgb_chroma", f2["rgb_med"] / max(0.08, float(np.max(f2["rgb_med"]))))
    d_chroma = float(np.linalg.norm(c1 - c2))

    if f1.get("is_white", False) and f2.get("is_white", False):
        return 0.05, 0.0, 0.0
    if n1 != n2:
        # Compare muted/cardboard vs saturated face gently via Lab + chroma
        if f1.get("is_white", False) != f2.get("is_white", False) and not (f1.get("is_neutral", False) or f2.get("is_neutral", False)):
            return 3.0, 180.0, 1.5
        return max(0.85, 0.55 * d_lab + 0.45 * (d_chroma / 0.22)), 90.0, d_chroma
    if n1 and n2:
        return 0.65 * d_lab + 0.35 * (d_chroma / 0.22), 0.0, d_chroma

    h1, h2 = float(f1["hue_deg"]), float(f2["hue_deg"])
    dh = abs(h1 - h2)
    dh = min(dh, 360.0 - dh)
    d_norm = 0.45 * (dh / 12.0) + 0.40 * (d_chroma / 0.16) + 0.15 * (d_lab * 28.0 / 34.0)
    return d_norm, dh, d_chroma


def _face_color_distance(f1: dict, f2: dict) -> float:
    """Distance between two face color descriptors; < 0.75 = same color, > 1.0 = different face."""
    return _face_color_distance_and_dh(f1, f2)[0]


def _orthonormal_basis_from_normal(u1: np.ndarray, hint_up: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    e1 = hint_up - np.dot(hint_up, u1) * u1
    if np.linalg.norm(e1) < 1e-4:
        alt = np.array([1.0, 0.0, 0.0]) if abs(u1[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
        e1 = alt - np.dot(alt, u1) * u1
    e1 /= max(1e-9, float(np.linalg.norm(e1)))
    e2 = np.cross(u1, e1)
    e2 /= max(1e-9, float(np.linalg.norm(e2)))
    return e1, e2


def _analyze_frame_cuboid(
    color_bgr: np.ndarray,
    depth_mm: np.ndarray,
    mask: np.ndarray,
    has_table: bool,
    n_table: np.ndarray,
    hand_ratio: float,
    K: np.ndarray,
    depth_scale: float,
) -> Optional[dict]:
    if mask is None:
        return None
    h_img, w_img = depth_mm.shape
    fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
    ys, xs = np.nonzero((mask > 0) & (depth_mm > 120) & (depth_mm < 780))
    if len(xs) < 600:
        return None

    zs = depth_mm[ys, xs].astype(np.float64) / float(depth_scale)
    X = (xs.astype(np.float64) - cx) * zs / fx
    Y = (ys.astype(np.float64) - cy) * zs / fy
    P = np.stack([X, Y, zs], axis=1)

    if len(P) > 6500:
        step = len(P) // 6500
        P_sub = P[::step]
    else:
        P_sub = P

    pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(P_sub))
    pl1, inl1 = pcd.segment_plane(distance_threshold=0.004, ransac_n=3, num_iterations=240)
    if len(inl1) < max(180, int(0.30 * len(P_sub))):
        return None

    n1 = np.array(pl1[:3], dtype=np.float64)
    n1 /= max(1e-9, float(np.linalg.norm(n1)))
    p_mean = P_sub.mean(axis=0)
    if np.dot(n1, p_mean) > 0.0:
        n1 = -n1
    d1 = -float(np.dot(n1, P_sub[inl1].mean(axis=0)))

    dist1 = np.abs(P_sub @ n1 + d1)
    inl1_full = dist1 < 0.0045
    rem_idx = np.nonzero(~inl1_full)[0]
    n2_plane = None
    inl2_cnt = 0
    inl3_cnt = 0
    if len(rem_idx) >= 180:
        pcd_rem = pcd.select_by_index(rem_idx.tolist())
        pl2, inl2 = pcd_rem.segment_plane(distance_threshold=0.004, ransac_n=3, num_iterations=200)
        n2_cand = np.array(pl2[:3], dtype=np.float64)
        n2_cand /= max(1e-9, float(np.linalg.norm(n2_cand)))
        if abs(float(np.dot(n1, n2_cand))) < 0.32 and len(inl2) >= 120:
            if np.dot(n2_cand, P_sub[rem_idx[inl2]].mean(axis=0)) > 0.0:
                n2_cand = -n2_cand
            n2_plane = n2_cand
            inl2_cnt = len(inl2)
            # Also count a 3rd mutually orthogonal face visible on oblique corner views of a cuboid
            d2 = -float(np.dot(n2_plane, P_sub[rem_idx[inl2]].mean(axis=0)))
            inl2_full = (~inl1_full) & (np.abs(P_sub @ n2_plane + d2) < 0.0045)
            rem3_idx = np.nonzero(~(inl1_full | inl2_full))[0]
            if len(rem3_idx) >= 100:
                pcd_rem3 = pcd.select_by_index(rem3_idx.tolist())
                pl3, inl3 = pcd_rem3.segment_plane(distance_threshold=0.004, ransac_n=3, num_iterations=160)
                n3_cand = np.array(pl3[:3], dtype=np.float64)
                n3_cand /= max(1e-9, float(np.linalg.norm(n3_cand)))
                if (abs(float(np.dot(n1, n3_cand))) < 0.32 and
                        abs(float(np.dot(n2_plane, n3_cand))) < 0.32 and
                        len(inl3) >= 80):
                    inl3_cnt = len(inl3)

    plane_inlier_ratio = float(np.count_nonzero(inl1_full) + inl2_cnt + inl3_cnt) / float(len(P_sub))

    # Project front-plane points onto perpendicular basis to measure 2D rectangularity & snap box edges
    hint_up = n_table if (has_table and abs(float(np.dot(n_table, n1))) < 0.55) else np.array([0.0, -1.0, 0.0])
    e1, e2 = _orthonormal_basis_from_normal(n1, hint_up)
    P_f1 = P_sub[inl1_full]
    uv_mm = np.column_stack([P_f1 @ e1, P_f1 @ e2]) * 1000.0
    if len(uv_mm) < 60:
        return None

    rect = cv2.minAreaRect(uv_mm.astype(np.float32))
    rw, rh = float(rect[1][0]), float(rect[1][1])
    if rw < 15.0 or rh < 15.0:
        return None

    # Grid fill check inside minAreaRect distinguishes crisp rectangles from curved surfaces
    box_2d = cv2.boxPoints(rect)
    M_aff = cv2.getPerspectiveTransform(
        box_2d.astype(np.float32),
        np.array([[0, 0], [15, 0], [15, 15], [0, 15]], dtype=np.float32),
    )
    uv_norm = cv2.perspectiveTransform(uv_mm.reshape(-1, 1, 2).astype(np.float32), M_aff).reshape(-1, 2)
    gx = np.clip(np.floor(uv_norm[:, 0]).astype(int), 0, 15)
    gy = np.clip(np.floor(uv_norm[:, 1]).astype(int), 0, 15)
    grid_occ = np.zeros((16, 16), dtype=bool)
    grid_occ[gy, gx] = True
    rect_fill = float(np.mean(grid_occ))

    # Build exact edge-aligned triad (u1 = front normal toward cam, u2 = edge closest to hint_up)
    ang = math.radians(float(rect[2]))
    c_a, s_a = math.cos(ang), math.sin(ang)
    cand_ax = [
        c_a * e1 + s_a * e2,
        -(c_a * e1 + s_a * e2),
        -s_a * e1 + c_a * e2,
        -(-s_a * e1 + c_a * e2),
    ]
    if n2_plane is not None:
        n2_proj = n2_plane - np.dot(n2_plane, n1) * n1
        n2_proj /= max(1e-9, float(np.linalg.norm(n2_proj)))
        u2 = max(cand_ax, key=lambda v: float(np.dot(v, n2_proj)))
        # Ensure consistent upward sign when possible
        if float(np.dot(u2, hint_up)) < -0.25 and abs(float(np.dot(u2, hint_up))) > 0.7:
            pass
    else:
        u2 = max(cand_ax, key=lambda v: float(np.dot(v, hint_up)))
    u2 = u2 - np.dot(u2, n1) * n1
    u2 /= max(1e-9, float(np.linalg.norm(u2)))
    u3 = np.cross(n1, u2)
    u3 /= max(1e-9, float(np.linalg.norm(u3)))
    u2 = np.cross(u3, n1)
    R_tri = np.column_stack([n1, u2, u3])

    Q = P @ R_tri
    Q1 = P_f1 @ R_tri
    q_lo = np.percentile(Q, 1.8, axis=0)
    q_hi = np.percentile(Q, 98.2, axis=0)
    f1_lo = np.percentile(Q1, 1.5, axis=0)
    f1_hi = np.percentile(Q1, 98.5, axis=0)
    q1_front = float(np.percentile(Q1[:, 0], 92))

    span_u2 = float(f1_hi[1] - f1_lo[1]) / 0.97
    span_u3 = float(f1_hi[2] - f1_lo[2]) / 0.97
    if has_table and abs(float(np.dot(u2, n_table))) > 0.75:
        span_u2 += 0.0052
        f1_lo[1] -= 0.0052 if float(np.dot(u2, n_table)) > 0.0 else 0.0
        f1_hi[1] += 0.0052 if float(np.dot(u2, n_table)) < 0.0 else 0.0

    if max(span_u2, span_u3) > 0.35 or span_u2 / max(1e-6, span_u3) > 3.5 or span_u3 / max(1e-6, span_u2) > 3.5:
        return None

    span_u1_ortho = 0.0
    if n2_plane is not None and inl2_cnt >= 140:
        # Recover exact depth thickness from second orthogonal plane inliers only (no edge noise)
        inl2_pts = P_sub[rem_idx[inl2]]
        Q2 = inl2_pts @ R_tri
        span_u1_ortho = max(0.0, (q1_front - float(np.percentile(Q2[:, 0], 5))) / 0.95)

    spans = np.array([span_u1_ortho, span_u2, span_u3], dtype=np.float64)

    return {
        "P": P,
        "Q": Q,
        "R_tri": R_tri,
        "q_lo": q_lo,
        "q_hi": q_hi,
        "f1_lo": f1_lo,
        "f1_hi": f1_hi,
        "q1_front": q1_front,
        "spans": spans,
        "plane_inlier_ratio": plane_inlier_ratio,
        "rect_fill": rect_fill,
        "hand_ratio": float(hand_ratio),
        "p_mean": P.mean(axis=0),
    }


def _describe_patch_color(
    bgr_px: np.ndarray,
    hsv_px: np.ndarray,
    lab_px: np.ndarray,
    cos_view: float = 1.0,
) -> Optional[dict]:
    valid_v = hsv_px[:, 2] >= 46
    if int(np.count_nonzero(valid_v)) < 35:
        return None
    groove_frac = float(np.mean(hsv_px[:, 2] < 65))
    hsv_b = hsv_px[valid_v]
    lab_b = lab_px[valid_v]
    bgr_b = bgr_px[valid_v]

    # Specular window glare: very bright & washed-out low saturation
    glare = (hsv_b[:, 2] >= 232) & (hsv_b[:, 1] < 95)
    glare_frac = float(np.mean(glare))

    if cos_view < 0.52:
        # Grazing faces catch ceiling/window reflections easily -> strip glare pixels before classifying
        keep = ~glare
        if int(np.count_nonzero(keep)) < 35:
            return None
        hsv_b, lab_b, bgr_b = hsv_b[keep], lab_b[keep], bgr_b[keep]
    elif float(np.percentile(hsv_b[:, 1], 80)) >= 75.0:
        # Saturated chromatic face with local glare spots -> strip glare highlights
        keep = ~glare
        if int(np.count_nonzero(keep)) >= 35:
            hsv_b, lab_b, bgr_b = hsv_b[keep], lab_b[keep], bgr_b[keep]

    white_mask = (hsv_b[:, 1] < 65) & (hsv_b[:, 2] >= 85)
    color_mask = (hsv_b[:, 1] >= 108) & (hsv_b[:, 2] >= 50) & ~((hsv_b[:, 2] >= 238) & (hsv_b[:, 1] < 140))
    n_w = int(np.count_nonzero(white_mask))
    n_c = int(np.count_nonzero(color_mask))

    allow_white = (n_w >= 40 and n_w >= 1.2 * n_c) if cos_view >= 0.50 else (n_w >= 45 and n_w >= 1.2 * n_c and glare_frac < 0.22 and n_c < 12)
    if allow_white:
        raw_rgb = np.median(bgr_b[white_mask][:, ::-1], axis=0).astype(np.float64) / 255.0
        rgb_med = np.clip(raw_rgb * (0.90 / max(0.35, float(np.max(raw_rgb)))), 0.0, 0.96)
        return {
            "is_white": True,
            "is_neutral": False,
            "hue_deg": 0.0,
            "lab": np.median(lab_b[white_mask], axis=0).astype(np.float64),
            "rgb_med": rgb_med,
            "rgb_chroma": np.array([1.0, 1.0, 1.0], dtype=np.float64),
            "groove_frac": groove_frac,
            "px": n_w,
        }
    if n_c >= 30:
        hc = hsv_b[color_mask, 0].astype(np.float64) * 2.0  # 0..360 deg
        sc = hsv_b[color_mask, 1].astype(np.float64)
        rad = np.radians(hc)
        hue_deg = math.degrees(math.atan2(float(np.sum(sc * np.sin(rad))), float(np.sum(sc * np.cos(rad))))) % 360.0
        raw_rgb = np.percentile(bgr_b[color_mask][:, ::-1], 70, axis=0).astype(np.float64) / 255.0
        rgb_med = np.clip(raw_rgb, 0.0, 0.96)
        rgb_chroma = rgb_med / max(0.08, float(np.max(rgb_med)))
        return {
            "is_white": False,
            "is_neutral": False,
            "hue_deg": hue_deg,
            "lab": np.median(lab_b[color_mask], axis=0).astype(np.float64),
            "rgb_med": rgb_med,
            "rgb_chroma": rgb_chroma,
            "groove_frac": groove_frac,
            "px": n_c,
        }

    # Neutral / muted / cardboard / dark-gray / black box fallback (fills 65<=S<108 & low-V blindspot)
    all_valid = hsv_px[:, 2] >= 18
    if int(np.count_nonzero(all_valid)) < 35:
        return None
    bgr_n = bgr_px[all_valid]
    lab_n = lab_px[all_valid]
    hsv_n = hsv_px[all_valid]
    non_glare = ~((hsv_n[:, 2] >= 235) & (hsv_n[:, 1] < 85))
    if int(np.count_nonzero(non_glare)) >= 30:
        bgr_n, lab_n = bgr_n[non_glare], lab_n[non_glare]
    raw_rgb = np.median(bgr_n[:, ::-1], axis=0).astype(np.float64) / 255.0
    rgb_med = np.clip(raw_rgb, 0.02, 0.96)
    rgb_chroma = rgb_med / max(0.08, float(np.max(rgb_med)))
    return {
        "is_white": False,
        "is_neutral": True,
        "hue_deg": 0.0,
        "lab": np.median(lab_n, axis=0).astype(np.float64),
        "rgb_med": rgb_med,
        "rgb_chroma": rgb_chroma,
        "groove_frac": groove_frac,
        "px": int(len(bgr_n)),
    }


def _extract_visible_faces_colors(
    color_bgr: np.ndarray,
    mask: np.ndarray,
    R_tri: np.ndarray,
    c_vol: np.ndarray,
    extents: np.ndarray,
    K: np.ndarray,
) -> Dict[int, dict]:
    """Project each visible cuboid face inner quad onto SAM2 mask to extract clean sticker color."""
    h, w = color_bgr.shape[:2]
    fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
    mask_er = cv2.erode((mask > 0).astype(np.uint8), np.ones((3, 3), np.uint8), iterations=1)
    if np.count_nonzero(mask_er) < 250:
        mask_er = (mask > 0).astype(np.uint8)

    hsv_img = cv2.cvtColor(color_bgr, cv2.COLOR_BGR2HSV)
    lab_img = cv2.cvtColor(color_bgr, cv2.COLOR_BGR2Lab)
    hx, hy, hz = 0.5 * float(extents[0]), 0.5 * float(extents[1]), 0.5 * float(extents[2])

    v_to_cam = -c_vol / max(1e-9, float(np.linalg.norm(c_vol)))
    out_faces: Dict[int, dict] = {}
    for fid in range(6):
        n_cam = R_tri @ LOCAL_FACE_NORMALS[fid]
        cos_v = float(np.dot(n_cam, v_to_cam))
        if cos_v < 0.20:
            continue
        sh = 0.78 if cos_v >= 0.50 else 0.68
        if fid == 0:
            q_loc = np.array([[ hx, -hy*sh, -hz*sh], [ hx,  hy*sh, -hz*sh], [ hx,  hy*sh,  hz*sh], [ hx, -hy*sh,  hz*sh]])
        elif fid == 1:
            q_loc = np.array([[-hx, -hy*sh, -hz*sh], [-hx, -hy*sh,  hz*sh], [-hx,  hy*sh,  hz*sh], [-hx,  hy*sh, -hz*sh]])
        elif fid == 2:
            q_loc = np.array([[-hx*sh,  hy, -hz*sh], [-hx*sh,  hy,  hz*sh], [ hx*sh,  hy,  hz*sh], [ hx*sh,  hy, -hz*sh]])
        elif fid == 3:
            q_loc = np.array([[-hx*sh, -hy, -hz*sh], [ hx*sh, -hy, -hz*sh], [ hx*sh, -hy,  hz*sh], [-hx*sh, -hy,  hz*sh]])
        elif fid == 4:
            q_loc = np.array([[-hx*sh, -hy*sh,  hz], [ hx*sh, -hy*sh,  hz], [ hx*sh,  hy*sh,  hz], [-hx*sh,  hy*sh,  hz]])
        else:
            q_loc = np.array([[-hx*sh, -hy*sh, -hz], [-hx*sh,  hy*sh, -hz], [ hx*sh,  hy*sh, -hz], [ hx*sh, -hy*sh, -hz]])

        q_cam = (q_loc @ R_tri.T) + c_vol
        if np.any(q_cam[:, 2] <= 0.08):
            continue
        pts2d = np.column_stack([q_cam[:, 0] * fx / q_cam[:, 2] + cx, q_cam[:, 1] * fy / q_cam[:, 2] + cy])
        poly = np.round(pts2d).astype(np.int32)
        fmask = np.zeros((h, w), dtype=np.uint8)
        cv2.fillConvexPoly(fmask, poly, 255)
        fmask &= mask_er
        ys, xs = np.nonzero(fmask > 0)
        if len(xs) < 35:
            continue
        desc = _describe_patch_color(color_bgr[ys, xs], hsv_img[ys, xs], lab_img[ys, xs], cos_view=cos_v)
        if desc is None:
            continue
        desc["cos_view"] = cos_v
        desc["weight"] = float(desc["px"]) * (cos_v ** 3.0)
        out_faces[fid] = desc
    return out_faces


def _build_beveled_cuboid_mesh(extents: np.ndarray, grid_n: int = 64, bevel_ratio: float = 0.028) -> Tuple[o3d.geometry.TriangleMesh, np.ndarray]:
    """Create watertight beveled box mesh centered at (0,0,0) and return (mesh, per_vertex_face_id)."""
    hx, hy, hz = 0.5 * float(extents[0]), 0.5 * float(extents[1]), 0.5 * float(extents[2])
    r = bevel_ratio * min(hx, hy, hz)

    # Generate superellipsoid-like smooth chamfered grid over [-1, 1]^3 with clean 6-face UV grids
    us = np.linspace(-1.0, 1.0, grid_n)
    vs = np.linspace(-1.0, 1.0, grid_n)
    uu, vv = np.meshgrid(us, vs)

    verts_list, tris_list, fids_list = [], [], []
    # Map (face_id, u, v) -> 3D position + bevel chamfer near edges
    face_axes = [
        (0, np.array([ 1, 0, 0]), np.array([0, 0, -1]), np.array([0, 1, 0])),
        (1, np.array([-1, 0, 0]), np.array([0, 0,  1]), np.array([0, 1, 0])),
        (2, np.array([ 0, 1, 0]), np.array([1, 0,  0]), np.array([0, 0, -1])),
        (3, np.array([ 0,-1, 0]), np.array([1, 0,  0]), np.array([0, 0,  1])),
        (4, np.array([ 0, 0, 1]), np.array([1, 0,  0]), np.array([0, 1, 0])),
        (5, np.array([ 0, 0,-1]), np.array([-1, 0, 0]), np.array([0, 1, 0])),
    ]
    half_vec = np.array([hx, hy, hz], dtype=np.float64)
    offset = 0
    for fid, n_ax, t_ax, b_ax in face_axes:
        P_face = (
            n_ax[None, None, :]
            + uu[:, :, None] * t_ax[None, None, :]
            + vv[:, :, None] * b_ax[None, None, :]
        )
        # Bevel pull-in near corners/edges of unit cube
        excess = np.maximum(0.0, np.abs(P_face) - (1.0 - r / np.maximum(1e-6, half_vec)))
        norm_ex = np.linalg.norm(excess, axis=2, keepdims=True)
        # Clamp corners smoothly inside rounded box
        inner_core = np.clip(P_face, -(half_vec - r) / np.maximum(1e-6, half_vec), (half_vec - r) / np.maximum(1e-6, half_vec))
        diff = (P_face - inner_core) * half_vec[None, None, :]
        dnorm = np.linalg.norm(diff, axis=2, keepdims=True)
        over = dnorm > r
        pts = P_face * half_vec[None, None, :]
        clamped = inner_core * half_vec[None, None, :] + diff * (r / np.maximum(1e-9, dnorm))
        pts = np.where(over, clamped, pts).reshape(-1, 3)

        verts_list.append(pts)
        fids_list.append(np.full(len(pts), fid, dtype=np.int32))
        for r_i in range(grid_n - 1):
            for c_i in range(grid_n - 1):
                i0 = offset + r_i * grid_n + c_i
                i1 = i0 + 1
                i2 = i0 + grid_n
                i3 = i2 + 1
                tris_list.append([i0, i1, i3])
                tris_list.append([i0, i3, i2])
        offset += len(pts)

    mesh = o3d.geometry.TriangleMesh(
        o3d.utility.Vector3dVector(np.vstack(verts_list)),
        o3d.utility.Vector3iVector(np.asarray(tris_list, dtype=np.int32)),
    )
    mesh.merge_close_vertices(1e-6)
    mesh.compute_vertex_normals()
    # Map merged vertices back to nearest dominant face id via vertex normals
    v_norms = np.asarray(mesh.vertex_normals)
    vert_fids = np.array([_normal_to_face_id(vn) for vn in v_norms], dtype=np.int32)
    return mesh, vert_fids


def _bake_multiview_colors(
    mesh: o3d.geometry.TriangleMesh,
    vert_fids: np.ndarray,
    canon_faces: Dict[int, dict],
    cam_poses_in_canon: Dict[int, np.ndarray],
    color_np: List[np.ndarray],
    depth_np: List[np.ndarray],
    masks: List[Optional[np.ndarray]],
    hand_ratios: List[float],
    K: np.ndarray,
    depth_scale: float,
) -> None:
    verts = np.asarray(mesh.vertices)
    v_norms = np.asarray(mesh.vertex_normals)
    n_v = len(verts)
    colors = np.tile(np.array([0.38, 0.40, 0.44], dtype=np.float64), (n_v, 1))
    filled = np.zeros(n_v, dtype=bool)

    fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
    h_img, w_img = color_np[0].shape[:2]

    # Compute global diffuse white-point exposure gain (immune to specular glare spikes)
    fg_vals = []
    for idx in cam_poses_in_canon.keys():
        m = masks[idx]
        if m is None:
            continue
        m_raw = (m > 0).astype(np.uint8)
        m_er = cv2.erode(m_raw, np.ones((3, 3), np.uint8), iterations=1)
        if np.count_nonzero(m_er) < 250:
            m_er = m_raw
        hsv_i = cv2.cvtColor(color_np[idx], cv2.COLOR_BGR2HSV)
        diff_px = (m_er > 0) & ~((hsv_i[:, :, 2] >= 238) & (hsv_i[:, :, 1] < 85))
        if np.any(diff_px):
            fg_vals.append(color_np[idx][diff_px].max(axis=1))
    if fg_vals:
        all_vmax = np.concatenate(fg_vals)
        p90_fg = float(np.percentile(all_vmax, 90)) / 255.0
        exp_gain = float(np.clip(0.90 / max(0.38, p90_fg), 1.0, 1.85))
    else:
        exp_gain = 1.0

    def _lift_exposure(arr_rgb: np.ndarray) -> np.ndarray:
        if exp_gain <= 1.02:
            return arr_rgb
        x = arr_rgb * exp_gain
        return np.where(x <= 0.84, x, 1.0 - 0.16 * np.exp(-(x - 0.84) / 0.16))

    has_seams = sum(1 for fd in canon_faces.values() if fd.get("groove_frac", 0.0) >= 0.04) >= 2

    # Precompute raw + eroded + glare masks and exposure-balanced RGB images once per registered view
    view_cache: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    for idx, T_cam_from_canon in cam_poses_in_canon.items():
        m = masks[idx]
        if m is None:
            continue
        m_raw = (m > 0).astype(np.uint8)
        m_er = cv2.erode(m_raw, np.ones((3, 3), np.uint8), iterations=1)
        if np.count_nonzero(m_er) < 250:
            m_er = m_raw
        hsv_i = cv2.cvtColor(color_np[idx], cv2.COLOR_BGR2HSV)
        glare_u8 = ((hsv_i[:, :, 2] >= 238) & (hsv_i[:, :, 1] < 80)).astype(np.uint8)
        rgb_img = _lift_exposure(cv2.cvtColor(color_np[idx], cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0).astype(np.float32)
        R_c = T_cam_from_canon[:3, :3]
        t_c = T_cam_from_canon[:3, 3]
        v_cam = (verts @ R_c.T) + t_c
        n_cam = v_norms @ R_c.T
        v_norm_len = np.maximum(1e-9, np.linalg.norm(v_cam, axis=1))
        cos_v = -np.sum(v_cam * n_cam, axis=1) / v_norm_len
        view_cache[idx] = (m_raw, m_er, glare_u8, rgb_img, v_cam, cos_v)

    def _sample_view_for_verts(idx: int, v_indices: np.ndarray, use_eroded: bool = True, exclude_glare: bool = False):
        m_raw, m_er, glare_u8, rgb_img, v_cam, cos_v = view_cache[idx]
        if len(v_indices) == 0:
            return np.zeros(0, dtype=np.int32), np.zeros((0, 3), dtype=np.float64), np.zeros(0, dtype=np.float64)
        vc = v_cam[v_indices]
        cv = cos_v[v_indices]
        z = vc[:, 2]
        uf = vc[:, 0] * fx / np.maximum(1e-6, z) + cx
        vf = vc[:, 1] * fy / np.maximum(1e-6, z) + cy
        ui = np.round(uf).astype(np.int32)
        vi = np.round(vf).astype(np.int32)
        inb = (z > 0.10) & (cv > 0.05) & (uf >= 0.0) & (uf <= w_img - 1.001) & (vf >= 0.0) & (vf <= h_img - 1.001)
        sel = np.nonzero(inb)[0]
        if len(sel) == 0:
            return np.zeros(0, dtype=np.int32), np.zeros((0, 3), dtype=np.float64), np.zeros(0, dtype=np.float64)
        u_s, v_s = ui[sel], vi[sel]
        m_ref = m_er if use_eroded else m_raw
        ok_m = m_ref[v_s, u_s] > 0
        if exclude_glare:
            ok_m &= (glare_u8[v_s, u_s] == 0)
        sel = sel[ok_m]
        if len(sel) == 0:
            return np.zeros(0, dtype=np.int32), np.zeros((0, 3), dtype=np.float64), np.zeros(0, dtype=np.float64)
        map_x = uf[sel].reshape(-1, 1).astype(np.float32)
        map_y = vf[sel].reshape(-1, 1).astype(np.float32)
        sampled = cv2.remap(rgb_img, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).reshape(-1, 3).astype(np.float64)
        return v_indices[sel], sampled, cv[sel]

    from scipy.spatial import cKDTree
    half_ext = np.maximum(1e-6, 0.5 * (verts.max(axis=0) - verts.min(axis=0)))

    for fid in sorted(canon_faces.keys()):
        f_verts = np.nonzero(vert_fids == fid)[0]
        if len(f_verts) == 0:
            continue
        is_interior = np.max(np.abs(v_norms[f_verts]), axis=1) >= 0.96
        interior_verts = f_verts[is_interior] if np.any(is_interior) else f_verts
        bevel_verts = f_verts[~is_interior] if np.any(~is_interior) else np.zeros(0, dtype=np.int32)
        is_white_face = bool(canon_faces[fid].get("is_white", False))

        f_normal_canon = LOCAL_FACE_NORMALS[fid]
        ranked_views = []
        for idx, T_cam_from_canon in cam_poses_in_canon.items():
            if idx not in view_cache:
                continue
            R_c = T_cam_from_canon[:3, :3]
            t_c = T_cam_from_canon[:3, 3]
            f_center_cam = R_c @ (verts[f_verts].mean(axis=0)) + t_c
            n_cam_f = R_c @ f_normal_canon
            cos_face = -float(np.dot(f_center_cam, n_cam_f)) / max(1e-9, float(np.linalg.norm(f_center_cam)))
            if cos_face <= 0.10:
                continue
            hit_idx, _, _ = _sample_view_for_verts(
                idx, interior_verts, use_eroded=(cos_face >= 0.45), exclude_glare=(not is_white_face))
            valid_frac = float(len(hit_idx)) / float(len(interior_verts))
            if valid_frac < 0.03:
                continue
            hand_factor = max(0.15, 1.0 - 0.85 * float(hand_ratios[idx]))
            sc = (cos_face ** 2.5) * hand_factor * valid_frac
            ranked_views.append((sc, cos_face, valid_frac, idx, cos_face >= 0.45))

        ranked_views.sort(key=lambda x: -x[0])
        if ranked_views and ranked_views[0][1] >= 0.65 and ranked_views[0][2] >= 0.65:
            # Bake top-ranked clean frontal view directly onto flat interior face vertices
            _, _, _, top_idx, top_er = ranked_views[0]
            hit_top, col_top, _ = _sample_view_for_verts(
                top_idx, interior_verts, use_eroded=top_er, exclude_glare=(not is_white_face))
            if len(hit_top) > 0:
                colors[hit_top] = col_top
                filled[hit_top] = True

            # Fill any uncolored border/glare/hand-occluded interior vertices on fid from 2nd..5th ranked views
            rem_verts = interior_verts[~filled[interior_verts]]
            if len(rem_verts) > 0 and len(ranked_views) > 1:
                sub_acc = np.zeros((len(rem_verts), 3), dtype=np.float64)
                sub_w = np.zeros(len(rem_verts), dtype=np.float64)
                rem_pos_map = {int(v): k for k, v in enumerate(rem_verts)}
                for _, _, _, v_idx, v_er in ranked_views[1:5]:
                    h_i, c_i, cv_i = _sample_view_for_verts(
                        v_idx, rem_verts, use_eroded=v_er, exclude_glare=(not is_white_face))
                    for vi_g, ci_g, cvi_g in zip(h_i, c_i, cv_i):
                        rp = rem_pos_map[int(vi_g)]
                        w_val = (float(cvi_g) ** 8.0) / (1.0 + 4.0 * float(hand_ratios[v_idx]))
                        sub_acc[rp] += ci_g * w_val
                        sub_w[rp] += w_val
                good_sub = sub_w > 1e-8
                if np.any(good_sub):
                    g_verts = rem_verts[good_sub]
                    colors[g_verts] = sub_acc[good_sub] / sub_w[good_sub, None]
                    filled[g_verts] = True
        else:
            # Grazing-only observed face: render exposure-balanced measured rgb_med (draw 3x3 seams only when grooves present)
            raw_base = np.asarray(canon_faces[fid].get("rgb_med", np.array([0.45, 0.45, 0.45], dtype=np.float64)), dtype=np.float64)
            base_rgb = np.clip(_lift_exposure(raw_base), 0.0, 0.96)
            face_cols = np.tile(base_rgb, (len(interior_verts), 1))
            if has_seams:
                ax = fid // 2
                t_axes = [a for a in (0, 1, 2) if a != ax]
                u_t = verts[interior_verts, t_axes[0]] / half_ext[t_axes[0]]
                v_t = verts[interior_verts, t_axes[1]] / half_ext[t_axes[1]]
                seam = (
                    (np.abs((u_t + 1.0) % (2.0 / 3.0) - (1.0 / 3.0)) > 0.295)
                    | (np.abs((v_t + 1.0) % (2.0 / 3.0) - (1.0 / 3.0)) > 0.295)
                    | (np.abs(u_t) > 0.93)
                    | (np.abs(v_t) > 0.93)
                )
                face_cols[seam] = 0.16 * base_rgb + 0.04
            colors[interior_verts] = face_cols
            filled[interior_verts] = True

        # Fill any tiny unobserved interior vertices to median color, then propagate cleanly to bevel vertices
        obs_int = interior_verts[filled[interior_verts]]
        miss_int = interior_verts[~filled[interior_verts]]
        if len(obs_int) > 0:
            if len(miss_int) > 0:
                colors[miss_int] = np.median(colors[obs_int], axis=0)
                filled[miss_int] = True
            if len(bevel_verts) > 0:
                tree = cKDTree(verts[interior_verts])
                _, nn = tree.query(verts[bevel_verts])
                colors[bevel_verts] = colors[interior_verts[nn]]
                filled[bevel_verts] = True

    mesh.vertex_colors = o3d.utility.Vector3dVector(np.clip(colors, 0.0, 1.0))


def detect_and_solve_cuboid(
    color_np: List[np.ndarray],
    depth_np: List[np.ndarray],
    masks: List[Optional[np.ndarray]],
    metas: List[dict],
    K: np.ndarray,
    depth_scale: float,
    pose_prior_only: bool = False,
) -> Optional[Tuple[Optional[o3d.geometry.TriangleMesh], dict]]:
    """Detect whether keyframes depict a cuboid object and reconstruct it cleanly centered at (0,0,0)."""
    try:
        o3d.utility.random.seed(42)
    except AttributeError:
        pass
    n_kf = len(color_np)
    n_valid_masks = sum(1 for m in masks if m is not None)
    analyses: Dict[int, dict] = {}
    for i in range(n_kf):
        if masks[i] is None:
            continue
        an = _analyze_frame_cuboid(
            color_np[i], depth_np[i], masks[i],
            metas[i].get("has_table", False),
            metas[i].get("plane_abcd", np.array([0, 0, 1, 0]))[:3],
            metas[i].get("hand_ratio", 0.0),
            K, depth_scale,
        )
        if an is not None:
            analyses[i] = an

    if len(analyses) < max(3, int(0.75 * max(1, n_valid_masks))):
        print(f"   [CuboidCheck] Too few planar views ({len(analyses)}/{n_valid_masks}); using general PGO.")
        return None

    # Filter out gross partial-occlusion outliers (>45% deviation from session median max-edge)
    max_edges_all = [max(a["spans"][1], a["spans"][2]) for a in analyses.values()]
    med_max_edge = float(np.median(max_edges_all))
    analyses = {
        k: a for k, a in analyses.items()
        if abs(max(a["spans"][1], a["spans"][2]) - med_max_edge) <= 0.45 * med_max_edge
    }
    if len(analyses) < max(3, int(0.55 * max(1, n_valid_masks))):
        return None

    inlier_ratios = [a["plane_inlier_ratio"] for a in analyses.values()]
    rect_fills = [a["rect_fill"] for a in analyses.values()]
    med_inlier = float(np.median(inlier_ratios))
    med_fill = float(np.median(rect_fills))
    high_ratio_frac = float(np.mean([r >= 0.82 for r in inlier_ratios]))
    if med_inlier < 0.86 or med_fill < 0.68 or high_ratio_frac < 0.55:
        print(f"   [CuboidCheck] Not a clean cuboid (inlier={med_inlier:.2f}, fill={med_fill:.2f}); using general PGO.")
        return None

    # Estimate true side lengths (L1, L2, L3) using median clean planar spans (immune to depth-bleed tails)
    clean_keys = [k for k, a in analyses.items() if a["hand_ratio"] < 0.14] or list(analyses.keys())
    spans_u2 = [a["spans"][1] for k, a in analyses.items() if k in clean_keys and 0.020 <= a["spans"][1] <= 0.35]
    spans_u3 = [a["spans"][2] for k, a in analyses.items() if k in clean_keys and 0.020 <= a["spans"][2] <= 0.35]
    if not spans_u2 or not spans_u3:
        return None
    L2 = float(np.median(spans_u2))
    L3 = float(np.median(spans_u3))
    spans_u1 = [a["spans"][0] for k, a in analyses.items() if k in clean_keys and 0.020 <= a["spans"][0] <= 0.35]
    if abs(L2 - L3) / max(L2, L3) < 0.14:
        if len(spans_u1) >= 3 and abs(float(np.median(spans_u1)) - 0.5 * (L2 + L3)) / max(L2, L3) > 0.24:
            L1 = float(np.median(spans_u1))
            extents = np.array([L1, L2, L3], dtype=np.float64)
        else:
            L_eq = 0.5 * (L2 + L3)
            extents = np.array([L_eq, L_eq, L_eq], dtype=np.float64)
    else:
        L1 = float(np.median(spans_u1)) if spans_u1 else 0.5 * (L2 + L3)
        extents = np.array([L1, L2, L3], dtype=np.float64)
    print(f"   [CuboidSolver] Detected cuboid L={(extents*1000.0).round(1).tolist()} mm across {len(analyses)} views (inlier={med_inlier:.2f}, fill={med_fill:.2f})")

    # Compute exact interior 3D volumetric center from planar front-face bounds (never full-mask q_lo/q_hi)
    face_obs: Dict[int, Dict[int, dict]] = {}
    c_vols: Dict[int, np.ndarray] = {}
    for i, a in analyses.items():
        f_lo, f_hi = a["f1_lo"], a["f1_hi"]
        c_loc = np.zeros(3, dtype=np.float64)
        c_loc[0] = a["q1_front"] - 0.5 * extents[0]
        for ax in (1, 2):
            if (f_hi[ax] - f_lo[ax]) >= 0.82 * extents[ax]:
                c_loc[ax] = 0.5 * (f_lo[ax] + f_hi[ax])
            else:
                dir_sign = float(np.dot(a["p_mean"], a["R_tri"][:, ax]))
                c_loc[ax] = (f_hi[ax] - 0.5 * extents[ax]) if dir_sign < 0.0 else (f_lo[ax] + 0.5 * extents[ax])
        c_vol = a["R_tri"] @ c_loc
        c_vols[i] = c_vol
        face_obs[i] = _extract_visible_faces_colors(color_np[i], masks[i], a["R_tri"], c_vol, extents, K)

    valid_ids = [i for i in sorted(analyses.keys()) if len(face_obs[i]) >= 1]
    if len(valid_ids) < 2:
        return None

    # Seed canonical frame from view with richest multi-face frontal visibility
    def _seed_key(i: int):
        fvals = [f for f in face_obs[i].values() if f["cos_view"] >= 0.42 and f["px"] >= 250]
        if not fvals:
            fvals = list(face_obs[i].values())
        return (len(fvals), sum(f["weight"] for f in fvals) * (1.0 - analyses[i]["hand_ratio"]))

    seed_i = max(valid_ids, key=_seed_key)
    S_map: Dict[int, np.ndarray] = {seed_i: np.eye(3, dtype=np.float64)}
    canon_obs: Dict[int, List[dict]] = {fid: [dict(fd)] for fid, fd in face_obs[seed_i].items()}
    canon_faces: Dict[int, dict] = {fid: dict(fd) for fid, fd in face_obs[seed_i].items()}

    # Detect multi-colored cuboids (>=4 distinct frontal colors) to forbid duplicate color assignment across faces
    clusters: List[dict] = []
    for i in valid_ids:
        for fd in face_obs[i].values():
            if fd["px"] < 350 or fd["cos_view"] < 0.45:
                continue
            matched_c = False
            for c_rep in clusters:
                dc_cl, dh_cl, dchr_cl = _face_color_distance_and_dh(fd, c_rep)
                if dc_cl < 0.58 or ((not fd["is_white"]) and (not c_rep["is_white"]) and dh_cl < 11.0 and dchr_cl < 0.15):
                    matched_c = True
                    break
            if not matched_c:
                clusters.append(fd)
    enforce_unique_faces = len(clusters) >= 4

    # Pass A: 24-state SO(3)_cube solver maximizing face color agreement & new face discovery
    remaining = [i for i in valid_ids if i != seed_i]
    for _pass in range(len(remaining) + 1):
        best_pick = None
        best_score = 1e9
        for i in remaining:
            reg_keys = list(S_map.keys())
            nearest_k = min(reg_keys, key=lambda rk: abs(rk - i))
            R_ref_canon = analyses[nearest_k]["R_tri"] @ S_map[nearest_k].T
            for S_cand in PROPER_ROTATIONS_24:
                spans_i = analyses[i]["spans"]
                dim_mismatch = False
                for ax_l in (0, 1, 2):
                    sp_l = float(spans_i[ax_l])
                    if sp_l >= 0.020:
                        ax_c = int(np.argmax(np.abs(S_cand[:, ax_l])))
                        ext_c = float(extents[ax_c])
                        if ax_l == 0:
                            if sp_l > 1.25 * ext_c:
                                dim_mismatch = True
                                break
                        elif abs(sp_l - ext_c) > 0.24 * max(sp_l, ext_c):
                            dim_mismatch = True
                            break
                if dim_mismatch:
                    continue
                R_cand = analyses[i]["R_tri"] @ S_cand.T
                matched_w = 0.0
                conflicts = 0
                col_err_sum = 0.0
                for lf, fdesc in face_obs[i].items():
                    cf = _normal_to_face_id(S_cand @ LOCAL_FACE_NORMALS[lf])
                    if cf in canon_faces:
                        d_c, dh_c, d_chr = _face_color_distance_and_dh(fdesc, canon_faces[cf])
                        both_frontal = (
                            (fdesc["cos_view"] >= 0.50)
                            and (canon_faces[cf]["cos_view"] >= 0.50)
                        )
                        conf_thr = 0.74 if both_frontal else 0.92
                        hue_thr = 12.0 if both_frontal else 16.0
                        chr_thr = 0.17 if both_frontal else 0.23
                        if d_c > conf_thr or ((not fdesc["is_white"]) and (not canon_faces[cf]["is_white"]) and (dh_c > hue_thr or d_chr > chr_thr)):
                            conflicts += 1
                        else:
                            w_f = min(1.0, float(fdesc["px"]) / 800.0) * (fdesc["cos_view"] ** 2.0)
                            matched_w += w_f
                            col_err_sum += w_f * d_c
                    elif enforce_unique_faces:
                        for ofd in canon_faces.values():
                            d_dup, dh_dup, d_chr_dup = _face_color_distance_and_dh(fdesc, ofd)
                            if d_dup < 0.68 or ((not fdesc["is_white"]) and (not ofd["is_white"]) and dh_dup < 11.5 and d_chr_dup < 0.16):
                                conflicts += 1
                                break
                if matched_w <= 0.0 or conflicts > 0:
                    continue
                R_rel = R_cand.T @ R_ref_canon
                tr = max(-1.0, min(1.0, 0.5 * (float(np.trace(R_rel)) - 1.0)))
                spin_rad = math.acos(tr)
                tbl_bonus = 0.0
                if (metas[i].get("has_table") and metas[nearest_k].get("has_table")
                        and metas[i].get("pass_id") == metas[nearest_k].get("pass_id")):
                    nt_i = S_cand @ (analyses[i]["R_tri"].T @ metas[i]["plane_abcd"][:3])
                    nt_ref = S_map[nearest_k] @ (analyses[nearest_k]["R_tri"].T @ metas[nearest_k]["plane_abcd"][:3])
                    if float(np.dot(nt_i, nt_ref)) > 0.92:
                        tbl_bonus = -0.25
                sc = (col_err_sum / matched_w) - 1.3 * matched_w + 0.12 * spin_rad + tbl_bonus
                if sc < best_score:
                    best_score = sc
                    best_pick = (i, S_cand)
        if best_pick is None:
            break
        i_sel, S_sel = best_pick
        S_map[i_sel] = S_sel
        remaining.remove(i_sel)
        for lf, fdesc in face_obs[i_sel].items():
            cf = _normal_to_face_id(S_sel @ LOCAL_FACE_NORMALS[lf])
            canon_obs.setdefault(cf, []).append(dict(fdesc))
            canon_faces[cf] = max(canon_obs[cf], key=lambda x: x["weight"])

    # Pass B: register clean single-face frontal views of an otherwise-unseen 6th face (e.g., flipped White base)
    if enforce_unique_faces and 4 <= len(canon_faces) <= 5 and remaining:
        for i in list(remaining):
            empty_faces = [f for f in range(6) if f not in canon_faces]
            if not empty_faces:
                break
            strong_obs = [
                (lf, fd) for lf, fd in face_obs[i].items()
                if fd["cos_view"] >= 0.72 and fd["px"] >= 800
            ]
            if not strong_obs:
                continue
            lf_main, fd_main = max(strong_obs, key=lambda kv: kv[1]["weight"])
            is_novel_color = True
            for ofd in canon_faces.values():
                d_dup, dh_dup, d_chr_dup = _face_color_distance_and_dh(fd_main, ofd)
                if d_dup < 0.78 or ((not fd_main["is_white"]) and (not ofd["is_white"]) and dh_dup < 14.0 and d_chr_dup < 0.18):
                    is_novel_color = False
                    break
            if not is_novel_color:
                continue

            best_b = None
            best_b_score = 1e9
            reg_keys = list(S_map.keys())
            nearest_k = min(reg_keys, key=lambda rk: abs(rk - i))
            R_ref_canon = analyses[nearest_k]["R_tri"] @ S_map[nearest_k].T
            for S_cand in PROPER_ROTATIONS_24:
                spans_i = analyses[i]["spans"]
                dim_mismatch = False
                for ax_l in (0, 1, 2):
                    sp_l = float(spans_i[ax_l])
                    if sp_l >= 0.020:
                        ax_c = int(np.argmax(np.abs(S_cand[:, ax_l])))
                        ext_c = float(extents[ax_c])
                        if ax_l == 0:
                            if sp_l > 1.25 * ext_c:
                                dim_mismatch = True
                                break
                        elif abs(sp_l - ext_c) > 0.24 * max(sp_l, ext_c):
                            dim_mismatch = True
                            break
                if dim_mismatch:
                    continue
                cf_main = _normal_to_face_id(S_cand @ LOCAL_FACE_NORMALS[lf_main])
                if cf_main in canon_faces:
                    continue
                conflicts = 0
                for lf_o, fd_o in face_obs[i].items():
                    if lf_o == lf_main:
                        continue
                    cf_o = _normal_to_face_id(S_cand @ LOCAL_FACE_NORMALS[lf_o])
                    if cf_o in canon_faces:
                        d_c, dh_c, d_chr = _face_color_distance_and_dh(fd_o, canon_faces[cf_o])
                        if d_c > 0.95 or ((not fd_o["is_white"]) and (not canon_faces[cf_o]["is_white"]) and (dh_c > 16.0 or d_chr > 0.23)):
                            conflicts += 1
                            break
                if conflicts > 0:
                    continue
                R_cand = analyses[i]["R_tri"] @ S_cand.T
                R_rel = R_cand.T @ R_ref_canon
                tr = max(-1.0, min(1.0, 0.5 * (float(np.trace(R_rel)) - 1.0)))
                spin_rad = math.acos(tr)
                if spin_rad < best_b_score:
                    best_b_score = spin_rad
                    best_b = S_cand
            if best_b is not None:
                S_map[i] = best_b
                remaining.remove(i)
                for lf, fdesc in face_obs[i].items():
                    cf = _normal_to_face_id(best_b @ LOCAL_FACE_NORMALS[lf])
                    canon_obs.setdefault(cf, []).append(dict(fdesc))
                    canon_faces[cf] = max(canon_obs[cf], key=lambda x: x["weight"])

    if len(S_map) < 2:
        print(
            f"   [CuboidSolver] Rejected cuboid hypothesis (solved {len(S_map)}/{len(valid_ids)} views, "
            f"{len(canon_faces)}/6 faces) -> falling back to general multi-view reconstruction."
        )
        return None

    min_req_views = max(3, int(math.ceil(0.45 * len(valid_ids))))
    if (not pose_prior_only) and (len(S_map) < min_req_views or len(canon_faces) < 3):
        print(
            f"   [CuboidSolver] Rejected cuboid hypothesis (solved {len(S_map)}/{len(valid_ids)} views, "
            f"{len(canon_faces)}/6 faces; need >={min_req_views} views & >=3 faces) -> falling back to general multi-view reconstruction."
        )
        return None

    cam_poses_in_canon: Dict[int, np.ndarray] = {}
    for i, S_i in S_map.items():
        T = np.eye(4, dtype=np.float64)
        T[:3, :3] = analyses[i]["R_tri"] @ S_i.T
        T[:3, 3] = c_vols[i]
        cam_poses_in_canon[i] = T

    poses_c2w = {i: np.linalg.inv(T_cam) for i, T_cam in cam_poses_in_canon.items()}
    if pose_prior_only:
        info = {
            "mode": "cuboid_pose_prior",
            "num_registered_keyframes": len(S_map),
            "registered_indices": sorted(S_map.keys()),
            "faces_observed": sorted(canon_faces.keys()),
            "poses_c2w": poses_c2w,
            "extents_m": extents.tolist(),
            "med_inlier": med_inlier,
            "med_fill": med_fill,
        }
        return None, info

    mesh, vert_fids = _build_beveled_cuboid_mesh(extents, grid_n=64, bevel_ratio=0.028)
    hand_ratios = [metas[i].get("hand_ratio", 0.0) for i in range(n_kf)]
    _bake_multiview_colors(
        mesh, vert_fids, canon_faces,
        cam_poses_in_canon, color_np, depth_np, masks, hand_ratios, K, depth_scale,
    )

    from scipy.spatial import cKDTree
    v_canon = np.asarray(mesh.vertices, dtype=np.float64)
    per_view_res_mm: Dict[str, float] = {}
    mesh_obs_cov = 0.0
    if len(v_canon) > 0:
        tree_mesh = cKDTree(v_canon)
        obs_hit = np.zeros(len(v_canon), dtype=bool)
        for i in sorted(S_map.keys()):
            pts_i = analyses[i]["P"]
            if len(pts_i) == 0:
                continue
            step_i = max(1, len(pts_i) // 600)
            pts_sub = pts_i[::step_i]
            T_w_c = poses_c2w[i]
            pts_w = pts_sub @ T_w_c[:3, :3].T + T_w_c[:3, 3]
            dists, _ = tree_mesh.query(pts_w)
            per_view_res_mm[str(i)] = round(float(np.median(dists) * 1000.0), 2)
            d_v, _ = cKDTree(pts_w).query(v_canon, distance_upper_bound=0.008)
            obs_hit |= np.isfinite(d_v)
        mesh_obs_cov = round(float(np.mean(obs_hit)), 4)

    # Rotate canonical mesh so observed tabletop normal (if available) points along +Z up cleanly
    tbl_refs = [i for i in S_map.keys() if metas[i].get("has_table", False)]
    if tbl_refs:
        r0 = tbl_refs[0]
        n_tbl_canon = S_map[r0] @ (analyses[r0]["R_tri"].T @ metas[r0]["plane_abcd"][:3])
        best_f = _normal_to_face_id(n_tbl_canon)
        # Snap nearest canonical cube axis to +Z_up cleanly so cuboid remains strictly axis-aligned
        z_cur = LOCAL_FACE_NORMALS[best_f]
        if np.dot(z_cur, [0, 0, 1]) < 0.9:
            from scipy.spatial.transform import Rotation as SciR
            v_cr = np.cross(z_cur, [0, 0, 1.0])
            if np.linalg.norm(v_cr) > 1e-5:
                v_cr /= np.linalg.norm(v_cr)
                R_snap = SciR.from_rotvec(0.5 * np.pi * v_cr).as_matrix()
            else:
                R_snap = np.diag([1.0, -1.0, -1.0])
            mesh.rotate(R_snap, center=(0.0, 0.0, 0.0))

    print(f"   [CuboidSolver] Solved {len(S_map)}/{len(valid_ids)} frames -> observed {len(canon_faces)}/6 faces: {sorted(canon_faces.keys())}")
    info = {
        "mode": "cuboid_volumetric",
        "num_registered_keyframes": len(S_map),
        "registered_indices": sorted(S_map.keys()),
        "faces_observed": sorted(canon_faces.keys()),
        "per_view_residual_mm": per_view_res_mm,
        "mesh_observed_coverage": mesh_obs_cov,
    }
    return mesh, info
