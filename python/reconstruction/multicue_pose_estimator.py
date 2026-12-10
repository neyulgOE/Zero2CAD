# -*- coding: utf-8 -*-
"""Stage 3 — Multi-Cue 6-DoF Pose Graph & Cross-Pass Registration Engine.

Unifies:
  1. SuperPoint + LightGlue all-pairs 3D Kabsch-RANSAC + Co-rotating Coaster Ring.
  2. Kornia LoFTR semi-dense matching (gated against stationary-camera lighting lock).
  3. EMAP-inspired 3D Line-Plane structural rigidity matching for monochrome boxes/brackets.
  4. Curvature-adaptive volumetric center + 60-seed Icosahedron SO(3) handheld registration.
  5. 3D Convex-Hull Stable Resting Facet cross-pass merger for arbitrary Pass-2 tilt angles.
  6. Protrusion-safe Symmetry-Completed Virtual Surfels for sparse stationary axisymmetric scans.
"""

import v2_env  # noqa: F401 - AMD Ryzen TSC guard must run before torch

from collections import deque
import math
import time
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import open3d as o3d
from scipy.spatial import ConvexHull, cKDTree
from scipy.spatial.transform import Rotation as SciR
import torch


def _icosahedron_so3_seeds(n_spins: int = 5) -> List[np.ndarray]:
    """Generate 60 uniform rotations on SO(3) (12 icosahedron axes x 5 in-plane spins)."""
    phi = 0.5 * (1.0 + math.sqrt(5.0))
    verts = np.array([
        [-1,  phi, 0], [ 1,  phi, 0], [-1, -phi, 0], [ 1, -phi, 0],
        [ 0, -1,  phi], [ 0,  1,  phi], [ 0, -1, -phi], [ 0,  1, -phi],
        [ phi, 0, -1], [ phi, 0,  1], [-phi, 0, -1], [-phi, 0,  1],
    ], dtype=np.float64)
    verts /= np.linalg.norm(verts, axis=1, keepdims=True)
    z_ref = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    rots: List[np.ndarray] = []
    for v in verts:
        cr = np.cross(z_ref, v)
        s = float(np.linalg.norm(cr))
        c = float(np.dot(z_ref, v))
        if s > 1e-6:
            R_align = SciR.from_rotvec(math.atan2(s, c) * (cr / s)).as_matrix()
        elif c > 0.0:
            R_align = np.eye(3, dtype=np.float64)
        else:
            R_align = np.diag([1.0, -1.0, -1.0])
        for k in range(n_spins):
            ang = 2.0 * math.pi * float(k) / float(n_spins)
            R_spin = SciR.from_rotvec(ang * v).as_matrix()
            rots.append(R_spin @ R_align)
    return rots


SO3_SEEDS_60 = _icosahedron_so3_seeds(5)


def estimate_adaptive_volumetric_center_3d(
    pts: np.ndarray,
    nrms: Optional[np.ndarray],
    has_table: bool,
    plane_abcd: np.ndarray,
    obb_hint: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Estimate true 3D volumetric center without inflating flat plates/brackets by 0.82*width."""
    if len(pts) < 10:
        return np.zeros(3, dtype=np.float64)
    p_mean = pts.mean(axis=0)
    if has_table:
        n_up = np.asarray(plane_abcd[:3], dtype=np.float64)
        n_up /= max(1e-9, float(np.linalg.norm(n_up)))
    else:
        n_up = np.array([0.0, -1.0, 0.0], dtype=np.float64)

    dep_axis = p_mean - float(np.dot(p_mean, n_up)) * n_up
    dn = float(np.linalg.norm(dep_axis))
    if dn < 1e-5:
        dep_axis = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        dep_axis -= float(np.dot(dep_axis, n_up)) * n_up
    dep_axis /= max(1e-9, float(np.linalg.norm(dep_axis)))
    lat_axis = np.cross(n_up, dep_axis)
    lat_axis /= max(1e-9, float(np.linalg.norm(lat_axis)))

    u_lat = pts @ lat_axis
    u_dep = pts @ dep_axis
    u_h = pts @ n_up
    lat_lo, lat_hi = float(np.percentile(u_lat, 3)), float(np.percentile(u_lat, 97))
    h_lo, h_hi = float(np.percentile(u_h, 3)), float(np.percentile(u_h, 97))
    dep_front, dep_back = float(np.percentile(u_dep, 4)), float(np.percentile(u_dep, 96))

    w_lat = max(0.008, lat_hi - lat_lo)
    h_span = max(0.006, h_hi - h_lo)
    obs_thick = max(0.004, dep_back - dep_front)

    # Estimate curvature-implied depth thickness from normal spread along lateral direction
    curv_thick = obs_thick
    if nrms is not None and len(nrms) == len(pts):
        n_lat = nrms @ lat_axis
        n_dep = -(nrms @ dep_axis)
        front_facing = n_dep > 0.25
        if int(np.count_nonzero(front_facing)) >= 30:
            lat_std = float(np.std(u_lat[front_facing]))
            nlat_std = float(np.std(n_lat[front_facing]))
            if nlat_std > 0.12 and lat_std > 0.004:
                r_curv = float(np.clip(lat_std / nlat_std, 0.008, 0.85 * w_lat))
                curv_thick = max(obs_thick, min(w_lat, 2.0 * r_curv))

    # Flat object protection: if height above table is thin (< 18mm) or flat front plane dominates
    is_thin_flat = has_table and (h_span < 0.018 and w_lat > 2.5 * h_span)
    if is_thin_flat:
        d_est = max(obs_thick, min(w_lat, 0.65 * w_lat))
    elif obb_hint is not None and len(obb_hint) == 3:
        min_obb = 2.0 * float(np.min(obb_hint))
        d_est = max(obs_thick, curv_thick, min(0.75 * w_lat, min_obb))
    else:
        d_est = max(obs_thick, curv_thick)

    dep_c = dep_front + 0.5 * d_est
    lat_c = 0.5 * (lat_lo + lat_hi)
    h_c = 0.5 * (h_lo + h_hi)
    return lat_c * lat_axis + dep_c * dep_axis + h_c * n_up


def _extract_3d_structural_lines(
    bgr: np.ndarray,
    dep_mm: np.ndarray,
    nrm_map: np.ndarray,
    mask_u8: np.ndarray,
    K: np.ndarray,
    depth_scale: float,
    max_lines: int = 28,
) -> List[dict]:
    """Extract EMAP-inspired 3D line segments (p0, p1, dir, normal, length) inside/along object mask."""
    if mask_u8 is None or int(np.count_nonzero(mask_u8)) < 200:
        return []
    h, w = dep_mm.shape
    fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    m_dil = cv2.dilate((mask_u8 > 0).astype(np.uint8), np.ones((5, 5), np.uint8), iterations=1)
    m_in = cv2.erode((mask_u8 > 0).astype(np.uint8), np.ones((3, 3), np.uint8), iterations=1)

    edges = cv2.Canny(gray, 45, 135)
    edges[m_dil == 0] = 0
    raw_segs = cv2.HoughLinesP(edges, 1.0, np.pi / 180.0, threshold=18, minLineLength=18, maxLineGap=5)
    if raw_segs is None:
        return []

    z_m = dep_mm.astype(np.float32) / float(depth_scale)
    lines_3d: List[dict] = []
    for seg in raw_segs.reshape(-1, 4):
        x0, y0, x1, y1 = [float(v) for v in seg]
        pix_len = math.hypot(x1 - x0, y1 - y0)
        if pix_len < 18.0:
            continue
        ts = np.linspace(0.1, 0.9, 9)
        us = np.clip(np.round(x0 + ts * (x1 - x0)).astype(np.int32), 2, w - 3)
        vs = np.clip(np.round(y0 + ts * (y1 - y0)).astype(np.int32), 2, h - 3)

        # Pull sample points slightly inward along mask gradient if sitting right on silhouette edge
        pts_s = []
        nrms_s = []
        for u, v in zip(us.tolist(), vs.tolist()):
            patch_m = m_in[v - 2 : v + 3, u - 2 : u + 3] > 0
            patch_z = z_m[v - 2 : v + 3, u - 2 : u + 3]
            ok = patch_m & (patch_z >= 0.10) & (patch_z <= 1.15)
            if not np.any(ok):
                continue
            zv = float(np.median(patch_z[ok]))
            pts_s.append([(u - cx) * zv / fx, (v - cy) * zv / fy, zv])
            nv = nrm_map[v, u]
            if float(np.linalg.norm(nv)) > 0.5:
                nrms_s.append(nv)

        if len(pts_s) < 5:
            continue
        P = np.asarray(pts_s, dtype=np.float64)
        mu = P.mean(axis=0)
        _, svals, vt = np.linalg.svd(P - mu, full_matrices=False)
        if svals[0] < 1e-4 or (len(svals) > 1 and svals[1] / svals[0] > 0.16):
            continue
        d_vec = vt[0]
        proj = (P - mu) @ d_vec
        p0_3d = mu + float(proj.min()) * d_vec
        p1_3d = mu + float(proj.max()) * d_vec
        len_3d = float(np.linalg.norm(p1_3d - p0_3d))
        if len_3d < 0.016 or len_3d > 0.40:
            continue
        n_avg = np.mean(nrms_s, axis=0) if nrms_s else np.array([0.0, 0.0, -1.0])
        n_avg = n_avg / max(1e-9, float(np.linalg.norm(n_avg)))
        lines_3d.append({
            "p0": p0_3d,
            "p1": p1_3d,
            "mid": 0.5 * (p0_3d + p1_3d),
            "dir": d_vec,
            "nrm": n_avg.astype(np.float64),
            "len": len_3d,
        })

    lines_3d.sort(key=lambda x: -x["len"])
    return lines_3d[:max_lines]


def _match_3d_line_pairs_rigidity(
    lines_a: List[dict],
    lines_b: List[dict],
    solve_kabsch_fn,
) -> Optional[np.ndarray]:
    """Match two 3D line-segment sets via pairwise length & angle invariance (EMAP structural prior)."""
    if len(lines_a) < 3 or len(lines_b) < 3:
        return None
    cands = []
    for ia, la in enumerate(lines_a):
        for ib, lb in enumerate(lines_b):
            if abs(la["len"] - lb["len"]) <= max(0.008, 0.20 * max(la["len"], lb["len"])):
                cands.append((ia, ib,  1.0))
                cands.append((ia, ib, -1.0))
    if len(cands) < 4 or len(cands) > 650:
        cands = cands[:650]
    if len(cands) < 4:
        return None

    m = len(cands)
    best_T = None
    best_inliers = 0
    for i in range(min(m, 90)):
        ia1, ib1, s1 = cands[i]
        la1, lb1 = lines_a[ia1], lines_b[ib1]
        pa0, pa1 = la1["p0"], la1["p1"]
        pb0, pb1 = (lb1["p0"], lb1["p1"]) if s1 > 0 else (lb1["p1"], lb1["p0"])

        for j in range(i + 1, min(m, 140)):
            ia2, ib2, s2 = cands[j]
            if ia1 == ia2 or ib1 == ib2:
                continue
            la2, lb2 = lines_a[ia2], lines_b[ib2]
            # Check angle between line directions & midpoint distance invariance
            ang_a = float(np.dot(la1["dir"], la2["dir"]))
            ang_b = float(np.dot(lb1["dir"] * s1, lb2["dir"] * s2))
            if abs(ang_a - ang_b) > 0.14 or abs(ang_a) > 0.94:
                continue
            dist_a = float(np.linalg.norm(la1["mid"] - la2["mid"]))
            dist_b = float(np.linalg.norm(lb1["mid"] - lb2["mid"]))
            if dist_a < 0.015 or abs(dist_a - dist_b) > 0.010:
                continue

            qa0, qa1 = la2["p0"], la2["p1"]
            qb0, qb1 = (lb2["p0"], lb2["p1"]) if s2 > 0 else (lb2["p1"], lb2["p0"])
            src4 = np.vstack([pa0, pa1, qa0, qa1])
            dst4 = np.vstack([pb0, pb1, qb0, qb1])
            R, t = solve_kabsch_fn(src4, dst4)
            if float(np.max(np.linalg.norm((src4 @ R.T + t) - dst4, axis=1))) > 0.012:
                continue

            # Count supporting lines across all lines_a -> lines_b
            inl = 0
            for la in lines_a:
                m_tf = la["mid"] @ R.T + t
                d_tf = la["dir"] @ R.T
                for lb in lines_b:
                    if np.linalg.norm(m_tf - lb["mid"]) <= 0.014 and abs(float(np.dot(d_tf, lb["dir"]))) >= 0.90:
                        inl += 1
                        break
            if inl > best_inliers and inl >= 3:
                best_inliers = inl
                T = np.eye(4, dtype=np.float64)
                T[:3, :3] = R
                T[:3, 3] = t
                best_T = T
    return best_T


@torch.inference_mode()
def _match_pairs_kornia_loftr(
    candidate_pairs: List[Tuple[int, int]],
    color_np: List[np.ndarray],
    depth_np: List[np.ndarray],
    eroded_masks: List[Optional[np.ndarray]],
    K: np.ndarray,
    depth_scale: float,
    ransac_kabsch_fn,
    device: torch.device,
) -> Dict[Tuple[int, int], Tuple[np.ndarray, int, float]]:
    """Run Kornia LoFTR sequentially on candidate low-feature pairs, then release VRAM immediately."""
    if not candidate_pairs:
        return {}
    try:
        from kornia.feature import LoFTR
        matcher = LoFTR(pretrained="indoor").eval().to(device)
    except Exception as exc:
        print(f"   [Stage 3] Kornia LoFTR unavailable ({exc}); skipping semi-dense pass.")
        return {}

    fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
    h_orig, w_orig = depth_np[0].shape
    results: Dict[Tuple[int, int], Tuple[np.ndarray, int, float]] = {}

    def _lift(xy: np.ndarray, dep: np.ndarray, m_er: np.ndarray):
        us = np.clip(np.round(xy[:, 0]).astype(np.int32), 0, w_orig - 1)
        vs = np.clip(np.round(xy[:, 1]).astype(np.int32), 0, h_orig - 1)
        zs = dep[vs, us].astype(np.float64) / float(depth_scale)
        ok = (m_er[vs, us] > 0) & (zs >= 0.12) & (zs <= 1.15)
        pts = np.column_stack([(xy[:, 0] - cx) * zs / fx, (xy[:, 1] - cy) * zs / fy, zs])
        return pts, ok

    for a, b in candidate_pairs:
        ma, mb = eroded_masks[a], eroded_masks[b]
        if ma is None or mb is None:
            continue
        # Mask background with median object intensity so stationary background edges never attract LoFTR
        ga = cv2.cvtColor(color_np[a], cv2.COLOR_BGR2GRAY)
        gb = cv2.cvtColor(color_np[b], cv2.COLOR_BGR2GRAY)
        fa = ga.copy(); fa[ma == 0] = int(np.median(ga[ma > 0])) if np.any(ma > 0) else 128
        fb = gb.copy(); fb[mb == 0] = int(np.median(gb[mb > 0])) if np.any(mb > 0) else 128

        ta = torch.from_numpy(fa).float().div_(255.0)[None, None].to(device)
        tb = torch.from_numpy(fb).float().div_(255.0)[None, None].to(device)
        out = matcher({"image0": ta, "image1": tb})
        conf = out["confidence"].detach().cpu().numpy()
        keep = conf >= 0.45
        if int(np.count_nonzero(keep)) < 12:
            continue
        kp0 = out["keypoints0"].detach().cpu().numpy()[keep]
        kp1 = out["keypoints1"].detach().cpu().numpy()[keep]
        p0, ok0 = _lift(kp0, depth_np[a], ma)
        p1, ok1 = _lift(kp1, depth_np[b], mb)
        both = ok0 & ok1
        if int(np.count_nonzero(both)) < 12:
            continue
        T_ba, n_inl, rmse = ransac_kabsch_fn(p0[both], p1[both], inlier_thresh=0.0065, n_iter=900, min_inliers=10)
        if T_ba is not None:
            results[(a, b)] = (T_ba, n_inl, rmse)

    v2_env.release_vram(matcher)
    return results


def _cluster_hull_facets(pts: np.ndarray, max_facets: int = 6) -> List[Tuple[float, np.ndarray, float]]:
    """Cluster 3D convex hull triangles by outward normal into dominant resting facets."""
    sub = pts[:: max(1, len(pts) // 800)]
    hull = ConvexHull(sub)
    eqs = hull.equations
    simplices = hull.simplices
    v0, v1, v2 = sub[simplices[:, 0]], sub[simplices[:, 1]], sub[simplices[:, 2]]
    areas = 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)

    facet_clusters: List[Tuple[float, np.ndarray, float]] = []
    for n_eq, area in zip(eqs, areas):
        n_f = n_eq[:3]
        d_f = float(n_eq[3])
        merged = False
        for idx_c, (a_sum, n_c, d_c) in enumerate(facet_clusters):
            if float(np.dot(n_f, n_c)) > 0.96:
                n_new = a_sum * n_c + float(area) * n_f
                n_new /= max(1e-9, float(np.linalg.norm(n_new)))
                facet_clusters[idx_c] = (
                    a_sum + float(area),
                    n_new,
                    (a_sum * d_c + float(area) * d_f) / (a_sum + float(area)),
                )
                merged = True
                break
        if not merged:
            facet_clusters.append((float(area), n_f.copy(), d_f))
    facet_clusters.sort(key=lambda x: -x[0])
    return facet_clusters[:max_facets]


def _rot_align_vectors(v_from: np.ndarray, v_to: np.ndarray) -> np.ndarray:
    a = v_from / max(1e-9, float(np.linalg.norm(v_from)))
    b = v_to / max(1e-9, float(np.linalg.norm(v_to)))
    cr = np.cross(a, b)
    s = float(np.linalg.norm(cr))
    c = float(np.dot(a, b))
    if s > 1e-5:
        return SciR.from_rotvec(math.atan2(s, c) * (cr / s)).as_matrix()
    if c > 0.0:
        return np.eye(3, dtype=np.float64)
    perp = np.array([1.0, 0.0, 0.0]) if abs(a[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
    ax = np.cross(a, perp)
    ax /= max(1e-9, float(np.linalg.norm(ax)))
    return SciR.from_rotvec(math.pi * ax).as_matrix()


def _generate_convex_hull_resting_seeds(
    pts_src_arr: np.ndarray,
    pts_dst_arr: np.ndarray,
    n1_w: np.ndarray,
    d1_w: float,
    max_facets: int = 6,
    n2_s: Optional[np.ndarray] = None,
) -> List[np.ndarray]:
    """Generate Pass-2 -> Pass-1 alignment seeds for arbitrary natural resting facets of 3D Convex Hull."""
    if len(pts_src_arr) < 40 or len(pts_dst_arr) < 40:
        return []
    try:
        src_facets = _cluster_hull_facets(pts_src_arr, max_facets=max_facets)
        dst_facets = _cluster_hull_facets(pts_dst_arr, max_facets=max_facets) if n2_s is not None else []
    except Exception:
        return []

    c_dst = 0.5 * (pts_dst_arr.min(axis=0) + pts_dst_arr.max(axis=0))
    c_src = 0.5 * (pts_src_arr.min(axis=0) + pts_src_arr.max(axis=0))
    seeds: List[np.ndarray] = []

    target_down = -n1_w / max(1e-9, float(np.linalg.norm(n1_w)))
    for _, n_f, _ in src_facets:
        R_base = _rot_align_vectors(n_f, target_down)
        for yaw_deg in range(0, 360, 30):
            R_h = SciR.from_rotvec(math.radians(yaw_deg) * n1_w).as_matrix() @ R_base
            rot_pts = pts_src_arr @ R_h.T
            min_h = float(np.percentile(rot_pts @ n1_w, 1.5))
            t_lat = c_dst - R_h @ c_src
            t_lat -= float(np.dot(n1_w, t_lat)) * n1_w
            T_s = np.eye(4, dtype=np.float64)
            T_s[:3, :3] = R_h
            T_s[:3, 3] = t_lat + (0.002 - min_h - d1_w) * n1_w
            seeds.append(T_s)

    if n2_s is not None and dst_facets:
        n2_down = -n2_s / max(1e-9, float(np.linalg.norm(n2_s)))
        for _, n_d, _ in dst_facets:
            n_d_u = n_d / max(1e-9, float(np.linalg.norm(n_d)))
            R_base = _rot_align_vectors(n2_down, n_d_u)
            min_d_proj = float(np.percentile(pts_dst_arr @ (-n_d_u), 1.5))
            for yaw_deg in range(0, 360, 30):
                R_h = SciR.from_rotvec(math.radians(yaw_deg) * n_d_u).as_matrix() @ R_base
                rot_pts = pts_src_arr @ R_h.T
                min_s_proj = float(np.percentile(rot_pts @ (-n_d_u), 1.5))
                t_lat = c_dst - R_h @ c_src
                t_lat -= float(np.dot(n_d_u, t_lat)) * n_d_u
                T_s = np.eye(4, dtype=np.float64)
                T_s[:3, :3] = R_h
                T_s[:3, 3] = t_lat + (min_s_proj - min_d_proj) * n_d_u
                seeds.append(T_s)
    return seeds


def _generate_side_laying_axisymmetric_seeds(
    pts_src_arr: np.ndarray,
    nrms_src_arr: np.ndarray,
    pts_dst_arr: np.ndarray,
    nrms_dst_arr: np.ndarray,
    n1_w: np.ndarray,
    d1_w: float,
    n2_s: np.ndarray,
    d2_s: float,
) -> List[np.ndarray]:
    """Generate 90 +- alpha_taper tangent seeds for side-laying cups/bottles merged into upright Pass-1."""
    if len(pts_src_arr) < 60 or len(pts_dst_arr) < 60:
        return []
    n1_u = n1_w / max(1e-9, float(np.linalg.norm(n1_w)))
    ref1 = np.array([1.0, 0.0, 0.0]) if abs(n1_u[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
    u1_w = np.cross(ref1, n1_u)
    u1_w /= max(1e-9, float(np.linalg.norm(u1_w)))
    v1_w = np.cross(n1_u, u1_w)

    z1 = pts_dst_arr @ n1_u + d1_w
    H1 = float(np.percentile(z1, 99.5))
    if H1 < 0.020 or H1 > 0.40:
        return []

    p1x = pts_dst_arr @ u1_w
    p1y = pts_dst_arr @ v1_w
    mid1 = (z1 >= 0.12 * H1) & (z1 <= 0.88 * H1)
    if int(np.count_nonzero(mid1)) < 40:
        return []
    cx1 = 0.5 * (float(np.percentile(p1x[mid1], 3)) + float(np.percentile(p1x[mid1], 97)))
    cy1 = 0.5 * (float(np.percentile(p1y[mid1], 3)) + float(np.percentile(p1y[mid1], 97)))
    r1 = np.hypot(p1x[mid1] - cx1, p1y[mid1] - cy1)
    try:
        slope, _ = np.polyfit(z1[mid1], r1, 1)
        alpha_taper = float(np.clip(math.atan(slope), -0.32, 0.32))
    except Exception:
        alpha_taper = 0.0

    n2_u = n2_s / max(1e-9, float(np.linalg.norm(n2_s)))
    ref2 = np.array([1.0, 0.0, 0.0]) if abs(n2_u[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
    u2 = np.cross(ref2, n2_u)
    u2 /= max(1e-9, float(np.linalg.norm(u2)))
    v2 = np.cross(n2_u, u2)
    R_dst = np.column_stack([u1_w, v1_w, n1_u])

    _ = d2_s
    sub_step = max(1, len(pts_src_arr) // 600)
    src_sub = pts_src_arr[::sub_step]
    nrm_sub = nrms_src_arr[::sub_step]
    tree_dst = cKDTree(pts_dst_arr)

    scored: List[Tuple[float, np.ndarray]] = []
    tilt_list = (alpha_taper, -alpha_taper, 0.0) if abs(alpha_taper) > 0.015 else (0.0,)
    for az_deg in range(0, 360, 15):
        az = math.radians(az_deg)
        horiz = math.cos(az) * u2 + math.sin(az) * v2
        for tilt in tilt_list:
            a_src = math.cos(tilt) * horiz + math.sin(tilt) * n2_u
            g_src = -n2_u - float(np.dot(-n2_u, a_src)) * a_src
            gn = float(np.linalg.norm(g_src))
            if gn < 1e-6:
                continue
            g_src /= gn
            R_src = np.column_stack([g_src, np.cross(a_src, g_src), a_src])
            R_c = R_dst @ R_src.T

            rot_p = pts_src_arr @ R_c.T
            rot_z = rot_p @ n1_u
            z_lo = float(np.percentile(rot_z, 1.0))
            z_span = float(np.percentile(rot_z, 99.0)) - z_lo
            if abs(z_span - H1) > max(0.018, 0.25 * H1):
                continue
            rot_x = rot_p @ u1_w
            rot_y = rot_p @ v1_w
            cx_r = 0.5 * (float(np.percentile(rot_x, 5)) + float(np.percentile(rot_x, 95)))
            cy_r = 0.5 * (float(np.percentile(rot_y, 5)) + float(np.percentile(rot_y, 95)))
            t_c = (cx1 - cx_r) * u1_w + (cy1 - cy_r) * v1_w + (-d1_w - z_lo) * n1_u

            Pw = (src_sub @ R_c.T) + t_c
            Nw = nrm_sub @ R_c.T
            d_nn, idx_nn = tree_dst.query(Pw, k=1)
            same_n = np.sum(Nw * nrms_dst_arr[idx_nn], axis=1) > 0.55
            score = float(np.mean((d_nn < 0.008) & same_n))
            T_s = np.eye(4, dtype=np.float64)
            T_s[:3, :3] = R_c
            T_s[:3, 3] = t_c
            scored.append((score, T_s))

    scored.sort(key=lambda x: -x[0])
    return [T for _, T in scored[:8]]


def _build_protrusion_safe_virtual_surfels(
    reg_ids: List[int],
    T_w_from_cam: Dict[int, np.ndarray],
    color_np: List[np.ndarray],
    depth_np: List[np.ndarray],
    stage2_normals: Dict[int, np.ndarray],
    masks: List[Optional[np.ndarray]],
    metas: List[dict],
    K: np.ndarray,
    depth_scale: float,
) -> Tuple[List[dict], bool]:
    """For sparse stationary scans (<165 deg azimuth coverage) of axisymmetric bodies (curved or straight),
    synthesize 11 virtual body-only surfel sets while strictly excluding handle/spout protrusions!
    """
    tbl_ids = [i for i in reg_ids if metas[i].get("has_table", False) and float(metas[i].get("hand_ratio", 0.0)) < 0.15]
    if not tbl_ids:
        return [], False

    # Measure azimuthal camera coverage around Pass-1 tabletop normal in world space
    ref_i = tbl_ids[0]
    n_w = T_w_from_cam[ref_i][:3, :3] @ np.asarray(metas[ref_i]["plane_abcd"][:3], dtype=np.float64)
    n_w /= max(1e-9, float(np.linalg.norm(n_w)))
    d_w = float(metas[ref_i]["plane_abcd"][3]) / max(1e-9, float(np.linalg.norm(metas[ref_i]["plane_abcd"][:3]))) - float(np.dot(n_w, T_w_from_cam[ref_i][:3, 3]))

    tmp = np.array([1.0, 0.0, 0.0]) if abs(n_w[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
    u_w = np.cross(tmp, n_w); u_w /= np.linalg.norm(u_w)
    v_w = np.cross(n_w, u_w)

    fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
    h_img, w_img = depth_np[0].shape
    xs_g = np.arange(w_img, dtype=np.float32)[None, :]
    ys_g = np.arange(h_img, dtype=np.float32)[:, None]

    pts_w_list, nrms_w_list, cols_list, cam_positions = [], [], [], []
    for i in reg_ids:
        if masks[i] is None:
            continue
        zm = depth_np[i].astype(np.float32) / float(depth_scale)
        nm = stage2_normals.get(i)
        if nm is None:
            continue
        val = (masks[i] > 0) & (zm >= 0.10) & (zm <= 1.10) & (np.linalg.norm(nm, axis=-1) > 0.5)
        if int(np.count_nonzero(val)) < 100:
            continue
        pc = np.stack([((xs_g - cx) * zm / fx)[val], ((ys_g - cy) * zm / fy)[val], zm[val]], axis=-1).astype(np.float64)
        nc = nm[val].astype(np.float64)
        Tw = T_w_from_cam[i]
        pw = (pc @ Tw[:3, :3].T) + Tw[:3, 3]
        nw = nc @ Tw[:3, :3].T
        pts_w_list.append(pw)
        nrms_w_list.append(nw)
        cols_list.append(color_np[i][val][:, ::-1].astype(np.float64) / 255.0)
        cam_positions.append(Tw[:3, 3])

    if not pts_w_list:
        return [], False

    P_all = np.vstack(pts_w_list)
    N_all = np.vstack(nrms_w_list)
    C_all = np.vstack(cols_list)
    obj_center_w = np.median(P_all, axis=0)

    cam_azs = []
    for cam_pos in cam_positions:
        rel_cam = cam_pos - obj_center_w
        lat_u = float(np.dot(rel_cam, u_w))
        lat_v = float(np.dot(rel_cam, v_w))
        if math.hypot(lat_u, lat_v) >= 0.20 * max(1e-6, float(np.linalg.norm(rel_cam))):
            cam_azs.append(math.degrees(math.atan2(lat_v, lat_u)) % 360.0)
    if len(cam_azs) >= 2:
        cam_azs_s = sorted(cam_azs)
        gaps = [cam_azs_s[k + 1] - cam_azs_s[k] for k in range(len(cam_azs_s) - 1)] + [360.0 - cam_azs_s[-1] + cam_azs_s[0]]
        az_coverage = 360.0 - max(gaps)
    else:
        az_coverage = 0.0
    occupied_sectors = len({int(az // 30.0) % 12 for az in cam_azs})
    need_outer_rev = not (occupied_sectors >= 8 and az_coverage >= 210.0 and len(reg_ids) >= 8)

    # Project into tabletop frame (u_w, v_w, n_w) and solve 2D normal-ray symmetry axis c_xy
    px = P_all @ u_w
    py = P_all @ v_w
    pz = P_all @ n_w + d_w
    nx = N_all @ u_w
    ny = N_all @ v_w
    n_xy = np.hypot(nx, ny)
    H_obj = float(np.percentile(pz, 99.2))
    if H_obj < 0.022 or H_obj > 0.38:
        return [], False

    side = (pz >= 0.14 * H_obj) & (pz <= 0.86 * H_obj) & (n_xy >= 0.58)
    if int(np.count_nonzero(side)) < 120:
        return [], False

    tx = -ny[side] / n_xy[side]
    ty = nx[side] / n_xy[side]
    tk = np.column_stack([tx, ty])
    ps = np.column_stack([px[side], py[side]])
    eigs = np.linalg.eigvalsh((tk.T @ tk) / float(len(tk)))
    if float(eigs.min()) / max(1e-9, float(eigs.max())) < 0.065:
        return [], False

    # Huber IRLS 2D axis intersection (immune to handle rays!)
    w_h = np.ones(len(tk), dtype=np.float64)
    c_xy = np.zeros(2, dtype=np.float64)
    for _ in range(5):
        wt = tk * w_h[:, None]
        c_xy = np.linalg.solve(wt.T @ tk + 1e-8 * np.eye(2), wt.T @ np.sum(tk * ps, axis=1))
        res = np.abs(np.sum(tk * (ps - c_xy[None, :]), axis=1))
        w_h = np.where(res <= 0.0038, 1.0, 0.0038 / np.maximum(res, 1e-6))

    dx_s = ps[:, 0] - c_xy[0]
    dy_s = ps[:, 1] - c_xy[1]
    r_s = np.hypot(dx_s, dy_s)
    d_perp = np.abs(tx * dx_s + ty * dy_s)
    r_med_global = float(np.median(r_s))
    if r_med_global < 0.012 or r_med_global > 0.16 or float(np.median(d_perp)) > max(0.0042, 0.14 * r_med_global):
        return [], False

    # Check slice-wise radial circularity across 12 height bins (allows nonlinear curved r(z)!)
    z_bins = np.linspace(0.10 * H_obj, 0.90 * H_obj, 13)
    slice_stds = []
    for bi in range(12):
        in_b = (pz[side] >= z_bins[bi]) & (pz[side] < z_bins[bi + 1]) & (d_perp <= 0.0048)
        if int(np.count_nonzero(in_b)) >= 12:
            rb = r_s[in_b]
            med_b = float(np.median(rb))
            core_b = rb[np.abs(rb - med_b) <= 0.006]
            if len(core_b) >= 10:
                slice_stds.append(float(np.std(core_b)))
    if len(slice_stds) < 4 or float(np.median(slice_stds)) > max(0.0024, 0.065 * r_med_global):
        return [], False

    # Build smooth meridian profile r(z) across full height [0, H_obj] to isolate body vs handle protrusions
    dx_all = px - c_xy[0]
    dy_all = py - c_xy[1]
    r_all = np.hypot(dx_all, dy_all)
    rad_dot = (dx_all * nx + dy_all * ny) / np.maximum(1e-6, r_all)
    tx_all = (-ny * dx_all + nx * dy_all) / np.maximum(1e-6, n_xy)
    body_cand = (rad_dot > 0.30) & (np.abs(tx_all) <= 0.0055)

    nz_prof = 40
    zg = np.linspace(0.0, H_obj, nz_prof)
    rg = np.full(nz_prof, np.nan, dtype=np.float64)
    for ki, zv in enumerate(zg):
        sb = body_cand & (np.abs(pz - zv) <= 0.0035)
        if int(np.count_nonzero(sb)) >= 10:
            rg[ki] = float(np.median(r_all[sb]))
    ok_g = np.where(np.isfinite(rg))[0]
    if len(ok_g) < 5:
        return [], False
    r_prof = np.interp(np.arange(nz_prof), ok_g, rg[ok_g])

    # Separate axisymmetric outer body/rim/base vs concave inner cavity surfels
    r_exp = np.interp(np.clip(pz, 0.0, H_obj), zg, r_prof)
    is_sym_body = (r_all <= r_exp + 0.0055)
    is_inner_surf = (
        (pz > 0.003)
        & (pz < H_obj - 0.003)
        & (r_all < r_exp - 0.0022)
        & ((rad_dot < -0.35) | ((N_all @ n_w) > 0.70))
    )
    inner_sectors = 0
    if int(np.count_nonzero(is_inner_surf)) >= 35:
        az_in = np.degrees(np.arctan2(dy_all[is_inner_surf], dx_all[is_inner_surf])) % 360.0
        inner_sectors = len({int(a // 30.0) % 12 for a in az_in})
    need_inner_rev = (int(np.count_nonzero(is_inner_surf)) >= 35) and (inner_sectors < 9)

    if not need_outer_rev and not need_inner_rev:
        return [], False

    axis_pt_w = c_xy[0] * u_w + c_xy[1] * v_w - d_w * n_w
    virtual_surfels: List[dict] = []

    if need_outer_rev:
        outer_mask = is_sym_body & (~is_inner_surf)
        if int(np.count_nonzero(outer_mask)) >= 150:
            P_body, N_body, C_body = P_all[outer_mask], N_all[outer_mask], C_all[outer_mask]
            if len(P_body) > 9000:
                step = len(P_body) // 9000
                P_body, N_body, C_body = P_body[::step], N_body[::step], C_body[::step]
            for deg in range(30, 360, 30):
                R_rot = SciR.from_rotvec(math.radians(deg) * n_w).as_matrix()
                p_rot = ((P_body - axis_pt_w) @ R_rot.T) + axis_pt_w
                n_rot = N_body @ R_rot.T
                virtual_surfels.append({"pts": p_rot, "nrms": n_rot, "cols": C_body, "kind": "outer"})

    if need_inner_rev:
        P_in, N_in, C_in = P_all[is_inner_surf], N_all[is_inner_surf], C_all[is_inner_surf]
        if len(P_in) > 5000:
            step = len(P_in) // 5000
            P_in, N_in, C_in = P_in[::step], N_in[::step], C_in[::step]
        for deg in range(30, 360, 30):
            R_rot = SciR.from_rotvec(math.radians(deg) * n_w).as_matrix()
            p_rot = ((P_in - axis_pt_w) @ R_rot.T) + axis_pt_w
            n_rot = N_in @ R_rot.T
            virtual_surfels.append({"pts": p_rot, "nrms": n_rot, "cols": C_in, "kind": "inner"})

    if not virtual_surfels:
        return [], False

    print(
        f"   [Stage 3] Symmetry completion (outer_rev={need_outer_rev}, inner_rev={need_inner_rev}, "
        f"az={az_coverage:.0f} deg, inner_sectors={inner_sectors}/12) -> synthesized {len(virtual_surfels)} virtual sets."
    )
    return virtual_surfels, True


def estimate_multicue_poses(
    color_np: List[np.ndarray],
    depth_np: List[np.ndarray],
    stage2_normals: Dict[int, np.ndarray],
    masks: List[Optional[np.ndarray]],
    metas: List[dict],
    K: np.ndarray,
    K_o3d,
    depth_scale: float,
    valid_ids: List[int],
    device: torch.device,
    helper_fns: dict,
    cuboid_prior_info: Optional[dict] = None,
) -> Tuple[Dict[int, np.ndarray], List[int], List[dict], dict]:
    """Unified Stage-3 Multi-Cue 6-DoF Pose Estimator & Cross-Pass Merger."""
    try:
        o3d.utility.random.seed(42)
    except AttributeError:
        pass
    t0 = time.perf_counter()
    n_kf = len(color_np)
    make_cloud = helper_fns["make_o3d_cloud"]
    extract_stage2_sp = helper_fns["extract_and_match_stage2"]
    refine_pair_icp = helper_fns["refine_pair_icp"]
    mean_nn_col_err = helper_fns["mean_nn_color_error"]
    proj_surf_score = helper_fns["projective_surface_score"]
    solve_geom_pair = helper_fns["solve_geometric_pair_6dof"]
    solve_comp_pgo = helper_fns["solve_component_pgo"]
    merge_flip_fpfh = helper_fns["merge_component_by_flip_and_fpfh"]
    solve_kabsch = helper_fns["solve_kabsch"]
    ransac_kabsch = helper_fns["ransac_kabsch_3d"]

    pcds_obj = [
        make_cloud(color_np[i], depth_np[i], K_o3d, depth_scale, masks[i], False, voxel=0.0022)
        if masks[i] is not None else None
        for i in range(n_kf)
    ]

    # Fast-path global Pose-Prior initialization for multi-face planar cuboids (>=50% views, >=3 faces):
    # preserves exact metric geometry through Stage 4 (CSG+BA) and Stage 5 (Hybrid B-Rep) without 90-deg aliasing.
    if cuboid_prior_info is not None:
        c_poses = cuboid_prior_info.get("poses_c2w", {})
        if (
            len(c_poses) >= max(4, int(0.32 * len(valid_ids)))
            and len(cuboid_prior_info.get("faces_observed", [])) >= 3
            and float(cuboid_prior_info.get("med_inlier", 0.0)) >= 0.88
        ):
            T_w_from_cam = {
                k: np.asarray(T, dtype=np.float64).copy()
                for k, T in c_poses.items()
                if k in valid_ids and pcds_obj[k] is not None and len(pcds_obj[k].points) >= 40
            }
            reg_ids = sorted(T_w_from_cam.keys())
            ext_m = np.asarray(cuboid_prior_info.get("extents_m", [0.1, 0.1, 0.1]), dtype=np.float64)
            H_half = np.maximum(0.5 * ext_m, 1e-4)
            half_lim = H_half + 0.007
            for k in list(reg_ids):
                pts_k = np.asarray(pcds_obj[k].points)
                pts_w = (pts_k @ T_w_from_cam[k][:3, :3].T) + T_w_from_cam[k][:3, 3]
                in_box_mask = np.all(np.abs(pts_w) <= half_lim[None, :], axis=1)
                rel_inf = np.max(np.abs(pts_w) / H_half[None, :], axis=1)
                if len(T_w_from_cam) > 6 and (
                    float(np.mean(in_box_mask)) < 0.94 or float(np.mean(rel_inf < 0.78)) > 0.08
                ):
                    T_w_from_cam.pop(k, None)
                    continue
                if int(np.count_nonzero(in_box_mask)) >= 40:
                    p02 = np.percentile(pts_w[in_box_mask], 2, axis=0)
                    p98 = np.percentile(pts_w[in_box_mask], 98, axis=0)
                    for ax in (0, 1, 2):
                        span_a = float(p98[ax] - p02[ax])
                        ext_a = float(ext_m[ax])
                        if 0.84 * ext_a <= span_a <= 1.14 * ext_a:
                            shift_a = float(np.clip(-0.5 * (p02[ax] + p98[ax]), -0.008, 0.008))
                        elif p98[ax] > 0.25 * ext_a and p02[ax] > -0.20 * ext_a:
                            shift_a = float(np.clip(0.5 * ext_a - p98[ax], -0.008, 0.008))
                        elif p02[ax] < -0.25 * ext_a and p98[ax] < 0.20 * ext_a:
                            shift_a = float(np.clip(-0.5 * ext_a - p02[ax], -0.008, 0.008))
                        else:
                            shift_a = 0.0
                        T_w_from_cam[k][ax, 3] += shift_a

            reg_ids = sorted(T_w_from_cam.keys())
            if len(reg_ids) >= 4:
                crop_lim = 0.5 * ext_m + 0.003
                cropped_pcds: Dict[int, o3d.geometry.PointCloud] = {}
                model_pcd = o3d.geometry.PointCloud()
                for k in reg_ids:
                    pts_k = np.asarray(pcds_obj[k].points)
                    T0_k = T_w_from_cam[k]
                    pts_w = (pts_k @ T0_k[:3, :3].T) + T0_k[:3, 3]
                    rel_after = np.max(np.abs(pts_w) / H_half[None, :], axis=1)
                    in_box = np.nonzero(np.all(np.abs(pts_w) <= crop_lim[None, :], axis=1) & (rel_after >= 0.78))[0]
                    if len(in_box) >= 40:
                        pc_crop = pcds_obj[k].select_by_index(in_box.tolist())
                    else:
                        pc_crop = o3d.geometry.PointCloud(pcds_obj[k])
                    cropped_pcds[k] = pc_crop
                    if len(in_box) >= 40:
                        pc_w = o3d.geometry.PointCloud(pc_crop)
                        pc_w.transform(T0_k)
                        model_pcd += pc_w
                model_pcd = model_pcd.voxel_down_sample(0.0022)
                if len(model_pcd.points) >= 80:
                    model_pcd.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=0.010, max_nn=30))
                    crit_p = o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=15)
                    pt2pl = o3d.pipelines.registration.TransformationEstimationPointToPlane()
                    for k in reg_ids[1:]:
                        T0_k = T_w_from_cam[k]
                        pc_src = cropped_pcds[k]
                        if len(pc_src.points) < 40:
                            continue
                        try:
                            res_icp = o3d.pipelines.registration.registration_icp(
                                pc_src, model_pcd, 0.008, T0_k, pt2pl, crit_p
                            )
                            T_new = np.asarray(res_icp.transformation, dtype=np.float64)
                            rcos = 0.5 * (float(np.trace(T0_k[:3, :3].T @ T_new[:3, :3])) - 1.0)
                            if (
                                res_icp.fitness >= 0.45
                                and np.linalg.norm(T_new[:3, 3] - T0_k[:3, 3]) <= 0.004
                                and rcos >= math.cos(math.radians(2.5))
                            ):
                                T_w_from_cam[k] = T_new
                        except Exception:
                            pass
                cuboid_virtual_surfels: List[dict] = []
                if (
                    len(cuboid_prior_info.get("faces_observed", [])) >= 5
                    and float(cuboid_prior_info.get("med_inlier", 0.0)) >= 0.88
                ):
                    pw_l, cw_l = [], []
                    for k in reg_ids:
                        pc_k = cropped_pcds.get(k)
                        if pc_k is None or len(pc_k.points) == 0:
                            continue
                        Tk = T_w_from_cam[k]
                        pk = (np.asarray(pc_k.points) @ Tk[:3, :3].T) + Tk[:3, 3]
                        ck = np.asarray(pc_k.colors) if len(pc_k.colors) == len(pc_k.points) else np.full((len(pk), 3), 0.5)
                        pw_l.append(pk)
                        cw_l.append(ck)
                    if pw_l:
                        all_pw = np.vstack(pw_l)
                        all_cw = np.vstack(cw_l)
                        if len(all_pw) >= 40:
                            all_tree = cKDTree(all_pw)
                            v_pts_l, v_nrm_l, v_col_l = [], [], []
                            for ax in (0, 1, 2):
                                u_ax, v_ax = [a for a in (0, 1, 2) if a != ax]
                                u_vals = np.arange(-H_half[u_ax] + 0.0010, H_half[u_ax] - 0.0005, 0.0020)
                                v_vals = np.arange(-H_half[v_ax] + 0.0010, H_half[v_ax] - 0.0005, 0.0020)
                                if len(u_vals) == 0 or len(v_vals) == 0:
                                    continue
                                gu, gv = np.meshgrid(u_vals, v_vals, indexing="ij")
                                g_uv = np.column_stack([gu.ravel(), gv.ravel()])
                                for sgn in (-1.0, 1.0):
                                    near_f = (
                                        (np.abs(all_pw[:, ax] - sgn * H_half[ax]) <= 0.0042)
                                        & (np.abs(all_pw[:, u_ax]) <= H_half[u_ax] + 0.002)
                                        & (np.abs(all_pw[:, v_ax]) <= H_half[v_ax] + 0.002)
                                    )
                                    if int(np.count_nonzero(near_f)) >= 10:
                                        obs_tree_2d = cKDTree(all_pw[near_f][:, [u_ax, v_ax]])
                                        d2d, _ = obs_tree_2d.query(g_uv, k=1)
                                        miss = d2d > 0.0028
                                    else:
                                        miss = np.ones(len(g_uv), dtype=bool)
                                    if not np.any(miss):
                                        continue
                                    g_miss = g_uv[miss]
                                    p_ax = (
                                        float(np.clip(np.median(all_pw[near_f, ax]), sgn * H_half[ax] - 0.0012, sgn * H_half[ax] + 0.0012))
                                        if int(np.count_nonzero(near_f)) >= 30
                                        else float(sgn * H_half[ax])
                                    )
                                    pts_f = np.zeros((len(g_miss), 3), dtype=np.float64)
                                    pts_f[:, ax] = p_ax
                                    pts_f[:, u_ax] = g_miss[:, 0]
                                    pts_f[:, v_ax] = g_miss[:, 1]
                                    nrms_f = np.zeros((len(g_miss), 3), dtype=np.float64)
                                    nrms_f[:, ax] = sgn
                                    if int(np.count_nonzero(near_f)) >= 30:
                                        _, nn_f = cKDTree(all_pw[near_f]).query(pts_f, k=1)
                                        cols_f = all_cw[near_f][nn_f]
                                    else:
                                        _, nn_f = all_tree.query(pts_f, k=1)
                                        cols_f = all_cw[nn_f]
                                    v_pts_l.append(pts_f)
                                    v_nrm_l.append(nrms_f)
                                    v_col_l.append(cols_f)
                            if v_pts_l:
                                cuboid_virtual_surfels.append({
                                    "kind": "cuboid_prior",
                                    "pts": np.vstack(v_pts_l),
                                    "nrms": np.vstack(v_nrm_l),
                                    "cols": np.vstack(v_col_l),
                                })

                passes_merged = sorted({metas[k]["pass_id"] for k in reg_ids})
                diag = {
                    "edges_total": len(reg_ids),
                    "cuboid_prior_edges": len(reg_ids),
                    "line_rigidity_edges": 0,
                    "loftr_edges": 0,
                    "registered_keyframes": len(reg_ids),
                    "passes_merged": passes_merged,
                    "symmetry_virtual_sectors": 0,
                    "used_symmetry_completion": bool(cuboid_virtual_surfels),
                    "cuboid_extents_m": ext_m.tolist(),
                    "elapsed_sec": round(time.perf_counter() - t0, 2),
                }
                print(
                    f"   [Stage 3] Used verified Cuboid Pose-Prior ({len(reg_ids)}/{n_kf} views across "
                    f"{len(cuboid_prior_info['faces_observed'])} faces) in {diag['elapsed_sec']:.2f}s"
                )
                return T_w_from_cam, passes_merged, cuboid_virtual_surfels, diag

    # 1. SuperPoint + LightGlue + Coaster Ring
    _, pass_scene_anchored, eval_pair, colorful_flags = extract_stage2_sp(
        color_np, depth_np, masks, metas, K, depth_scale, pcds_obj, device
    )
    pcds_scene = [
        make_cloud(color_np[i], depth_np[i], K_o3d, depth_scale, masks[i], True, voxel=0.003)
        if (masks[i] is not None and pass_scene_anchored.get(metas[i]["pass_id"], False)) else None
        for i in range(n_kf)
    ]

    # Prebuild projective & structural cache with Curvature-Adaptive Volumetric Center (no 0.82*w_lat inflation!)
    geom_cache = {}
    lines_cache: Dict[int, List[dict]] = {}
    eroded_masks: List[Optional[np.ndarray]] = [None] * n_kf
    dil_k = np.ones((9, 9), np.uint8)
    fx_k, fy_k, cx_k, cy_k = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])

    for idx in valid_ids:
        m_i = (masks[idx] > 0).astype(np.uint8)
        er = cv2.erode(m_i, np.ones((5, 5), np.uint8), iterations=1)
        eroded_masks[idx] = er if int(np.count_nonzero(er)) >= 150 else m_i
        nrm_map_i = stage2_normals.get(idx)
        if nrm_map_i is None:
            nrm_map_i = helper_fns["compute_cam_normal_map"](depth_np[idx], m_i, fx_k, fy_k, cx_k, cy_k, depth_scale)

        lines_cache[idx] = _extract_3d_structural_lines(color_np[idx], depth_np[idx], nrm_map_i, m_i, K, depth_scale)

        if pcds_obj[idx] is None or len(pcds_obj[idx].points) < 40:
            continue
        pc_m = pcds_obj[idx].voxel_down_sample(0.0025)
        pc_m.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=0.010, max_nn=30))
        pc_m.orient_normals_towards_camera_location(np.zeros(3, dtype=np.float64))
        pc_c = pc_m.voxel_down_sample(0.0040)
        pc_c.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=0.014, max_nn=30))
        pc_c.orient_normals_towards_camera_location(np.zeros(3, dtype=np.float64))
        pts_c = np.asarray(pc_c.points)
        nrms_c = np.asarray(pc_c.normals)
        c_vol = estimate_adaptive_volumetric_center_3d(
            pts_c, nrms_c, metas[idx]["has_table"], metas[idx]["plane_abcd"],
            obb_hint=metas[idx].get("obb_half_extents"),
        )
        mdil = cv2.dilate(m_i, dil_k, iterations=1)
        dm = depth_np[idx].astype(np.float32) / float(depth_scale)
        fpfh_c = None
        if len(pts_c) >= 40:
            try:
                fpfh_c = o3d.pipelines.registration.compute_fpfh_feature(
                    pc_c, o3d.geometry.KDTreeSearchParamHybrid(radius=0.018, max_nn=50)
                )
            except Exception:
                fpfh_c = None
        geom_cache[idx] = (pc_c, pc_m, pts_c, nrms_c, c_vol, mdil, m_i, dm, nrm_map_i, fpfh_c)

    edges: List[Tuple[int, int, np.ndarray, float]] = []
    cross_pass_fallbacks: List[Tuple[int, int, int, np.ndarray]] = []

    def _validate_and_refine_object_edge(i: int, j: int, T_init: np.ndarray, base_w: float) -> bool:
        if i not in geom_cache or j not in geom_cache or pcds_obj[i] is None or pcds_obj[j] is None:
            return False
        T_ref, fit, icp_rmse = refine_pair_icp(pcds_obj[i], pcds_obj[j], T_init, colorful_flags[i] or colorful_flags[j])
        if fit < 0.16 or icp_rmse > 0.0075:
            return False
        if (colorful_flags[i] or colorful_flags[j]) and mean_nn_col_err(pcds_obj[i], pcds_obj[j], T_ref, 0.006) > 0.22:
            return False
        _, pc_mi, _, _, _, md_i, mk_i, dm_i, nm_i, _ = geom_cache[i]
        _, pc_mj, _, _, _, md_j, mk_j, dm_j, nm_j, _ = geom_cache[j]
        rf_ab, cf_ab, vl_ab, _ = proj_surf_score(
            np.asarray(pc_mi.points), np.asarray(pc_mi.normals), T_ref, md_j, mk_j, dm_j, nm_j, K, 0.008, 0.48
        )
        rf_ba, cf_ba, vl_ba, _ = proj_surf_score(
            np.asarray(pc_mj.points), np.asarray(pc_mj.normals), np.linalg.inv(T_ref), md_i, mk_i, dm_i, nm_i, K, 0.008, 0.48
        )
        if 0.5 * (rf_ab + rf_ba) >= 0.53 and max(vl_ab, vl_ba) <= 0.040 and 0.5 * (cf_ab + cf_ba) <= 0.068:
            if metas[i]["pass_id"] == metas[j]["pass_id"]:
                edges.append((i, j, T_ref, base_w * fit))
            else:
                cross_pass_fallbacks.append((int(round(base_w)), i, j, T_ref))
            return True
        return False

    # 2. Evaluate Sparse LightGlue pairs
    for i in valid_ids:
        for j in valid_ids:
            if j <= i:
                continue
            same_pass = metas[i]["pass_id"] == metas[j]["pass_id"]
            if same_pass:
                T_ji, n_inl, _, used_scene = eval_pair(i, j, force_obj_only=False, min_inl=6)
                if T_ji is not None:
                    if used_scene:
                        T_ref, fit, icp_rmse = refine_pair_icp(
                            pcds_scene[i], pcds_scene[j], T_ji, colorful_flags[i] or colorful_flags[j]
                        )
                        ev_obj = o3d.pipelines.registration.evaluate_registration(pcds_obj[i], pcds_obj[j], 0.008, T_ref)
                        if fit >= 0.16 and icp_rmse <= 0.0075 and ev_obj.fitness >= 0.25:
                            edges.append((i, j, T_ref, float(n_inl) * fit))
                    else:
                        _validate_and_refine_object_edge(i, j, T_ji, float(n_inl))
            else:
                T_soft, n_inl, _, _ = eval_pair(i, j, force_obj_only=True, min_inl=5)
                if T_soft is not None:
                    cross_pass_fallbacks.append((n_inl, i, j, T_soft))

    existing_pairs = {(min(e[0], e[1]), max(e[0], e[1])) for e in edges}

    # 3. Inject Cuboid Pose Priors as verified soft graph edges (never overwriting real geometry!)
    cuboid_edges_added = 0
    if cuboid_prior_info is not None and "poses_c2w" in cuboid_prior_info:
        c_poses = cuboid_prior_info["poses_c2w"]
        c_keys = sorted(k for k in c_poses.keys() if k in geom_cache)
        for idx_a, a in enumerate(c_keys):
            for b in c_keys[idx_a + 1 :]:
                if (a, b) in existing_pairs:
                    continue
                # T_cam_b_from_cam_a = inv(T_w_from_cam_b) @ T_w_from_cam_a
                T_ba_prior = np.linalg.inv(c_poses[b]) @ c_poses[a]
                if _validate_and_refine_object_edge(a, b, T_ba_prior, 32.0):
                    existing_pairs.add((a, b))
                    cuboid_edges_added += 1

    # 4. EMAP 3D Structural Line-Rigidity & Kornia LoFTR Semi-Dense Rescue on unlinked pairs
    missing_pairs = []
    loftr_cands = []
    for pid in sorted({metas[i]["pass_id"] for i in valid_ids}):
        p_ids = [i for i in valid_ids if metas[i]["pass_id"] == pid]
        cand_p = list(zip(p_ids[:-1], p_ids[1:])) + list(zip(p_ids[:-2], p_ids[2:]))
        if len(p_ids) >= 4:
            cand_p.append((p_ids[-1], p_ids[0]))
        for a, b in cand_p:
            pair_k = (min(a, b), max(a, b))
            if pair_k not in existing_pairs:
                missing_pairs.append((a, b))
                # Guard against stationary-camera + stationary-lamp shading lock on smooth white bodies
                allow_loftr = pass_scene_anchored.get(pid, False) or colorful_flags[a] or colorful_flags[b]
                if allow_loftr:
                    loftr_cands.append(pair_k)

    line_edges_added = 0
    for a, b in list(missing_pairs):
        pair_k = (min(a, b), max(a, b))
        if pair_k in existing_pairs:
            continue
        T_line = _match_3d_line_pairs_rigidity(lines_cache.get(a, []), lines_cache.get(b, []), solve_kabsch)
        if T_line is not None and _validate_and_refine_object_edge(a, b, T_line, 24.0):
            existing_pairs.add(pair_k)
            line_edges_added += 1

    loftr_cands = [pk for pk in dict.fromkeys(loftr_cands) if pk not in existing_pairs]
    loftr_edges_added = 0
    if loftr_cands:
        loftr_res = _match_pairs_kornia_loftr(
            loftr_cands, color_np, depth_np, eroded_masks, K, depth_scale, ransac_kabsch, device
        )
        for (a, b), (T_lf, n_inl, _) in loftr_res.items():
            rot_deg = math.degrees(math.acos(float(np.clip(0.5 * (np.trace(T_lf[:3, :3]) - 1.0), -1.0, 1.0))))
            if (not pass_scene_anchored.get(metas[a]["pass_id"], False)) and (not colorful_flags[a]) and rot_deg < 6.0:
                continue
            if _validate_and_refine_object_edge(a, b, T_lf, float(n_inl)):
                existing_pairs.add((min(a, b), max(a, b)))
                loftr_edges_added += 1

    # 5. Geometric 6-DoF Fallback (upgraded with 60 Icosahedron SO(3) seeds for Handheld has_table==False!)
    consec_set = set()
    for pid in sorted({metas[i]["pass_id"] for i in valid_ids}):
        p_ids = [i for i in valid_ids if metas[i]["pass_id"] == pid]
        consec_set.update(zip(p_ids[:-1], p_ids[1:]))

    for a, b in missing_pairs:
        pair_k = (min(a, b), max(a, b))
        if pair_k in existing_pairs or a not in geom_cache or b not in geom_cache:
            continue
        is_consec = (a, b) in consec_set
        if not (metas[a].get("has_table", False) or metas[b].get("has_table", False)):
            # Handheld SO(3) Icosahedron 60-seed sweep
            pc_ca, pc_ma, pts_ca, nrms_ca, c_a, md_a, mk_a, dm_a, nm_a, _ = geom_cache[a]
            pc_cb, pc_mb, pts_cb, nrms_cb, c_b, md_b, mk_b, dm_b, nm_b, _ = geom_cache[b]
            best_so3, best_sc = None, -1e9
            crit_q = o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=10)
            pt2pl = o3d.pipelines.registration.TransformationEstimationPointToPlane()
            for R_s in SO3_SEEDS_60:
                T_s = np.eye(4, dtype=np.float64); T_s[:3, :3] = R_s; T_s[:3, 3] = c_b - R_s @ c_a
                rf1, cf1, vl1, _ = proj_surf_score(pts_ca, nrms_ca, T_s, md_b, mk_b, dm_b, nm_b, K, 0.014, 0.40)
                if rf1 < 0.34 or vl1 > 0.08:
                    continue
                try:
                    r_icp = o3d.pipelines.registration.registration_icp(pc_ca, pc_cb, 0.018, T_s, pt2pl, crit_q)
                    if r_icp.fitness >= 0.16 and rf1 - 3.0 * cf1 - 4.0 * vl1 > best_sc:
                        best_sc = rf1 - 3.0 * cf1 - 4.0 * vl1
                        best_so3 = np.asarray(r_icp.transformation, dtype=np.float64)
                except Exception:
                    continue
            if best_so3 is not None and _validate_and_refine_object_edge(a, b, best_so3, 22.0):
                existing_pairs.add(pair_k)
                continue

        T_geo, g_fit, _, is_ambig = solve_geom_pair(
            a, b, geom_cache, metas, K, colorful_flags[a] or colorful_flags[b], allow_ambiguous=is_consec
        )
        if T_geo is not None:
            edges.append((a, b, T_geo, (5.0 if is_ambig else 28.0) * g_fit))
            existing_pairs.add(pair_k)

    # 6. Component PGO + Cross-Pass Merger with 3D Convex-Hull Resting Facet Seeds
    adj_set = {i: set() for i in valid_ids}
    for i, j, _, _ in edges:
        adj_set[i].add(j); adj_set[j].add(i)

    visited, components = set(), []
    for i in valid_ids:
        if i in visited:
            continue
        comp, q = [], deque([i])
        visited.add(i)
        while q:
            u = q.popleft(); comp.append(u)
            for v in adj_set[u]:
                if v not in visited:
                    visited.add(v); q.append(v)
        components.append(sorted(comp))

    components.sort(key=lambda c: (0 if any(metas[k]["pass_id"] == 1 for k in c) else 1, -len(c), min(metas[k]["pass_id"] for k in c)))
    comp_poses_list = [solve_comp_pgo(c, edges, pcds_scene, pcds_obj, pass_scene_anchored) for c in components]

    T_w_from_cam: Dict[int, np.ndarray] = dict(comp_poses_list[0])
    base_cloud = o3d.geometry.PointCloud()
    for k in components[0]:
        pc = o3d.geometry.PointCloud(pcds_obj[k]); pc.transform(T_w_from_cam[k]); base_cloud += pc

    passes_merged = sorted({metas[k]["pass_id"] for k in components[0]})
    for c_idx in range(1, len(components)):
        comp = components[c_idx]
        comp_pids = {metas[k]["pass_id"] for k in comp}
        is_same_pass_singleton = (len(comp) < 2 and len(valid_ids) > 4 and comp_pids.issubset(set(passes_merged)))
        if is_same_pass_singleton and c_idx >= 8:
            continue
        sub_poses = comp_poses_list[c_idx]
        sub_cloud = o3d.geometry.PointCloud()
        for k in comp:
            pc = o3d.geometry.PointCloud(pcds_obj[k]); pc.transform(sub_poses[k]); sub_cloud += pc

        cross_pass_fallbacks.sort(key=lambda x: -x[0])
        fb_list: List[np.ndarray] = []
        comp0_set = set(T_w_from_cam.keys())
        comp_set = set(comp)

        # Include Cuboid cross-pass pose priors if available
        if cuboid_prior_info is not None and "poses_c2w" in cuboid_prior_info:
            cp = cuboid_prior_info["poses_c2w"]
            shared0 = [k for k in comp0_set if k in cp]
            shared2 = [k for k in comp_set if k in cp]
            if shared0 and shared2:
                k0, k2 = shared0[0], shared2[0]
                fb_list.append(T_w_from_cam[k0] @ np.linalg.inv(cp[k0]) @ cp[k2] @ np.linalg.inv(sub_poses[k2]))

        for _, fi, fj, T_j_from_i in cross_pass_fallbacks:
            if fi in comp0_set and fj in comp_set:
                fb_list.append(T_w_from_cam[fi] @ np.linalg.inv(T_j_from_i) @ np.linalg.inv(sub_poses[fj]))
            elif fj in comp0_set and fi in comp_set:
                fb_list.append(T_w_from_cam[fj] @ T_j_from_i @ np.linalg.inv(sub_poses[fi]))
            if len(fb_list) >= 10:
                break

        p1_tbl = [k for k in components[0] if metas[k]["has_table"]]
        p2_tbl = [k for k in comp if metas[k]["has_table"]]
        plane1_w, plane2_s = None, None
        pts_b_arr = np.asarray(base_cloud.points)
        pts_s_arr = np.asarray(sub_cloud.points)

        if p1_tbl and len(pts_b_arr) >= 40 and len(pts_s_arr) >= 40:
            k1 = p1_tbl[0]
            T1 = T_w_from_cam[k1]
            abcd1 = metas[k1]["plane_abcd"]
            n1 = T1[:3, :3] @ abcd1[:3]
            nn1 = max(1e-9, float(np.linalg.norm(n1)))
            n1 /= nn1
            d1_w = float(abcd1[3]) / nn1 - float(np.dot(n1, T1[:3, 3]))
            H1 = max(0.015, float(np.percentile(pts_b_arr @ n1 + d1_w, 99.5)))
            plane1_w = (n1, d1_w, H1)

            if p2_tbl:
                k2 = p2_tbl[0]
                T2 = sub_poses[k2]
                abcd2 = metas[k2]["plane_abcd"]
                n2 = T2[:3, :3] @ abcd2[:3]
                nn2 = max(1e-9, float(np.linalg.norm(n2)))
                n2 /= nn2
                d2_s = float(abcd2[3]) / nn2 - float(np.dot(n2, T2[:3, 3]))
                H2 = max(0.015, float(np.percentile(pts_s_arr @ n2 + d2_s, 99.5)))
                plane2_s = (n2, d2_s, H2)

                # Standard 180-deg flip seeds
                H_est = 0.5 * (H1 + H2) if abs(H1 - H2) <= 0.010 else max(H1, H2)
                v_f = np.cross(n2, -n1)
                s_f = float(np.linalg.norm(v_f))
                c_f = float(np.dot(n2, -n1))
                if s_f > 1e-5:
                    R_flip_up = SciR.from_rotvec(math.atan2(s_f, c_f) * (v_f / s_f)).as_matrix()
                elif c_f < -0.99:
                    perp = np.array([1.0, 0.0, 0.0]) if abs(n2[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
                    ax_p = np.cross(n2, perp); ax_p /= np.linalg.norm(ax_p)
                    R_flip_up = SciR.from_rotvec(math.pi * ax_p).as_matrix()
                else:
                    R_flip_up = np.eye(3)
                c1_pt = 0.5 * (pts_b_arr.min(axis=0) + pts_b_arr.max(axis=0))
                c2_pt = 0.5 * (pts_s_arr.min(axis=0) + pts_s_arr.max(axis=0))
                p2_on_tbl = c2_pt - (float(np.dot(n2, c2_pt)) + d2_s) * n2
                for yaw_deg in range(0, 360, 15):
                    R_h = SciR.from_rotvec(math.radians(yaw_deg) * n1).as_matrix() @ R_flip_up
                    t_lat = c1_pt - R_h @ c2_pt
                    t_lat -= float(np.dot(n1, t_lat)) * n1
                    h_cur = float(np.dot(n1, R_h @ p2_on_tbl) + d1_w)
                    T_h = np.eye(4, dtype=np.float64); T_h[:3, :3] = R_h; T_h[:3, 3] = t_lat + (H_est - h_cur) * n1
                    fb_list.append(T_h)

            # 3D Convex-Hull resting facet seeds + Side-Laying 90+-alpha axisymmetric tangent seeds
            n2_for_hull = plane2_s[0] if plane2_s is not None else None
            fb_list.extend(_generate_convex_hull_resting_seeds(pts_s_arr, pts_b_arr, n1, d1_w, max_facets=6, n2_s=n2_for_hull))
            if plane2_s is not None:
                if not base_cloud.has_normals():
                    base_cloud.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=0.012, max_nn=30))
                if not sub_cloud.has_normals():
                    sub_cloud.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=0.012, max_nn=30))
                fb_list.extend(_generate_side_laying_axisymmetric_seeds(
                    pts_s_arr, np.asarray(sub_cloud.normals),
                    pts_b_arr, np.asarray(base_cloud.normals),
                    n1, d1_w, plane2_s[0], plane2_s[1],
                ))

        T_base_from_sub, m_fit, m_rmse = merge_flip_fpfh(
            base_cloud, sub_cloud, fb_list, plane1_w=plane1_w, plane2_s=plane2_s
        )
        if T_base_from_sub is not None and (not is_same_pass_singleton or (m_fit >= 0.58 and m_rmse <= 0.0038)):
            print(f"   [Stage 3] Merged secondary component ({len(comp)} views): fitness={m_fit:.3f}, rmse={m_rmse*1000:.2f}mm")
            for k in comp:
                T_w_from_cam[k] = T_base_from_sub @ sub_poses[k]
                pc = o3d.geometry.PointCloud(pcds_obj[k]); pc.transform(T_w_from_cam[k]); base_cloud += pc
                passes_merged.append(metas[k]["pass_id"])

    passes_merged = sorted(set(passes_merged))
    reg_ids = sorted(T_w_from_cam.keys())

    # 7. Protrusion-safe Symmetry-Completed Virtual Surfels for sparse stationary axisymmetric scans
    virtual_surfels, used_sym_completion = _build_protrusion_safe_virtual_surfels(
        reg_ids, T_w_from_cam, color_np, depth_np, stage2_normals, masks, metas, K, depth_scale
    )

    diag = {
        "edges_total": len(edges),
        "cuboid_prior_edges": cuboid_edges_added,
        "line_rigidity_edges": line_edges_added,
        "loftr_edges": loftr_edges_added,
        "registered_keyframes": len(reg_ids),
        "passes_merged": passes_merged,
        "symmetry_virtual_sectors": len(virtual_surfels),
        "used_symmetry_completion": used_sym_completion,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    print(
        f"   [Stage 3] Registered {len(reg_ids)}/{n_kf} views in {diag['elapsed_sec']:.2f}s "
        f"(edges={len(edges)}, line3d={line_edges_added}, loftr={loftr_edges_added}, cub_prior={cuboid_edges_added})"
    )
    return T_w_from_cam, passes_merged, virtual_surfels, diag
