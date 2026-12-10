#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Export and verify simulated deep-cavity meshes using real Zero2CAD v3 Stage 3/4/5 modules."""

import math
import os
import sys
from typing import Dict, List, Tuple

import cv2
import numpy as np
import open3d as o3d
from scipy.spatial.transform import Rotation as SciR
import torch

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
_RECON_DIR = os.path.join(_ROOT, "python", "reconstruction")
_CAD_DIR = os.path.join(_ROOT, "python", "cad_postprocess")
for _p in (_RECON_DIR, _CAD_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import v2_env  # noqa: F401
import multicue_pose_estimator as mpe
import smart_multiview_builder as smb
import surfel_pose_ba as spb
from crystallize_cad import canonicalize_area_weighted, crystallize_mesh_hybrid


def _build_colored_cup_scene(
    r_bot: float,
    r_top: float,
    h_cup: float,
    wall_t: float,
    z_floor: float,
    outer_bgr: Tuple[int, int, int],
    inner_bgr: Tuple[int, int, int],
) -> Tuple[o3d.t.geometry.RaycastingScene, float]:
    alpha_taper = math.atan2(r_top - r_bot, h_cup)
    prof: List[List[float]] = [[frac * r_bot, 0.0] for frac in np.linspace(0.0, 1.0, 16, endpoint=False)]
    for z_v in np.linspace(0.0, h_cup, 42):
        prof.append([r_bot + (r_top - r_bot) * (z_v / h_cup), z_v])
    for a_l in np.linspace(0.0, math.pi, 7)[1:-1]:
        r_m = r_top - 0.5 * wall_t
        prof.append([r_m + 0.5 * wall_t * math.cos(a_l), h_cup + 0.5 * wall_t * math.sin(a_l)])
    for z_v in np.linspace(h_cup, z_floor, 40):
        prof.append([r_bot + (r_top - r_bot) * (z_v / h_cup) - wall_t, z_v])
    r_fl = r_bot + (r_top - r_bot) * (z_floor / h_cup) - wall_t
    for frac in np.linspace(1.0, 0.0, 16):
        prof.append([frac * r_fl, z_floor])

    gt_mesh = smb._revolve_closed_profile_mesh(np.asarray(prof, dtype=np.float64), n_seg=128)
    _ = (outer_bgr, inner_bgr)
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(gt_mesh))
    return scene, alpha_taper


def _look_at_c2w(cam_pos: np.ndarray, target: np.ndarray, up: np.ndarray) -> np.ndarray:
    z_ax = target - cam_pos
    z_ax /= np.linalg.norm(z_ax)
    x_ax = np.cross(z_ax, up)
    x_ax /= np.linalg.norm(x_ax)
    y_ax = np.cross(z_ax, x_ax)
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = np.column_stack([x_ax, y_ax, z_ax])
    T[:3, 3] = cam_pos
    return T


def _render_stereo_rgbd(
    scene: o3d.t.geometry.RaycastingScene,
    T_c2w: np.ndarray,
    K: np.ndarray,
    width: int,
    height: int,
    r_bot: float,
    r_top: float,
    h_cup: float,
    wall_t: float,
    outer_bgr: Tuple[int, int, int],
    inner_bgr: Tuple[int, int, int],
    rng: np.random.Generator,
    ir_dropout_below_rim_m: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
    uu, vv = np.meshgrid(np.arange(width, dtype=np.float32), np.arange(height, dtype=np.float32))
    dirs_c = np.stack([(uu - cx) / fx, (vv - cy) / fy, np.ones_like(uu)], axis=-1)
    dirs_c /= np.linalg.norm(dirs_c, axis=-1, keepdims=True)

    R_cw, t_cw = T_c2w[:3, :3], T_c2w[:3, 3]
    dirs_w = dirs_c @ R_cw.T
    orig_w = np.broadcast_to(t_cw.astype(np.float32), dirs_w.shape)
    ans = scene.cast_rays(
        o3d.core.Tensor(np.concatenate([orig_w, dirs_w.astype(np.float32)], axis=-1), dtype=o3d.core.Dtype.Float32)
    )
    t_hit = ans["t_hit"].numpy()
    n_hit_w = ans["primitive_normals"].numpy()
    mask = np.isfinite(t_hit)
    P_hit_w = orig_w + t_hit[..., None] * dirs_w
    z_true = np.where(mask, t_hit * dirs_c[..., 2], 0.0)

    hit_ys, hit_xs = np.nonzero(mask)
    P_valid = P_hit_w[hit_ys, hit_xs]
    both_vis = np.ones(len(P_valid), dtype=bool)
    for dx_ir in (-0.025, 0.025):  # D435f 50mm stereo baseline
        o_ir = (t_cw + R_cw @ np.array([dx_ir, 0.0, 0.0])).astype(np.float32)
        vec = P_valid - o_ir[None, :]
        dist = np.linalg.norm(vec, axis=1)
        d_ir = vec / np.maximum(1e-8, dist[:, None])
        t_ir = scene.cast_rays(
            o3d.core.Tensor(
                np.concatenate([np.broadcast_to(o_ir, d_ir.shape), d_ir.astype(np.float32)], axis=-1),
                dtype=o3d.core.Dtype.Float32,
            )
        )["t_hit"].numpy()
        both_vis &= np.isfinite(t_ir) & (np.abs(t_ir - dist) < 0.0020)

    r_val = np.hypot(P_valid[:, 0], P_valid[:, 1])
    r_outer_v = r_bot + (r_top - r_bot) * np.clip(P_valid[:, 2] / h_cup, 0.0, 1.0)
    is_in = (P_valid[:, 2] < h_cup - 0.004) & (r_val < r_outer_v - 0.55 * wall_t)
    drop_dark = is_in & (P_valid[:, 2] < h_cup - ir_dropout_below_rim_m)
    ir_ok = both_vis & (~drop_dark)

    raw_z = np.zeros((height, width), dtype=np.float32)
    raw_z[hit_ys[ir_ok], hit_xs[ir_ok]] = (
        z_true[hit_ys[ir_ok], hit_xs[ir_ok]] + rng.normal(0.0, 0.0005, int(np.sum(ir_ok))).astype(np.float32)
    )
    raw_z_u16 = np.round(np.clip(raw_z, 0.0, 6.0) * 1000.0).astype(np.uint16)

    s2_z = raw_z.copy()
    blind = ~ir_ok
    if np.any(blind):
        s2_z[hit_ys[blind], hit_xs[blind]] = (
            z_true[hit_ys[blind], hit_xs[blind]] + rng.normal(0.0008, 0.0009, int(np.sum(blind))).astype(np.float32)
        )
    s2_z_u16 = np.round(np.clip(s2_z, 0.0, 6.0) * 1000.0).astype(np.uint16)
    s2_conf = np.where(ir_ok_2d := (raw_z > 0.08), 0.95, np.where(s2_z > 0.08, 0.68, 0.0)).astype(np.float32)

    n_cam = np.zeros((height, width, 3), dtype=np.float32)
    nw_v = n_hit_w[hit_ys, hit_xs]
    nc_v = nw_v @ R_cw
    flip = np.sum(nc_v * (-dirs_c[hit_ys, hit_xs]), axis=1) < 0.0
    nc_v[flip] *= -1.0
    n_cam[hit_ys, hit_xs] = nc_v
    if ir_dropout_below_rim_m < 0.5:
        # Realistic dark cavity where IR speckle dropped out and normal map below 38mm is unavailable -> Poisson caps unless Tang C carves!
        n_cam[hit_ys[drop_dark], hit_xs[drop_dark]] = 0.0

    bgr = np.full((height, width, 3), 230, dtype=np.uint8)
    cols = np.where(is_in[:, None], np.asarray(inner_bgr, np.uint8), np.asarray(outer_bgr, np.uint8))
    bgr[hit_ys, hit_xs] = cols
    return bgr, raw_z_u16, s2_z_u16, s2_conf, n_cam, (mask.astype(np.uint8) * 255)


def _measure_cavity_depth_mm(mesh: o3d.geometry.TriangleMesh, r_in_top: float, h_expected: float) -> Tuple[float, float]:
    """Measure open cavity depth downward along object central axis (post Stage-5 canonical mesh)."""
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    bmin, bmax = verts.min(axis=0), verts.max(axis=0)
    top_z = float(bmax[2])
    bot_z = float(bmin[2])
    # Centerline in XY of top rim (top 10% Z)
    top_pts = verts[verts[:, 2] >= top_z - 0.010]
    cx, cy = float(np.median(top_pts[:, 0])), float(np.median(top_pts[:, 1]))
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
    # Cast vertical rays downward from above top mouth across inner 60% disk -> first surface hit z_hit gives depth = top_z - z_hit!
    xs = np.linspace(cx - 0.5 * r_in_top, cx + 0.5 * r_in_top, 9)
    rays = []
    for rx in xs:
        for ry in xs:
            if math.hypot(rx - cx, ry - cy) <= 0.55 * r_in_top:
                rays.append([rx, ry, top_z + 0.05, 0.0, 0.0, -1.0])
    ans = scene.cast_rays(o3d.core.Tensor(np.asarray(rays, np.float32), dtype=o3d.core.Dtype.Float32))
    hits = top_z + 0.05 - ans["t_hit"].numpy()
    valid_h = hits[np.isfinite(hits)]
    if len(valid_h) == 0:
        return 0.0, (top_z - bot_z) * 1000.0
    max_open_depth_mm = float(np.max(top_z - valid_h)) * 1000.0
    med_open_depth_mm = float(np.median(top_z - valid_h)) * 1000.0
    _ = h_expected
    return med_open_depth_mm, max_open_depth_mm


def export_mesh_5_side_laying_tapered_cup(out_path: str, device: torch.device) -> None:
    print("\n=== Exporting Mesh 5: Deep Tapered Cup + Side-Laying Pass 2 (Tang B + Tang C) ===")
    r_bot, r_top, h_cup, wall_t, z_floor = 0.030, 0.037, 0.096, 0.0038, 0.0045
    scene, alpha = _build_colored_cup_scene(
        r_bot, r_top, h_cup, wall_t, z_floor, outer_bgr=(92, 148, 212), inner_bgr=(215, 224, 232)
    )
    W_i, H_i = 424, 240
    K = np.array([[305.0, 0.0, 212.0], [0.0, 305.0, 120.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    depth_scale = 1000.0
    rng = np.random.default_rng(101)

    elev = math.radians(28.0)
    tgt = np.array([0.0, 0.0, 0.5 * h_cup])
    T_true_c2w: List[np.ndarray] = []
    pass_ids: List[int] = []
    # Pass 1: 10 upright turntable views at fixed 28 deg tripod (no bottom, minimal inner view)
    for k in range(10):
        az = math.radians(k * 36.0)
        cp = tgt + 0.34 * np.array([math.cos(elev) * math.cos(az), math.cos(elev) * math.sin(az), math.sin(elev)])
        T_true_c2w.append(_look_at_c2w(cp, tgt, np.array([0.0, 0.0, 1.0])))
        pass_ids.append(1)

    # Pass 2: Cup laid on its side on Pass-2 table (unknown transform relative to Pass 1!)
    phi0 = math.radians(37.0)
    yaw_p2 = math.radians(115.0)
    R_p2_from_p1 = (
        SciR.from_rotvec(yaw_p2 * np.array([0.0, 0.0, 1.0])).as_matrix()
        @ SciR.from_rotvec((0.5 * math.pi - alpha) * np.array([0.0, 1.0, 0.0])).as_matrix()
        @ SciR.from_rotvec(phi0 * np.array([0.0, 0.0, 1.0])).as_matrix()
    )
    # Shift so resting generator sits on Pass-2 table z=0
    t_p2_from_p1 = np.array([0.02, -0.015, r_bot * math.cos(alpha) + 0.002])
    T_p2_from_p1 = np.eye(4, dtype=np.float64)
    T_p2_from_p1[:3, :3] = R_p2_from_p1
    T_p2_from_p1[:3, 3] = t_p2_from_p1
    T_p1_from_p2 = np.linalg.inv(T_p2_from_p1)

    n_tbl_p2_in_p1 = T_p1_from_p2[:3, :3] @ np.array([0.0, 0.0, 1.0])
    axis_in_p1 = np.array([0.0, 0.0, 1.0])
    u_lat = np.cross(n_tbl_p2_in_p1, axis_in_p1)
    u_lat /= max(1e-9, float(np.linalg.norm(u_lat)))
    w_p2 = np.cross(u_lat, n_tbl_p2_in_p1)
    w_p2 /= max(1e-9, float(np.linalg.norm(w_p2)))

    for yaw_deg in (-32.0, 0.0, 32.0, 148.0, 180.0, 212.0):
        yr = math.radians(yaw_deg)
        hdir = math.cos(yr) * w_p2 + math.sin(yr) * u_lat
        cp = tgt + 0.34 * (math.cos(elev) * hdir + math.sin(elev) * n_tbl_p2_in_p1)
        T_true_c2w.append(_look_at_c2w(cp, tgt, n_tbl_p2_in_p1))
        pass_ids.append(2)

    color_np, raw_depth_np, s2_depth_np, masks, metas = [], [], [], [], []
    stage2_confs, stage2_normals = {}, {}
    pcds_obj = []
    K_o3d = o3d.camera.PinholeCameraIntrinsic(W_i, H_i, K[0, 0], K[1, 1], K[0, 2], K[1, 2])
    T_world_known_per_pass: Dict[int, np.ndarray] = {}

    for i, (T_cw, pid) in enumerate(zip(T_true_c2w, pass_ids)):
        bgr, rz16, s2z16, cf, nc, msk = _render_stereo_rgbd(
            scene, T_cw, K, W_i, H_i, r_bot, r_top, h_cup, wall_t, (92, 148, 212), (215, 224, 232), rng
        )
        color_np.append(bgr)
        raw_depth_np.append(rz16)
        s2_depth_np.append(s2z16)
        masks.append(msk)
        stage2_confs[i] = cf
        stage2_normals[i] = nc
        # Compute plane_abcd in camera coordinates for Pass 1 (z_p1=0) and Pass 2 (z_p2=0)
        T_wc = np.linalg.inv(T_cw)
        if pid == 1:
            n_cam_t = T_wc[:3, :3] @ np.array([0.0, 0.0, 1.0])
            p0_cam = T_wc[:3, 3]
            d_cam_t = -float(np.dot(n_cam_t, p0_cam))
            T_world_known_per_pass[i] = T_cw
        else:
            T_p2cam = T_p2_from_p1 @ T_cw
            T_camp2 = np.linalg.inv(T_p2cam)
            n_cam_t = T_camp2[:3, :3] @ np.array([0.0, 0.0, 1.0])
            d_cam_t = -float(np.dot(n_cam_t, T_camp2[:3, 3]))
            T_world_known_per_pass[i] = T_p2cam
        metas.append({
            "id": i,
            "pass_id": pid,
            "has_table": True,
            "plane_abcd": [float(n_cam_t[0]), float(n_cam_t[1]), float(n_cam_t[2]), d_cam_t],
            "hand_detected": False,
            "hand_ratio": 0.0,
        })
        pcds_obj.append(smb._make_o3d_cloud(bgr, s2z16, K_o3d, depth_scale, msk, False, voxel=0.0020))

    # Build Pass 1 & Pass 2 independent component clouds, then test REAL Tang B side-laying merger!
    base_cloud = o3d.geometry.PointCloud()
    sub_cloud = o3d.geometry.PointCloud()
    for i in range(len(T_true_c2w)):
        pc = o3d.geometry.PointCloud(pcds_obj[i])
        pc.transform(T_world_known_per_pass[i])
        if pass_ids[i] == 1:
            base_cloud += pc
        else:
            sub_cloud += pc
    base_cloud.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=0.012, max_nn=30))
    sub_cloud.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=0.012, max_nn=30))

    pts_b = np.asarray(base_cloud.points)
    pts_s = np.asarray(sub_cloud.points)
    n1_w = np.array([0.0, 0.0, 1.0])
    d1_w = 0.0
    H1 = float(np.percentile(pts_b @ n1_w + d1_w, 99.5))
    n2_s = np.array([0.0, 0.0, 1.0])
    d2_s = 0.0
    H2 = float(np.percentile(pts_s @ n2_s + d2_s, 99.5))

    fb_list = mpe._generate_convex_hull_resting_seeds(pts_s, pts_b, n1_w, d1_w, max_facets=6, n2_s=n2_s)
    fb_list.extend(
        mpe._generate_side_laying_axisymmetric_seeds(
            pts_s, np.asarray(sub_cloud.normals), pts_b, np.asarray(base_cloud.normals), n1_w, d1_w, n2_s, d2_s
        )
    )
    T_merge, m_fit, m_rmse = smb._merge_component_by_flip_and_fpfh(
        base_cloud, sub_cloud, fb_list, plane1_w=(n1_w, d1_w, H1), plane2_s=(n2_s, d2_s, H2)
    )
    assert T_merge is not None, "Side-laying Pass-2 merge failed!"
    T_w_from_cam: Dict[int, np.ndarray] = {}
    for i in range(len(T_true_c2w)):
        T_w_from_cam[i] = T_world_known_per_pass[i] if pass_ids[i] == 1 else (T_merge @ T_world_known_per_pass[i])

    # Measure merged axis alignment error against ground-truth Pass-1 +Z
    z_err_axis = T_merge[:3, :3] @ R_p2_from_p1 @ np.array([0.0, 0.0, 1.0])
    axis_err_deg = math.degrees(math.acos(float(np.clip(z_err_axis[2], -1.0, 1.0))))
    print(f"   [Tang B Auto-Merge] fitness={m_fit:.3f}, rmse={m_rmse*1000:.2f}mm, axis_err={axis_err_deg:.2f} deg")
    assert axis_err_deg < 5.0, f"Side-laying merge flipped or misaligned: {axis_err_deg:.2f} deg!"

    reg_ids = sorted(T_w_from_cam.keys())
    virtual_surfels, used_sym = mpe._build_protrusion_safe_virtual_surfels(
        reg_ids, T_w_from_cam, color_np, s2_depth_np, stage2_normals, masks, metas, K, depth_scale
    )
    print(f"   [Tang B Inner Virtual Surfels] used={used_sym}, sectors={len(virtual_surfels)}")

    mesh, T_opt, _ = spb.optimize_and_reconstruct_surfel_ba(
        color_np=color_np,
        depth_np=s2_depth_np,
        raw_depth_np=raw_depth_np,
        stage2_normals=stage2_normals,
        stage2_confs=stage2_confs,
        masks=masks,
        metas=metas,
        T_w_from_cam=T_w_from_cam,
        virtual_surfels=virtual_surfels,
        passes_merged=[1, 2],
        K=K,
        depth_scale=depth_scale,
        voxel=0.0018,
        device=device,
        tight_prior=False,
    )
    mesh, s5_diag = crystallize_mesh_hybrid(
        mesh=mesh,
        target_tris=8000,
        smooth=True,
        snap_primitives=True,
        snap_radius_mm=2.2,
        ortho_tol_deg=4.0,
        canonicalize=False,
        bake_inputs={
            "reg_ids": sorted(T_opt.keys()),
            "T_w_from_cam": T_opt,
            "color_np": color_np,
            "depth_np": s2_depth_np,
            "masks": masks,
            "metas": metas,
            "K": K,
            "depth_scale": depth_scale,
        },
        known_watertight=True,
    )
    mesh = canonicalize_area_weighted(mesh)
    med_d, max_d = _measure_cavity_depth_mm(mesh, r_top - wall_t, h_cup)
    o3d.io.write_triangle_mesh(out_path, mesh, write_ascii=False)
    print(f"   [Mesh 5 Saved] T={len(mesh.triangles)}, WT={mesh.is_watertight()}, CavityDepth med={med_d:.1f}mm max={max_d:.1f}mm -> {out_path}")


def export_mesh_6_dark_ir_blind_cup(out_path: str, device: torch.device) -> None:
    print("\n=== Exporting Mesh 6: Dark Cavity IR-Blind Cup (<38mm) (Tang C) ===")
    r_bot, r_top, h_cup, wall_t, z_floor = 0.035, 0.035, 0.092, 0.0040, 0.0045
    scene, _ = _build_colored_cup_scene(
        r_bot, r_top, h_cup, wall_t, z_floor, outer_bgr=(190, 145, 72), inner_bgr=(45, 48, 52)
    )
    W_i, H_i = 424, 240
    K = np.array([[305.0, 0.0, 212.0], [0.0, 305.0, 120.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    depth_scale = 1000.0
    rng = np.random.default_rng(202)

    elev = math.radians(28.0)
    tgt = np.array([0.0, 0.0, 0.5 * h_cup])
    T_true_c2w: List[np.ndarray] = []
    # 8 Pass-1 upright views + 3 high mouth-looking views (18 deg off axis) where raw IR dies below 38mm depth!
    for k in range(8):
        az = math.radians(k * 45.0)
        cp = tgt + 0.34 * np.array([math.cos(elev) * math.cos(az), math.cos(elev) * math.sin(az), math.sin(elev)])
        T_true_c2w.append(_look_at_c2w(cp, tgt, np.array([0.0, 0.0, 1.0])))
    for az_d in (0.0, 120.0, 240.0):
        ar = math.radians(az_d)
        orad = math.radians(18.0)
        cp = tgt + 0.32 * np.array([math.sin(orad) * math.cos(ar), math.sin(orad) * math.sin(ar), math.cos(orad)])
        T_true_c2w.append(_look_at_c2w(cp, tgt, np.array([0.0, 1.0, 0.0])))

    color_np, raw_depth_np, s2_depth_np, masks, metas = [], [], [], [], []
    stage2_confs, stage2_normals = {}, {}
    T_w_from_cam: Dict[int, np.ndarray] = {}
    for i, T_cw in enumerate(T_true_c2w):
        bgr, rz16, s2z16, cf, nc, msk = _render_stereo_rgbd(
            scene,
            T_cw,
            K,
            W_i,
            H_i,
            r_bot,
            r_top,
            h_cup,
            wall_t,
            (190, 145, 72),
            (45, 48, 52),
            rng,
            ir_dropout_below_rim_m=0.038,
        )
        color_np.append(bgr)
        raw_depth_np.append(rz16)
        s2_depth_np.append(s2z16)
        masks.append(msk)
        stage2_confs[i] = cf
        stage2_normals[i] = nc
        T_wc = np.linalg.inv(T_cw)
        n_cam_t = T_wc[:3, :3] @ np.array([0.0, 0.0, 1.0])
        d_cam_t = -float(np.dot(n_cam_t, T_wc[:3, 3]))
        metas.append({
            "id": i,
            "pass_id": 1,
            "has_table": True,
            "plane_abcd": [float(n_cam_t[0]), float(n_cam_t[1]), float(n_cam_t[2]), d_cam_t],
            "hand_detected": False,
            "hand_ratio": 0.0,
        })
        T_w_from_cam[i] = T_cw

    mesh, T_opt, _ = spb.optimize_and_reconstruct_surfel_ba(
        color_np=color_np,
        depth_np=s2_depth_np,
        raw_depth_np=raw_depth_np,
        stage2_normals=stage2_normals,
        stage2_confs=stage2_confs,
        masks=masks,
        metas=metas,
        T_w_from_cam=T_w_from_cam,
        virtual_surfels=[],
        passes_merged=[1],
        K=K,
        depth_scale=depth_scale,
        voxel=0.0018,
        device=device,
        tight_prior=False,
    )
    mesh, s5_diag = crystallize_mesh_hybrid(
        mesh=mesh,
        target_tris=8000,
        smooth=True,
        snap_primitives=True,
        snap_radius_mm=2.2,
        ortho_tol_deg=4.0,
        canonicalize=False,
        bake_inputs={
            "reg_ids": sorted(T_opt.keys()),
            "T_w_from_cam": T_opt,
            "color_np": color_np,
            "depth_np": s2_depth_np,
            "masks": masks,
            "metas": metas,
            "K": K,
            "depth_scale": depth_scale,
        },
        known_watertight=True,
    )
    mesh = canonicalize_area_weighted(mesh)
    med_d, max_d = _measure_cavity_depth_mm(mesh, r_top - wall_t, h_cup)
    o3d.io.write_triangle_mesh(out_path, mesh, write_ascii=False)
    print(f"   [Mesh 6 Saved] T={len(mesh.triangles)}, WT={mesh.is_watertight()}, CavityDepth med={med_d:.1f}mm max={max_d:.1f}mm -> {out_path}")


def main():
    out_dir = os.path.join(_ROOT, "output", "3d_reconstruction", "v3_adaptive_meshes")
    os.makedirs(out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    export_mesh_5_side_laying_tapered_cup(
        os.path.join(out_dir, "5_sim_deep_tapered_cup_side_pass2_v3.ply"), device
    )
    export_mesh_6_dark_ir_blind_cup(
        os.path.join(out_dir, "6_sim_dark_cavity_ir_blind_cup_v3.ply"), device
    )


if __name__ == "__main__":
    main()
