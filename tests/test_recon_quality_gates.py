#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""End-to-end quality gate, Leave-One-Out F2M, depth_scale, collinear RANSAC, and loader tests."""

import itertools
import json
import math
import os
import sys
import tempfile
import unittest
from unittest import mock

import cv2
import numpy as np

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RECON_DIR = os.path.join(REPO_ROOT, "python", "reconstruction")
if RECON_DIR not in sys.path:
    sys.path.insert(0, RECON_DIR)

import smart_multiview_builder as smb  # noqa: E402


def _make_lookat_c2w(cam_pos_w: np.ndarray) -> np.ndarray:
    """Return T_w_from_cam looking from cam_pos_w toward world origin (OpenCV cam +Z forward, +Y down)."""
    fwd = -cam_pos_w / max(1e-9, float(np.linalg.norm(cam_pos_w)))
    up_hint = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    if abs(float(np.dot(fwd, up_hint))) > 0.9:
        up_hint = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    right = np.cross(up_hint, fwd)
    right /= max(1e-9, float(np.linalg.norm(right)))
    down = np.cross(fwd, right)
    # R_c2w maps cam -> world: columns are right (+X), down (+Y), fwd (+Z)
    T = np.eye(4, dtype=np.float64)
    T[:3, 0] = right
    T[:3, 1] = down
    T[:3, 2] = fwd
    T[:3, 3] = cam_pos_w
    return T


def _render_ellipsoid_view(
    T_w_from_cam: np.ndarray,
    radii: tuple,
    intr: dict,
    depth_scale: float,
    float_depth: bool = False,
):
    """Ray-cast a textured 3D ellipsoid at world origin into RGB, depth, mask, and surface landmarks."""
    w, h = intr["width"], intr["height"]
    fx, fy, cx, cy = intr["fx"], intr["fy"], intr["cx"], intr["cy"]
    R_wc = T_w_from_cam[:3, :3]
    t_wc = T_w_from_cam[:3, 3]
    rx, ry, rz = radii

    us, vs = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
    dx = (us - cx) / fx
    dy = (vs - cy) / fy
    dz = np.ones_like(dx)
    dirs_cam = np.stack([dx, dy, dz], axis=-1)
    dirs_cam /= np.linalg.norm(dirs_cam, axis=-1, keepdims=True)
    dirs_w = dirs_cam @ R_wc.T

    sx, sy, sz = dirs_w[..., 0] / rx, dirs_w[..., 1] / ry, dirs_w[..., 2] / rz
    ox, oy, oz = t_wc[0] / rx, t_wc[1] / ry, t_wc[2] / rz
    A = sx * sx + sy * sy + sz * sz
    B = 2.0 * (ox * sx + oy * sy + oz * sz)
    C = ox * ox + oy * oy + oz * oz - 1.0
    disc = B * B - 4.0 * A * C
    hit = (disc > 0.0) & (A > 1e-12)

    t_hit = np.zeros((h, w), dtype=np.float64)
    t_hit[hit] = (-B[hit] - np.sqrt(disc[hit])) / (2.0 * A[hit])
    hit &= t_hit > 0.05

    pts_cam = dirs_cam * t_hit[..., None]
    z_m = np.where(hit, pts_cam[..., 2], 0.0)
    pts_w = pts_cam @ R_wc.T + t_wc[None, None, :]

    # Deterministic 3D texture on surface
    rgb = np.full((h, w, 3), 24, dtype=np.uint8)
    tx = (110.0 + 75.0 * np.sin(95.0 * pts_w[..., 0] + 15.0 * pts_w[..., 2])).clip(20, 240)
    ty = (120.0 + 75.0 * np.cos(85.0 * pts_w[..., 1] - 20.0 * pts_w[..., 0])).clip(20, 240)
    tz = (130.0 + 75.0 * np.sin(75.0 * pts_w[..., 2] + 30.0 * pts_w[..., 1])).clip(20, 240)
    rgb[hit, 0] = tx[hit].astype(np.uint8)
    rgb[hit, 1] = ty[hit].astype(np.uint8)
    rgb[hit, 2] = tz[hit].astype(np.uint8)

    if float_depth:
        dep = z_m.astype(np.float32)
    else:
        dep = np.clip(np.rint(z_m * float(depth_scale)), 0, 65535).astype(np.uint16)

    mask = np.where(hit, 255, 0).astype(np.uint8)
    return rgb, dep, mask


def _write_synthetic_session(
    sess_dir: str,
    poses_c2w: list,
    radii: tuple,
    depth_scale: float = 1000.0,
    float_depth: bool = False,
    width: int = 160,
    height: int = 120,
    focal: float = 180.0,
):
    intr = {
        "width": int(width),
        "height": int(height),
        "fx": float(focal),
        "fy": float(focal),
        "cx": 0.5 * float(width),
        "cy": 0.5 * float(height),
        "depth_scale": float(depth_scale),
    }
    os.makedirs(os.path.join(sess_dir, "rgb"), exist_ok=True)
    os.makedirs(os.path.join(sess_dir, "depth_raw"), exist_ok=True)
    os.makedirs(os.path.join(sess_dir, "init_masks"), exist_ok=True)
    with open(os.path.join(sess_dir, "intrinsics.json"), "w", encoding="utf-8") as f:
        json.dump(intr, f, indent=2)

    kf_entries = []
    for i, T_wc in enumerate(poses_c2w):
        rgb, dep, msk = _render_ellipsoid_view(T_wc, radii, intr, depth_scale, float_depth=float_depth)
        fn = f"{i:06d}.png"
        dfn = f"{i:06d}.tiff" if float_depth else fn
        cv2.imwrite(os.path.join(sess_dir, "rgb", fn), rgb)
        cv2.imwrite(os.path.join(sess_dir, "depth_raw", dfn), dep)
        cv2.imwrite(os.path.join(sess_dir, "init_masks", fn), msk)
        kf_entries.append({
            "filename": fn,
            "depth_filename": dfn,
            "pass_id": 1,
            "has_table": False,
        })
    with open(os.path.join(sess_dir, "smart_manifest.json"), "w", encoding="utf-8") as f:
        json.dump({"keyframes": kf_entries}, f, indent=2)
    return intr


def _make_gt_stage2_matcher(poses_c2w: list, color_np, depth_np, masks, K, depth_scale):
    """Build deterministic Stage-2 eval_pair using true 3D surface landmarks + REAL _ransac_kabsch_3d."""
    rng = np.random.default_rng(7)
    raw = rng.normal(size=(180, 3))
    raw /= np.linalg.norm(raw, axis=1, keepdims=True)
    # Place landmark probes at fixed surface directions on the ellipsoid (recovered from each view's depth_np)
    fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
    h_im, w_im = depth_np[0].shape

    def eval_pair(i: int, j: int, force_obj_only: bool = False, min_inl: int = 6):
        T_wc_i = poses_c2w[i]
        T_wc_j = poses_c2w[j]
        T_cw_i = np.linalg.inv(T_wc_i)
        T_cw_j = np.linalg.inv(T_wc_j)
        # Sample visible 3D points from depth_np[i] (using provided depth_scale!) and reproject into frame j
        di = depth_np[i].astype(np.float64) / float(depth_scale)
        dj = depth_np[j].astype(np.float64) / float(depth_scale)
        vs_i, us_i = np.nonzero((masks[i] > 0) & (di > 0.05))
        if len(us_i) < 30:
            return None, 0, 999.0, False
        step = max(1, len(us_i) // 100)
        us_s = us_i[::step]
        vs_s = vs_i[::step]
        zi_s = di[vs_s, us_s]
        pts_ci = np.column_stack([
            (us_s - cx) * zi_s / fx,
            (vs_s - cy) * zi_s / fy,
            zi_s,
        ])
        pts_w = pts_ci @ T_wc_i[:3, :3].T + T_wc_i[:3, 3]
        pts_cj_pred = pts_w @ T_cw_j[:3, :3].T + T_cw_j[:3, 3]
        zj_p = pts_cj_pred[:, 2]
        uj_p = np.round(pts_cj_pred[:, 0] * fx / np.maximum(1e-6, zj_p) + cx).astype(np.int32)
        vj_p = np.round(pts_cj_pred[:, 1] * fy / np.maximum(1e-6, zj_p) + cy).astype(np.int32)
        inb = (zj_p > 0.05) & (uj_p >= 0) & (uj_p < w_im) & (vj_p >= 0) & (vj_p < h_im)
        if int(np.count_nonzero(inb)) < min_inl:
            return None, 0, 999.0, False
        zj_meas = dj[vj_p[inb], uj_p[inb]]
        ok_vis = (masks[j][vj_p[inb], uj_p[inb]] > 0) & (np.abs(zj_meas - zj_p[inb]) < 0.008)
        if int(np.count_nonzero(ok_vis)) < max(min_inl, 8):
            return None, 0, 999.0, False
        p_src = pts_ci[inb][ok_vis]
        u_ok = uj_p[inb][ok_vis]
        v_ok = vj_p[inb][ok_vis]
        z_ok = zj_meas[ok_vis]
        p_dst = np.column_stack([
            (u_ok - cx) * z_ok / fx,
            (v_ok - cy) * z_ok / fy,
            z_ok,
        ])
        T_ji, n_inl, rmse = smb._ransac_kabsch_3d(p_src, p_dst, inlier_thresh=0.006, min_inliers=max(min_inl, 8))
        return T_ji, n_inl, rmse, False

    n = len(color_np)
    return {}, {1: False}, eval_pair, [True] * n


class TestReconQualityGates(unittest.TestCase):
    def test_collinear_ransac_rejected(self):
        # Strictly 1D collinear points along X have infinite rotational ambiguity around the X axis
        xs = np.linspace(-0.06, 0.06, 20)
        pts_src = np.column_stack([xs, np.zeros_like(xs), np.full_like(xs, 0.30)])
        R_rot90 = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]], dtype=np.float64)
        pts_dst = pts_src @ R_rot90.T + np.array([0.02, -0.01, 0.03])
        T_col, _, _ = smb._ransac_kabsch_3d(pts_src, pts_dst, inlier_thresh=0.006, n_iter=300, min_inliers=8)
        self.assertIsNone(T_col, "Collinear 3D correspondences must never yield an underconstrained rigid pose.")

        # Non-collinear 3D points must recover exact rigid transform cleanly
        rng = np.random.default_rng(12)
        pts3 = rng.uniform(-0.05, 0.05, size=(30, 3))
        t_gt = np.array([0.04, -0.02, 0.35])
        pts3_dst = pts3 @ R_rot90.T + t_gt
        T_ok, cnt_ok, rmse_ok = smb._ransac_kabsch_3d(pts3, pts3_dst, inlier_thresh=0.004, n_iter=300, min_inliers=8)
        self.assertIsNotNone(T_ok)
        self.assertEqual(cnt_ok, 30)
        self.assertLess(rmse_ok, 1e-4)
        self.assertLess(float(np.linalg.norm(T_ok[:3, 3] - t_gt)), 1e-3)

    def test_manifest_missing_file_and_bad_depth_dtype_fail_fast(self):
        poses = [_make_lookat_c2w(np.array([0.32 * math.cos(a), 0.32 * math.sin(a), 0.04])) for a in (0.0, 0.5)]
        with tempfile.TemporaryDirectory() as d:
            _write_synthetic_session(d, poses, (0.045, 0.035, 0.030), depth_scale=1000.0)
            # Case A: Delete 2nd RGB image referenced by manifest -> must fail loudly, not degrade to 1 view!
            os.remove(os.path.join(d, "rgb", "000001.png"))
            with self.assertRaises(RuntimeError):
                smb.build_smart_multiview_mesh(d, os.path.join(d, "out.ply"), max_keyframes=10)

        with tempfile.TemporaryDirectory() as d:
            _write_synthetic_session(d, poses, (0.045, 0.035, 0.030), depth_scale=1000.0)
            # Case B: Corrupt depth into 3-channel 8-bit RGB image -> must fail dtype/ndim check!
            bad_d = np.full((120, 160, 3), 120, dtype=np.uint8)
            cv2.imwrite(os.path.join(d, "depth_raw", "000001.png"), bad_d)
            with self.assertRaises(ValueError):
                smb.build_smart_multiview_mesh(d, os.path.join(d, "out.ply"), max_keyframes=10)

    def test_disconnected_graph_and_single_view_fail(self):
        poses = [_make_lookat_c2w(np.array([0.34 * math.cos(a), 0.34 * math.sin(a), 0.03])) for a in (0.0, 2.1, 4.2)]
        with tempfile.TemporaryDirectory() as d:
            _write_synthetic_session(d, poses, (0.045, 0.035, 0.030), depth_scale=1000.0)
            out_ply = os.path.join(d, "out.ply")
            rep_json = os.path.join(d, "report.json")

            def fake_s1(color_np, depth_np, init_masks, metas, K, depth_scale, device):
                return [m.copy() for m in init_masks]

            def fake_s2(color_np, depth_np, masks, metas, K, depth_scale, pcds_obj, device):
                def no_pair(i, j, force_obj_only=False, min_inl=6):
                    return None, 0, 999.0, False
                return {}, {1: False}, no_pair, [True] * len(color_np)

            with mock.patch.object(smb, "_refine_masks_stage1_sam2", side_effect=fake_s1), \
                 mock.patch.object(smb, "_extract_and_match_stage2", side_effect=fake_s2), \
                 mock.patch.object(smb, "detect_and_solve_cuboid", return_value=None), \
                 mock.patch.object(smb, "_solve_geometric_pair_6dof", return_value=(None, 0.0, 999.0, False)), \
                 mock.patch.object(smb, "_merge_component_by_flip_and_fpfh", return_value=(None, 0.0, 999.0)):
                with self.assertRaises(RuntimeError):
                    smb.build_smart_multiview_mesh(d, out_ply, voxel=0.0025, report_path=rep_json)

            self.assertFalse(os.path.exists(out_ply), "Failed single-view/disconnected build must not leave output PLY.")
            with open(rep_json, encoding="utf-8") as f:
                rep = json.load(f)
            self.assertFalse(rep["ok"])
            self.assertEqual(rep["quality_status"], "failed")
            self.assertEqual(rep["num_registered_keyframes"], 1)
            self.assertEqual(rep["num_verified_edges"], 0)

    def test_non_1000_depth_scale_metric_consistency(self):
        # 12-view closed equatorial ring (30 deg step -> 60 deg skip-1 overlap, zero FPFH fallback)
        # on SO(3)-nondegenerate tri-axial ellipsoid under mm (1000), TUM (5000), & float32 meters (1.0)
        import open3d as o3d

        def _align_pcs_pca24(src_pc, dst_pc, max_dist: float):
            ps = np.asarray(src_pc.points, dtype=np.float64)
            pd = np.asarray(dst_pc.points, dtype=np.float64)
            mus, mud = ps.mean(axis=0), pd.mean(axis=0)
            _, _, vts = np.linalg.svd(ps - mus, full_matrices=False)
            _, _, vtd = np.linalg.svd(pd - mud, full_matrices=False)
            if np.linalg.det(vts) < 0:
                vts[-1] *= -1.0
            if np.linalg.det(vtd) < 0:
                vtd[-1] *= -1.0
            best = None
            crit = o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=60)
            for perm in itertools.permutations((0, 1, 2)):
                pm = vts[list(perm), :]
                det_p = 1.0 if np.linalg.det(pm) > 0 else -1.0
                for s0 in (-1.0, 1.0):
                    for s1 in (-1.0, 1.0):
                        r0 = vtd.T @ np.diag([s0, s1, det_p * s0 * s1]) @ pm
                        t0 = np.eye(4, dtype=np.float64)
                        t0[:3, :3] = r0
                        t0[:3, 3] = mud - r0 @ mus
                        ci = o3d.pipelines.registration.registration_icp(
                            src_pc, dst_pc, max_dist, t0,
                            o3d.pipelines.registration.TransformationEstimationPointToPoint(), crit,
                        )
                        key = (ci.fitness >= 0.90, round(ci.fitness, 2), -ci.inlier_rmse)
                        if best is None or key > best[0]:
                            best = (key, ci)
            return best[1]

        angles = np.linspace(0.0, 2.0 * math.pi, 12, endpoint=False)
        poses = [
            _make_lookat_c2w(np.array([0.32 * math.cos(a), 0.32 * math.sin(a), 0.08 * math.sin(2.0 * a)]))
            for a in angles
        ]
        radii = (0.055, 0.043, 0.034)
        o3d.utility.random.seed(42)
        gt_mesh = o3d.geometry.TriangleMesh.create_sphere(radius=1.0, resolution=24)
        gt_mesh.vertices = o3d.utility.Vector3dVector(np.asarray(gt_mesh.vertices) * np.array(radii))
        gt_pc = gt_mesh.sample_points_uniformly(4000)

        pcs_by_scale = {}
        for tag, ds, is_float in (("mm1000", 1000.0, False), ("tum5000", 5000.0, False), ("meters_f32", 1.0, True)):
            o3d.utility.random.seed(42)
            with tempfile.TemporaryDirectory() as d:
                _write_synthetic_session(
                    d, poses, radii, depth_scale=ds, float_depth=is_float,
                    width=160, height=120, focal=180.0,
                )
                out_ply = os.path.join(d, f"{tag}.ply")
                rep_json = os.path.join(d, f"{tag}_report.json")

                def fake_s1(color_np, depth_np, init_masks, metas, K, depth_scale, device):
                    return [m.copy() for m in init_masks]

                def fake_s2(color_np, depth_np, masks, metas, K, depth_scale, pcds_obj, device):
                    return _make_gt_stage2_matcher(poses, color_np, depth_np, masks, K, depth_scale)

                with mock.patch.object(smb, "_refine_masks_stage1_sam2", side_effect=fake_s1), \
                     mock.patch.object(smb, "_extract_and_match_stage2", side_effect=fake_s2), \
                     mock.patch.object(smb, "detect_and_solve_cuboid", return_value=None):
                    rep = smb.build_smart_multiview_mesh(d, out_ply, voxel=0.0025, report_path=rep_json)

                self.assertEqual(rep["num_registered_keyframes"], 12)
                self.assertGreaterEqual(rep["num_verified_edges"], 12)
                self.assertIsNotNone(rep["median_view_residual_mm"])
                self.assertLess(rep["median_view_residual_mm"], 2.0)
                self.assertGreater(min(rep["extents_mm"]), 55.0)
                self.assertLess(max(rep["extents_mm"]), 125.0)

                mesh_rec = o3d.io.read_triangle_mesh(out_ply)
                pc_rec = mesh_rec.sample_points_uniformly(number_of_points=3000)
                best_icp = _align_pcs_pca24(pc_rec, gt_pc, max_dist=0.012)
                self.assertGreater(best_icp.fitness, 0.90)
                self.assertLess(best_icp.inlier_rmse * 1000.0, 6.0)
                pcs_by_scale[tag] = pc_rec

        ref_pc = pcs_by_scale["mm1000"]
        for tag in ("tum5000", "meters_f32"):
            icp_cs = _align_pcs_pca24(pcs_by_scale[tag], ref_pc, max_dist=0.015)
            self.assertGreater(icp_cs.fitness, 0.90)
            self.assertLess(icp_cs.inlier_rmse * 1000.0, 5.0)

    def test_open_single_side_mesh_classified_partial(self):
        # 3 front-only views covering one side -> registers cleanly but yields open non-watertight shell
        angles = [-0.20, 0.0, 0.20]
        poses = [_make_lookat_c2w(np.array([0.34 * math.cos(a), 0.34 * math.sin(a), 0.03])) for a in angles]
        with tempfile.TemporaryDirectory() as d:
            _write_synthetic_session(d, poses, (0.048, 0.036, 0.030), depth_scale=1000.0)
            out_ply = os.path.join(d, "partial.ply")
            rep_json = os.path.join(d, "partial_report.json")

            def fake_s1(color_np, depth_np, init_masks, metas, K, depth_scale, device):
                return [m.copy() for m in init_masks]

            def fake_s2(color_np, depth_np, masks, metas, K, depth_scale, pcds_obj, device):
                return _make_gt_stage2_matcher(poses, color_np, depth_np, masks, K, depth_scale)

            with mock.patch.object(smb, "_refine_masks_stage1_sam2", side_effect=fake_s1), \
                 mock.patch.object(smb, "_extract_and_match_stage2", side_effect=fake_s2), \
                 mock.patch.object(smb, "detect_and_solve_cuboid", return_value=None):
                rep = smb.build_smart_multiview_mesh(d, out_ply, voxel=0.0025, report_path=rep_json)
                self.assertEqual(rep["num_registered_keyframes"], 3)
                self.assertFalse(rep["watertight"])
                self.assertEqual(rep["quality_status"], "partial")
                self.assertFalse(rep["ok"])
                self.assertIn("non_watertight_mesh", rep["quality_reasons"])
                self.assertEqual(len(rep["per_view_residual_mm"]), 3)

                # CLI --require-complete must reject partial outputs with exit code 3
                cli_out = os.path.join(d, "partial_cli.ply")
                with mock.patch.object(sys, "argv", [
                    "smart_multiview_builder.py", d, "-o", cli_out, "--voxel", "0.0025", "--require-complete"
                ]):
                    with self.assertRaises(SystemExit) as cm:
                        smb.main()
                    self.assertEqual(cm.exception.code, 3)

    def test_outlier_view_residual_triggers_partial_gate(self):
        import open3d as o3d
        mesh = o3d.geometry.TriangleMesh.create_box(width=0.06, height=0.06, depth=0.06)
        with tempfile.TemporaryDirectory() as d:
            out_ply = os.path.join(d, "box.ply")
            rep_json = os.path.join(d, "box_report.json")
            rep = smb._evaluate_and_finalize_quality_report(
                mode="tsdf_mechanical",
                title="OutlierGateTest",
                mesh=mesh,
                out_ply=out_ply,
                report_path=rep_json,
                n_input_kf=5,
                n_valid_stage1_kf=5,
                reg_ids=[0, 1, 2, 3, 4],
                input_passes=[1, 2],
                passes_merged=[1, 2],
                num_verified_edges=6,
                num_graph_components=1,
                num_mesh_components_raw=1,
                per_view_residual_mm={"0": 1.0, "1": 1.1, "2": 1.2, "3": 1.3, "4": 16.5},
                mesh_observed_coverage=0.92,
                extra_fields=None,
                t0=0.0,
                stage_sec=0.1,
            )
            self.assertFalse(rep["ok"])
            self.assertEqual(rep["quality_status"], "partial")
            self.assertLess(rep["median_view_residual_mm"], 2.0)
            self.assertEqual(rep["max_view_residual_mm"], 16.5)
            self.assertIsNotNone(rep["p90_view_residual_mm"])
            self.assertIn("outlier_view_residual_mm:16.5", rep["quality_reasons"])

    def test_shared_quality_gate_module_and_slam_schema(self):
        import open3d as o3d
        import recon_quality_gate as rqg

        # 1. Open mesh under slam_tsdf mode preserves tracking extra_fields and flags partial
        open_mesh = o3d.geometry.TriangleMesh.create_box(width=0.06, height=0.06, depth=0.06)
        tris = np.asarray(open_mesh.triangles)
        open_mesh.triangles = o3d.utility.Vector3iVector(tris[:-2])  # remove 1 face -> non-watertight
        with tempfile.TemporaryDirectory() as d:
            out_ply = os.path.join(d, "slam_open.ply")
            rep_json = os.path.join(d, "tracking_report.json")
            rep = rqg.evaluate_and_finalize_quality_report(
                mode="slam_tsdf",
                title="SLAM Object Builder",
                mesh=open_mesh,
                out_ply=out_ply,
                report_path=rep_json,
                n_input_kf=10,
                n_valid_stage1_kf=10,
                reg_ids=list(range(8)),
                input_passes=[1],
                passes_merged=[1],
                num_verified_edges=7,
                num_graph_components=1,
                num_mesh_components_raw=1,
                per_view_residual_mm={},
                mesh_observed_coverage=None,
                extra_fields={"trusted_indices": [0, 1, 2, 3, 4, 5, 6, 7], "pgo_diagnostics": {"edges": 7}},
                t0=0.0,
                stage_sec=0.0,
            )
            self.assertEqual(rep["quality_status"], "partial")
            self.assertFalse(rep["ok"])
            self.assertIn("non_watertight_mesh", rep["quality_reasons"])
            self.assertEqual(rep["trusted_indices"], [0, 1, 2, 3, 4, 5, 6, 7])
            self.assertEqual(rep["pgo_diagnostics"]["edges"], 7)

            # 2. Closed mesh under slam_tsdf reaches complete
            closed_mesh = o3d.geometry.TriangleMesh.create_box(width=0.06, height=0.06, depth=0.06)
            out_ply2 = os.path.join(d, "slam_closed.ply")
            rep_json2 = os.path.join(d, "tracking_report_ok.json")
            rep2 = rqg.evaluate_and_finalize_quality_report(
                mode="slam_tsdf",
                title="SLAM Object Builder",
                mesh=closed_mesh,
                out_ply=out_ply2,
                report_path=rep_json2,
                n_input_kf=10,
                n_valid_stage1_kf=10,
                reg_ids=list(range(8)),
                input_passes=[1],
                passes_merged=[1],
                num_verified_edges=7,
                num_graph_components=1,
                num_mesh_components_raw=1,
                per_view_residual_mm={},
                mesh_observed_coverage=None,
                extra_fields={"trusted_indices": [0, 1, 2, 3, 4, 5, 6, 7]},
                t0=0.0,
                stage_sec=0.0,
            )
            self.assertEqual(rep2["quality_status"], "complete")
            self.assertTrue(rep2["ok"])

    def test_incomplete_cuboid_falls_through_to_stage2(self):
        import open3d as o3d

        # 12-view synthetic ellipsoid where a mock CuboidSolver falsely solves only 1/12 frames & 1/6 faces.
        # Pipeline must reject the incomplete cuboid and fall through cleanly to Stage 2 TSDF!
        angles = np.linspace(0.0, 2.0 * math.pi, 10, endpoint=False)
        poses = [
            _make_lookat_c2w(np.array([0.30 * math.cos(a), 0.30 * math.sin(a), 0.06 * math.sin(2.0 * a)]))
            for a in angles
        ]
        poses.append(_make_lookat_c2w(np.array([0.02, 0.01, 0.30])))
        poses.append(_make_lookat_c2w(np.array([-0.02, -0.01, -0.30])))
        bogus_box = o3d.geometry.TriangleMesh.create_box(width=0.07, height=0.07, depth=0.07)
        bogus_info = {
            "mode": "cuboid_volumetric",
            "num_registered_keyframes": 1,
            "registered_indices": [0],
            "faces_observed": [0],
        }
        with tempfile.TemporaryDirectory() as d:
            _write_synthetic_session(
                d, poses, (0.050, 0.040, 0.032), depth_scale=1000.0,
                width=160, height=120, focal=180.0,
            )
            out_ply = os.path.join(d, "fallthrough.ply")
            rep_json = os.path.join(d, "fallthrough_report.json")
            with mock.patch.object(smb, "_refine_masks_stage1_sam2", side_effect=lambda c, dp, im, mt, K, ds, dev: [m.copy() for m in im]), \
                 mock.patch.object(smb, "detect_and_solve_cuboid", return_value=(bogus_box, bogus_info)), \
                 mock.patch.object(smb, "_extract_and_match_stage2", side_effect=lambda c, dp, ms, mt, K, ds, pc, dev: _make_gt_stage2_matcher(poses, c, dp, ms, K, ds)):
                rep = smb.build_smart_multiview_mesh(
                    d, out_ply, voxel=0.0025, report_path=rep_json, max_keyframes=12, pipeline_version="v2"
                )
            self.assertNotEqual(rep["mode"], "cuboid_volumetric")
            self.assertEqual(rep["num_registered_keyframes"], 12)
            self.assertLess(rep["median_view_residual_mm"], 2.0)


if __name__ == "__main__":
    unittest.main()
