# -*- coding: utf-8 -*-
"""Shared reconstruction quality gate & JSON report finalizer for SmartBuilder and SLAM builders."""

import json
import os
import time
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
import open3d as o3d
try:
    import torch
except ImportError:
    torch = None


def evaluate_mesh_surface_observations(
    mesh: o3d.geometry.TriangleMesh,
    views: List[Dict[str, Any]],
    K: np.ndarray,
    n_surface_samples: int = 6000,
    max_obs_points_per_view: int = 1200,
    seed: int = 42,
) -> Dict[str, Any]:
    """Evaluate exact BVH point-to-triangle depth residuals and occlusion-aware area surface coverage.

    Must be called while `mesh` is in the exact coordinate frame of `views` (before any final
    re-centering or post-fusion Z-up rotation).
    """
    empty_out = {
        "per_view_residual_mm": {},
        "observed_surface_ratio": 0.0,
        "multi_view_observed_surface_ratio": 0.0,
        "unoccluded_visible_surface_ratio": 0.0,
        "inferred_surface_ratio": 1.0,
        "free_space_violation_ratio": 0.0,
    }
    if mesh is None or len(mesh.triangles) == 0 or len(mesh.vertices) == 0 or not views:
        return empty_out

    verts = np.asarray(mesh.vertices, dtype=np.float64)
    tris = np.asarray(mesh.triangles, dtype=np.int32)
    v0 = verts[tris[:, 0]]
    v1 = verts[tris[:, 1]]
    v2 = verts[tris[:, 2]]
    cross_prod = np.cross(v1 - v0, v2 - v0)
    dbl_area = np.linalg.norm(cross_prod, axis=1)
    valid_t = np.isfinite(dbl_area) & (dbl_area > 1e-12)
    if not np.any(valid_t):
        return empty_out

    t_mesh = o3d.t.geometry.TriangleMesh.from_legacy(mesh)
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(t_mesh)

    fx = float(K[0, 0])
    fy = float(K[1, 1])
    cx = float(K[0, 2])
    cy = float(K[1, 2])

    # 1. Exact point-to-triangle surface residual per registered view (tessellation-independent)
    per_view_res_mm: Dict[str, float] = {}
    for v in views:
        pts_m = v.get("pts_mesh")
        if pts_m is None:
            depth_m = np.asarray(v["depth_m"], dtype=np.float32)
            mask_u8 = np.asarray(v["mask_u8"], dtype=np.uint8)
            ys, xs = np.nonzero((mask_u8 > 0) & np.isfinite(depth_m) & (depth_m > 0.08) & (depth_m < 2.0))
            if len(xs) == 0:
                continue
            step = max(1, len(xs) // max_obs_points_per_view)
            xs_s = xs[::step].astype(np.float64)
            ys_s = ys[::step].astype(np.float64)
            zs_s = depth_m[ys[::step], xs[::step]].astype(np.float64)
            pts_c = np.column_stack([
                (xs_s - cx) * zs_s / max(1e-9, fx),
                (ys_s - cy) * zs_s / max(1e-9, fy),
                zs_s,
            ])
            T_cm = np.asarray(v["T_cam_from_mesh"], dtype=np.float64)
            T_mc = np.linalg.inv(T_cm)
            pts_sub = pts_c @ T_mc[:3, :3].T + T_mc[:3, 3]
        else:
            pts_arr = np.asarray(pts_m, dtype=np.float64)
            if pts_arr.ndim != 2 or pts_arr.shape[1] != 3 or len(pts_arr) == 0:
                continue
            fin = np.all(np.isfinite(pts_arr), axis=1)
            pts_arr = pts_arr[fin]
            if len(pts_arr) == 0:
                continue
            step = max(1, len(pts_arr) // max_obs_points_per_view)
            pts_sub = pts_arr[::step]
        if len(pts_sub) == 0:
            continue
        dists_m = scene.compute_distance(
            o3d.core.Tensor(np.ascontiguousarray(pts_sub, dtype=np.float32))
        ).numpy()
        dists_m = dists_m[np.isfinite(dists_m)]
        if len(dists_m) > 0:
            per_view_res_mm[str(v["idx"])] = round(float(np.median(dists_m) * 1000.0), 2)

    # 2. Deterministic area-weighted triangle surface sampling with exact outward face normals
    v0 = v0[valid_t]
    v1 = v1[valid_t]
    v2 = v2[valid_t]
    cross_prod = cross_prod[valid_t]
    dbl_area = dbl_area[valid_t]
    tri_normals = cross_prod / dbl_area[:, None]
    probs = dbl_area / float(np.sum(dbl_area))

    rng = np.random.default_rng(seed)
    t_idx = rng.choice(len(dbl_area), size=n_surface_samples, replace=True, p=probs)
    r1 = np.sqrt(rng.random(n_surface_samples))
    r2 = rng.random(n_surface_samples)
    w0 = 1.0 - r1
    w1 = r1 * (1.0 - r2)
    w2 = r1 * r2
    X_s = w0[:, None] * v0[t_idx] + w1[:, None] * v1[t_idx] + w2[:, None] * v2[t_idx]
    N_s = tri_normals[t_idx]

    # 3. Per-camera visibility, BVH self-occlusion raycast, 3x3 depth hit & free-space contradiction
    obs_views = np.zeros(n_surface_samples, dtype=np.int32)
    vis_views = np.zeros(n_surface_samples, dtype=np.int32)
    fs_viol_views = np.zeros(n_surface_samples, dtype=np.int32)
    k_dil5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    offsets_3x3 = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 0), (0, 1), (1, -1), (1, 0), (1, 1)]

    n_valid_views = 0
    for v in views:
        T_cm = np.asarray(v["T_cam_from_mesh"], dtype=np.float64)
        depth_m = np.asarray(v["depth_m"], dtype=np.float32)
        mask_u8 = (np.asarray(v["mask_u8"]) > 0).astype(np.uint8)
        if T_cm.shape != (4, 4) or not np.all(np.isfinite(T_cm)) or depth_m.ndim != 2:
            continue
        H, W = depth_m.shape
        if mask_u8.shape != (H, W):
            continue
        n_valid_views += 1

        R_cm = T_cm[:3, :3]
        t_cm = T_cm[:3, 3]
        C_m = -(R_cm.T @ t_cm)

        X_c = X_s @ R_cm.T + t_cm
        N_c = N_s @ R_cm.T
        z_c = X_c[:, 2]
        L = np.linalg.norm(X_c, axis=1)
        cos_inc = -np.sum(N_c * X_c, axis=1) / np.maximum(1e-9, L)

        uf = X_c[:, 0] * fx / np.maximum(1e-6, z_c) + cx
        vf = X_c[:, 1] * fy / np.maximum(1e-6, z_c) + cy
        ui = np.rint(uf).astype(np.int32)
        vi = np.rint(vf).astype(np.int32)

        cand = (
            (z_c > 0.08)
            & (L > 0.08)
            & (cos_inc > 0.12)
            & (ui >= 1) & (ui < W - 1)
            & (vi >= 1) & (vi < H - 1)
        )
        cand_idx = np.nonzero(cand)[0]
        if len(cand_idx) == 0:
            continue

        dirs_m = (X_s[cand_idx] - C_m[None, :]) / L[cand_idx, None]
        orig_m = np.broadcast_to(C_m.astype(np.float32), (len(cand_idx), 3))
        rays = np.ascontiguousarray(np.hstack([orig_m, dirs_m.astype(np.float32)]), dtype=np.float32)
        t_hit = scene.cast_rays(o3d.core.Tensor(rays))["t_hit"].numpy()
        unocc_mask = (~np.isfinite(t_hit)) | (t_hit >= (L[cand_idx] - 0.0035))
        unocc_idx = cand_idx[unocc_mask]
        if len(unocc_idx) == 0:
            continue
        vis_views[unocc_idx] += 1

        u_u = ui[unocc_idx]
        v_u = vi[unocc_idx]
        z_u = z_c[unocc_idx]
        cos_u = cos_inc[unocc_idx]
        tau_z = np.maximum(0.0045, 0.015 * z_u)

        d_9 = np.stack([depth_m[v_u + dy, u_u + dx] for dy, dx in offsets_3x3], axis=0)
        m_9 = np.stack([mask_u8[v_u + dy, u_u + dx] > 0 for dy, dx in offsets_3x3], axis=0)
        valid_d9 = np.isfinite(d_9) & (d_9 > 0.08)

        hit_obs = np.any(m_9 & valid_d9 & (np.abs(d_9 - z_u[None, :]) <= tau_z[None, :]), axis=0)
        if np.any(hit_obs):
            obs_views[unocc_idx[hit_obs]] += 1

        # Free-space contradiction on unoccluded, non-grazing, non-observed interior samples
        rem_mask = (
            (~hit_obs)
            & (cos_u >= 0.25)
            & (u_u >= 6) & (u_u < W - 6)
            & (v_u >= 6) & (v_u < H - 6)
        )
        if np.any(rem_mask):
            rem_pos = np.nonzero(rem_mask)[0]
            all_d9_valid = np.all(valid_d9[:, rem_pos], axis=0)
            min_d9 = np.min(np.where(valid_d9[:, rem_pos], d_9[:, rem_pos], np.float32(0.0)), axis=0)
            pass_through = all_d9_valid & (min_d9 > (z_u[rem_pos] + np.maximum(0.012, 0.03 * z_u[rem_pos])))

            mask_dil5 = cv2.dilate(mask_u8, k_dil5)
            outside_sil = mask_dil5[v_u[rem_pos], u_u[rem_pos]] == 0

            fs_hit = pass_through | outside_sil
            if np.any(fs_hit):
                fs_viol_views[unocc_idx[rem_pos[fs_hit]]] += 1

    obs_ratio = float(np.mean(obs_views >= 1))
    mv_obs_ratio = float(np.mean(obs_views >= 2))
    vis_ratio = float(np.mean(vis_views >= 1))
    req_fs = 2 if n_valid_views >= 3 else 1
    fs_ratio = float(np.mean(fs_viol_views >= req_fs))

    return {
        "per_view_residual_mm": per_view_res_mm,
        "observed_surface_ratio": round(obs_ratio, 4),
        "multi_view_observed_surface_ratio": round(mv_obs_ratio, 4),
        "unoccluded_visible_surface_ratio": round(vis_ratio, 4),
        "inferred_surface_ratio": round(1.0 - obs_ratio, 4),
        "free_space_violation_ratio": round(fs_ratio, 4),
    }


def evaluate_and_finalize_quality_report(
    mode: str,
    title: str,
    mesh: o3d.geometry.TriangleMesh,
    out_ply: str,
    report_path: Optional[str],
    n_input_kf: int,
    n_valid_stage1_kf: int,
    reg_ids: List[int],
    input_passes: List[int],
    passes_merged: List[int],
    num_verified_edges: Optional[int],
    num_graph_components: int,
    num_mesh_components_raw: int,
    per_view_residual_mm: Dict[str, float],
    mesh_observed_coverage: Optional[float],
    extra_fields: Optional[dict],
    t0: float,
    stage_sec: float,
    surface_observation_metrics: Optional[Dict[str, Any]] = None,
) -> dict:
    """Enforce geometric completeness & consistency gates, classify complete/partial/failed, and emit report."""
    rep_file = report_path or os.path.join(os.path.dirname(os.path.abspath(out_ply)), "smart_scan_report.json")
    os.makedirs(os.path.dirname(os.path.abspath(rep_file)), exist_ok=True)

    surf_m = dict(surface_observation_metrics) if isinstance(surface_observation_metrics, dict) else {}
    if mesh_observed_coverage is None and "observed_surface_ratio" in surf_m:
        mesh_observed_coverage = surf_m["observed_surface_ratio"]

    peak_vram_mb = (
        torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
        if (torch is not None and torch.cuda.is_available()) else 0.0
    )
    elapsed_sec = time.perf_counter() - t0
    n_reg = len(reg_ids)
    reg_ratio = round(float(n_reg) / float(max(1, n_input_kf)), 4)
    in_passes_s = sorted(set(int(p) for p in input_passes))
    merged_s = sorted(set(int(p) for p in passes_merged))

    res_vals = [float(v) for v in per_view_residual_mm.values() if np.isfinite(v)]
    median_res_mm = round(float(np.median(res_vals)), 2) if res_vals else None
    p90_res_mm = round(float(np.percentile(res_vals, 90)), 2) if res_vals else None
    max_res_mm = round(float(np.max(res_vals)), 2) if res_vals else None

    n_verts = len(mesh.vertices) if mesh is not None else 0
    n_tris = len(mesh.triangles) if mesh is not None else 0
    watertight = bool(mesh.is_watertight()) if n_tris > 0 else False
    edge_manifold_closed = bool(mesh.is_edge_manifold(allow_boundary_edges=False)) if n_tris > 0 else False

    fail_reasons: List[str] = []
    if n_reg < 2:
        fail_reasons.append(f"insufficient_registered_views:{n_reg}")
    if num_verified_edges is not None and num_verified_edges < 1:
        fail_reasons.append("no_verified_pose_graph_edges")
    if n_tris == 0 or n_verts == 0:
        fail_reasons.append("empty_mesh")
    if median_res_mm is not None and median_res_mm > 15.0:
        fail_reasons.append(f"excessive_depth_residual_mm:{median_res_mm}")

    if not watertight:
        completion_basis = "open_surface"
    elif mode.startswith("tsdf_") or mode == "slam_tsdf":
        completion_basis = "empirical"
    else:
        if mode == "cuboid_volumetric":
            faces_obs = (extra_fields or {}).get("faces_observed", [])
            completion_basis = "underconstrained_prior" if len(faces_obs) < 4 else "prior_assisted"
        else:
            constrained = bool((extra_fields or {}).get("underside_or_multipass_constrained", len(merged_s) >= 2))
            completion_basis = "prior_assisted" if constrained else "underconstrained_prior"

    obs_surf_ratio = surf_m.get("observed_surface_ratio", mesh_observed_coverage)
    mv_obs_surf_ratio = surf_m.get("multi_view_observed_surface_ratio")
    unocc_vis_ratio = surf_m.get("unoccluded_visible_surface_ratio")
    inferred_surf_ratio = (
        surf_m.get("inferred_surface_ratio")
        if "inferred_surface_ratio" in surf_m
        else (round(1.0 - float(obs_surf_ratio), 4) if obs_surf_ratio is not None else None)
    )
    fs_viol_ratio = surf_m.get("free_space_violation_ratio")

    if fail_reasons:
        if os.path.exists(out_ply):
            os.remove(out_ply)
        fail_report = {
            "ok": False,
            "quality_status": "failed",
            "quality_reasons": fail_reasons,
            "mode": mode,
            "completion_basis": "failed",
            "output_ply": None,
            "watertight": False,
            "edge_manifold_closed": False,
            "num_input_keyframes": int(n_input_kf),
            "num_valid_keyframes": int(n_valid_stage1_kf),
            "num_registered_keyframes": int(n_reg),
            "registration_ratio": reg_ratio,
            "input_passes": in_passes_s,
            "passes_merged": merged_s,
            "num_verified_edges": num_verified_edges,
            "num_graph_components": int(num_graph_components),
            "num_mesh_components_raw": int(num_mesh_components_raw),
            "mesh_observed_coverage": mesh_observed_coverage,
            "observed_surface_ratio": obs_surf_ratio,
            "multi_view_observed_surface_ratio": mv_obs_surf_ratio,
            "unoccluded_visible_surface_ratio": unocc_vis_ratio,
            "inferred_surface_ratio": inferred_surf_ratio,
            "free_space_violation_ratio": fs_viol_ratio,
            "median_view_residual_mm": median_res_mm,
            "p90_view_residual_mm": p90_res_mm,
            "max_view_residual_mm": max_res_mm,
            "per_view_residual_mm": per_view_residual_mm,
            "vertices": int(n_verts),
            "triangles": int(n_tris),
            "extents_mm": [],
            "peak_vram_mb": round(float(peak_vram_mb), 1),
            "elapsed_sec": round(float(elapsed_sec), 2),
            "tsdf_stage_sec": round(float(stage_sec), 2),
        }
        if extra_fields:
            for k, v in extra_fields.items():
                if k not in fail_report:
                    fail_report[k] = v
        with open(rep_file, "w", encoding="utf-8") as f:
            json.dump(fail_report, f, indent=2)
        raise RuntimeError(f"Reconstruction failed quality gate ({', '.join(fail_reasons)}).")

    partial_reasons: List[str] = []
    if not watertight:
        partial_reasons.append("non_watertight_mesh")
    missing_passes = sorted(set(in_passes_s) - set(merged_s))
    if missing_passes and (
        mode.startswith("tsdf_")
        or mode == "slam_tsdf"
        or (mode == "cuboid_volumetric" and len((extra_fields or {}).get("faces_observed", [])) < 5)
    ):
        partial_reasons.append(f"unmerged_passes:{missing_passes}")
    if reg_ratio < 0.35:
        partial_reasons.append(f"low_registration_ratio:{reg_ratio:.2f}")
    if median_res_mm is None:
        partial_reasons.append("missing_residual_metrics")
    else:
        if median_res_mm > 6.5:
            partial_reasons.append(f"high_depth_residual_mm:{median_res_mm}")
        if p90_res_mm is not None and p90_res_mm > 9.0:
            partial_reasons.append(f"high_p90_depth_residual_mm:{p90_res_mm}")
        if max_res_mm is not None and max_res_mm > 12.0:
            partial_reasons.append(f"outlier_view_residual_mm:{max_res_mm}")
    if obs_surf_ratio is None:
        partial_reasons.append("missing_coverage_metrics")
    if unocc_vis_ratio is None or fs_viol_ratio is None:
        partial_reasons.append("missing_surface_provenance_metrics")
    if mode == "cuboid_volumetric" and len((extra_fields or {}).get("faces_observed", [])) < 4:
        partial_reasons.append("cuboid_fewer_than_4_faces")

    if fs_viol_ratio is not None and fs_viol_ratio > 0.05:
        partial_reasons.append(f"high_free_space_violation_ratio:{fs_viol_ratio:.3f}")

    if completion_basis == "empirical":
        if obs_surf_ratio is not None:
            if obs_surf_ratio < 0.70:
                partial_reasons.append(f"low_observed_surface_ratio:{obs_surf_ratio:.2f}")
            elif mode.startswith("tsdf_") and len(merged_s) < 2 and obs_surf_ratio < 0.72:
                partial_reasons.append(f"single_pass_incomplete_coverage:{obs_surf_ratio:.2f}")
        if unocc_vis_ratio is not None and unocc_vis_ratio < 0.80:
            partial_reasons.append(f"low_unoccluded_visible_surface_ratio:{unocc_vis_ratio:.2f}")
    elif completion_basis in ("prior_assisted", "underconstrained_prior"):
        if unocc_vis_ratio is not None and unocc_vis_ratio < 0.25:
            partial_reasons.append(f"low_unoccluded_visible_surface_ratio:{unocc_vis_ratio:.2f}")

    quality_status = "partial" if partial_reasons else "complete"
    ok_flag = (quality_status == "complete")

    verts_c = np.asarray(mesh.vertices)
    extents_mm = ((verts_c.max(axis=0) - verts_c.min(axis=0)) * 1000.0).tolist()
    os.makedirs(os.path.dirname(os.path.abspath(out_ply)), exist_ok=True)
    o3d.io.write_triangle_mesh(out_ply, mesh, write_ascii=False)

    report = {
        "ok": ok_flag,
        "quality_status": quality_status,
        "quality_reasons": partial_reasons,
        "mode": mode,
        "completion_basis": completion_basis,
        "output_ply": os.path.abspath(out_ply),
        "watertight": watertight,
        "edge_manifold_closed": edge_manifold_closed,
        "num_input_keyframes": int(n_input_kf),
        "num_valid_keyframes": int(n_valid_stage1_kf),
        "num_registered_keyframes": int(n_reg),
        "registration_ratio": reg_ratio,
        "input_passes": in_passes_s,
        "passes_merged": merged_s,
        "num_verified_edges": num_verified_edges,
        "num_graph_components": int(num_graph_components),
        "num_mesh_components_raw": int(num_mesh_components_raw),
        "mesh_observed_coverage": mesh_observed_coverage,
        "observed_surface_ratio": obs_surf_ratio,
        "multi_view_observed_surface_ratio": mv_obs_surf_ratio,
        "unoccluded_visible_surface_ratio": unocc_vis_ratio,
        "inferred_surface_ratio": inferred_surf_ratio,
        "free_space_violation_ratio": fs_viol_ratio,
        "median_view_residual_mm": median_res_mm,
        "p90_view_residual_mm": p90_res_mm,
        "max_view_residual_mm": max_res_mm,
        "per_view_residual_mm": per_view_residual_mm,
        "vertices": int(n_verts),
        "triangles": int(n_tris),
        "extents_mm": [round(float(x), 2) for x in extents_mm],
        "peak_vram_mb": round(float(peak_vram_mb), 1),
        "elapsed_sec": round(float(elapsed_sec), 2),
        "tsdf_stage_sec": round(float(stage_sec), 2),
    }
    if extra_fields:
        for k, v in extra_fields.items():
            if k not in report:
                report[k] = v
    with open(rep_file, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    icon = "✅" if ok_flag else "⚠"
    status_tag = "[COMPLETE]" if ok_flag else f"[PARTIAL: {','.join(partial_reasons)}]"
    obs_txt = f"{obs_surf_ratio:.1%}" if obs_surf_ratio is not None else "n/a"
    inf_txt = f"{inferred_surf_ratio:.1%}" if inferred_surf_ratio is not None else "n/a"
    fsv_txt = f"{fs_viol_ratio:.1%}" if fs_viol_ratio is not None else "n/a"
    print(
        f"[SmartBuilder] {icon} {title} {status_tag} in {report['elapsed_sec']:.2f}s | "
        f"Peak VRAM={report['peak_vram_mb']:.1f} MB | WT={watertight} | "
        f"Basis={completion_basis}(obs={obs_txt},inf={inf_txt},fsv={fsv_txt}) | "
        f"Registered={n_reg}/{n_input_kf} ({reg_ratio:.0%}) | Passes={merged_s}/{in_passes_s} | "
        f"MedRes={median_res_mm}mm | Size={report['extents_mm']} mm | Mesh -> {out_ply}"
    )
    return report
