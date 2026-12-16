# -*- coding: utf-8 -*-
"""Shared reconstruction quality gate & JSON report finalizer for SmartBuilder and SLAM builders."""

import json
import os
import time
from typing import Dict, List, Optional

import numpy as np
import open3d as o3d
import torch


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
) -> dict:
    """Enforce geometric completeness & consistency gates, classify complete/partial/failed, and emit report."""
    rep_file = report_path or os.path.join(os.path.dirname(os.path.abspath(out_ply)), "smart_scan_report.json")
    os.makedirs(os.path.dirname(os.path.abspath(rep_file)), exist_ok=True)

    peak_vram_mb = (
        torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
        if torch.cuda.is_available() else 0.0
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

    if fail_reasons:
        if os.path.exists(out_ply):
            os.remove(out_ply)
        fail_report = {
            "ok": False,
            "quality_status": "failed",
            "quality_reasons": fail_reasons,
            "mode": mode,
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
    if median_res_mm is not None and median_res_mm > 6.5:
        partial_reasons.append(f"high_depth_residual_mm:{median_res_mm}")
    if p90_res_mm is not None and p90_res_mm > 9.0:
        partial_reasons.append(f"high_p90_depth_residual_mm:{p90_res_mm}")
    if max_res_mm is not None and max_res_mm > 12.0:
        partial_reasons.append(f"outlier_view_residual_mm:{max_res_mm}")
    if mode == "cuboid_volumetric" and len((extra_fields or {}).get("faces_observed", [])) < 4:
        partial_reasons.append("cuboid_fewer_than_4_faces")
    if mode.startswith("tsdf_") and mesh_observed_coverage is not None:
        if mesh_observed_coverage < 0.55:
            partial_reasons.append(f"low_mesh_observed_coverage:{mesh_observed_coverage:.2f}")
        elif len(merged_s) < 2 and mesh_observed_coverage < 0.72:
            partial_reasons.append(f"single_pass_incomplete_coverage:{mesh_observed_coverage:.2f}")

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
    print(
        f"[SmartBuilder] {icon} {title} {status_tag} in {report['elapsed_sec']:.2f}s | "
        f"Peak VRAM={report['peak_vram_mb']:.1f} MB | WT={watertight} | "
        f"Registered={n_reg}/{n_input_kf} ({reg_ratio:.0%}) | Passes={merged_s}/{in_passes_s} | "
        f"MedRes={median_res_mm}mm | Size={report['extents_mm']} mm | Mesh -> {out_ply}"
    )
    return report
