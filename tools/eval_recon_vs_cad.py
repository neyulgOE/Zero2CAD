#!/usr/bin/env python3
"""Metric evaluation of reconstructed meshes against reference CAD (ground truth).

Aligns each reconstruction to the CAD with a rigid (no-scale) global search + ICP,
then reports Chamfer distance, F-score and aligned extents in millimetres.

Usage:
  python tools/eval_recon_vs_cad.py --cad CAD.stl --cad-unit mm --recon a.ply b.ply ...
"""

import argparse
import json
import os

import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

UNIT_TO_M = {"m": 1.0, "cm": 0.01, "mm": 0.001}


def load_points(path: str, unit: str, n: int = 40000, seed: int = 0):
    mesh = o3d.io.read_triangle_mesh(path)
    v = np.asarray(mesh.vertices, dtype=np.float64)
    if unit == "auto":
        diag = float(np.linalg.norm(v.max(0) - v.min(0)))
        scale = 0.001 if diag > 5.0 else 1.0
    else:
        scale = UNIT_TO_M[unit]
    mesh.vertices = o3d.utility.Vector3dVector(v * scale)
    o3d.utility.random.seed(seed)
    pcd = mesh.sample_points_uniformly(number_of_points=n)
    info = {
        "triangles": len(mesh.triangles),
        "watertight": bool(mesh.is_watertight()),
    }
    return np.asarray(pcd.points), info


def chamfer_terms(src: np.ndarray, dst: np.ndarray, dst_tree=None, src_tree=None):
    dst_tree = dst_tree or cKDTree(dst)
    src_tree = src_tree or cKDTree(src)
    d_s2d, _ = dst_tree.query(src, k=1)
    d_d2s, _ = src_tree.query(dst, k=1)
    return d_s2d, d_d2s


def align_to_cad(rec: np.ndarray, cad: np.ndarray):
    """Global rotation search (~600 SO(3) samples) on centroids, then ICP refine. No scaling."""
    cad_c = cad.mean(0)
    rec_c = rec.mean(0)
    cad0 = cad - cad_c
    rec0 = rec - rec_c
    rng = np.random.default_rng(0)
    cad_s = cad0[rng.choice(len(cad0), min(3000, len(cad0)), replace=False)]
    rec_s = rec0[rng.choice(len(rec0), min(3000, len(rec0)), replace=False)]
    cad_tree = cKDTree(cad_s)

    rots = Rotation.random(576, random_state=0).as_matrix()
    rots = np.concatenate([np.eye(3)[None], rots], axis=0)
    best = (np.inf, np.eye(3), np.zeros(3))
    for R in rots:
        src = rec_s @ R.T
        t = np.zeros(3)
        for _ in range(3):  # a few cheap translation updates (trimmed mean shift)
            d, idx = cad_tree.query(src + t, k=1)
            keep = d <= np.percentile(d, 80)
            t += np.mean(cad_s[idx[keep]] - (src[keep] + t), axis=0)
        d, _ = cad_tree.query(src + t, k=1)
        d2, _ = cKDTree(src + t).query(cad_s, k=1)
        score = float(np.mean(d) + np.mean(d2))
        if score < best[0]:
            best = (score, R, t)

    _, R0, t0 = best
    T0 = np.eye(4)
    T0[:3, :3] = R0
    T0[:3, 3] = t0
    p_src = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(rec0))
    p_dst = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(cad0))
    p_dst.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=0.006, max_nn=30))
    T = T0
    for corr in (0.010, 0.005, 0.0025):
        res = o3d.pipelines.registration.registration_icp(
            p_src, p_dst, corr, T,
            o3d.pipelines.registration.TransformationEstimationPointToPlane(),
            o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=60),
        )
        T = np.asarray(res.transformation)
    rec_aligned = rec0 @ T[:3, :3].T + T[:3, 3]
    return rec_aligned, cad0


def evaluate(rec_path: str, cad_pts: np.ndarray, rec_unit: str):
    if not os.path.exists(rec_path):
        return {"file": rec_path, "error": "missing"}
    rec_pts, info = load_points(rec_path, rec_unit)
    rec_al, cad0 = align_to_cad(rec_pts, cad_pts)
    d_r2c, d_c2r = chamfer_terms(rec_al, cad0)
    mm = 1000.0
    out = {
        "file": os.path.basename(rec_path),
        "triangles": info["triangles"],
        "watertight": info["watertight"],
        "chamfer_mm": round(float((d_r2c.mean() + d_c2r.mean()) * 0.5 * mm), 2),
        "accuracy_mean_mm(rec->cad)": round(float(d_r2c.mean() * mm), 2),
        "completeness_mean_mm(cad->rec)": round(float(d_c2r.mean() * mm), 2),
        "accuracy_p90_mm": round(float(np.percentile(d_r2c, 90) * mm), 2),
        "completeness_p90_mm": round(float(np.percentile(d_c2r, 90) * mm), 2),
    }
    for tau in (2.0, 5.0):
        p = float(np.mean(d_r2c * mm <= tau))
        r = float(np.mean(d_c2r * mm <= tau))
        out[f"fscore@{tau:g}mm"] = round(2 * p * r / max(1e-9, p + r), 3)
    out["aligned_extent_mm"] = np.round((rec_al.max(0) - rec_al.min(0)) * mm, 1).tolist()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cad", required=True)
    ap.add_argument("--cad-unit", default="mm", choices=["m", "cm", "mm", "auto"])
    ap.add_argument("--recon", nargs="+", required=True)
    ap.add_argument("--recon-unit", default="auto", choices=["m", "cm", "mm", "auto"])
    ap.add_argument("--json-out", default=None)
    args = ap.parse_args()

    cad_pts, cad_info = load_points(args.cad, args.cad_unit)
    cad_ext = np.round((cad_pts.max(0) - cad_pts.min(0)) * 1000.0, 1).tolist()
    print(f"CAD {os.path.basename(args.cad)} extent_mm={cad_ext}")
    results = []
    for r in args.recon:
        res = evaluate(r, cad_pts, args.recon_unit)
        results.append(res)
        print(json.dumps(res, ensure_ascii=False))
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump({"cad": args.cad, "cad_extent_mm": cad_ext, "results": results}, f, indent=2)


if __name__ == "__main__":
    main()
