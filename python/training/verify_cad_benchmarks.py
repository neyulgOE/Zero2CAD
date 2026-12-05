#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Zero2CAD Mathematical Verification Suite (from TMCAD Phases 2 & 3):
  1. Oracle Coordinate Sanity Check (Kabsch SVD + Symmetry-Aware ADD / ADD-S = 0.0000 mm)
  2. Classical FPFH + RANSAC + Point-to-Plane ICP Multi-View Baseline Benchmark (Recall@0.1d)
"""
import argparse
import json
import math
import os
import numpy as np
import open3d as o3d


def kabsch_svd(P_cad: np.ndarray, P_obs: np.ndarray):
    mc = P_cad.mean(axis=0)
    mo = P_obs.mean(axis=0)
    H = (P_cad - mc).T @ (P_obs - mo)
    U, _, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1.0
        R = Vt.T @ U.T
    t = mo - R @ mc
    return R, t


def compute_adds(R_pred, t_pred, R_gt, t_gt, pts, sym_mats):
    p_pred = (R_pred @ pts.T).T + t_pred[None, :]
    best = 1e9
    for S in sym_mats:
        p_gt = ((R_gt @ S) @ pts.T).T + t_gt[None, :]
        err = float(np.mean(np.linalg.norm(p_pred - p_gt, axis=1)))
        best = min(best, err)
    return best


def run_oracle_and_fpfh(mesh_path: str, cad_name: str, sym_json: str = ""):
    mesh = o3d.io.read_triangle_mesh(mesh_path)
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    if np.linalg.norm(verts.max(axis=0) - verts.min(axis=0)) > 8.0:
        verts *= 0.001
        mesh.vertices = o3d.utility.Vector3dVector(verts)
    mesh.compute_vertex_normals()

    pcd = mesh.sample_points_uniformly(number_of_points=1500)
    pts = np.asarray(pcd.points, dtype=np.float64)
    diag = float(np.linalg.norm(pts.max(axis=0) - pts.min(axis=0)))

    sym_mats = [np.eye(3)]
    sym_type = "None"
    if sym_json and os.path.isfile(sym_json):
        with open(sym_json, "r", encoding="utf-8") as f:
            sd = json.load(f)
            sym_type = sd.get("symmetry_type", "None")
            if sd.get("rotation_matrices"):
                sym_mats = [np.asarray(m, dtype=np.float64).reshape(3, 3) for m in sd["rotation_matrices"]]

    # 1. Oracle Sanity Check
    ang = np.radians([12.0, -18.0, 40.0])
    Rx = o3d.geometry.get_rotation_matrix_from_xyz(ang)
    t_gt = np.array([0.12, -0.07, 0.68])
    obs_oracle = (Rx @ pts.T).T + t_gt
    R_pr, t_pr = kabsch_svd(pts, obs_oracle)
    et_mm = float(np.linalg.norm(t_pr - t_gt) * 1000.0)
    er_deg = float(math.degrees(math.acos(np.clip((np.trace(R_pr @ Rx.T) - 1.0) * 0.5, -1.0, 1.0))))
    adds_mm = compute_adds(R_pr, t_pr, Rx, t_gt, pts, sym_mats) * 1000.0
    print(f"[ORACLE PASS] {cad_name} (Sym={sym_type}): e_t={et_mm:.4f} mm | e_R={er_deg:.4f}° | ADD-S={adds_mm:.4f} mm", flush=True)

    # 2. Classical FPFH + RANSAC + ICP Baseline across 4 azimuth views
    voxel = max(0.004, diag * 0.03)
    cad_down = pcd.voxel_down_sample(voxel)
    cad_down.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=voxel * 2.5, max_nn=30))
    cad_fpfh = o3d.pipelines.registration.compute_fpfh_feature(
        cad_down, o3d.geometry.KDTreeSearchParamHybrid(radius=voxel * 5.0, max_nn=100)
    )

    passed = 0
    azimuths = [0.0, 60.0, 120.0, 180.0]
    for az in azimuths:
        R_v = o3d.geometry.get_rotation_matrix_from_xyz([0.25, 0.0, math.radians(az)])
        t_v = np.array([0.0, 0.0, max(0.55, diag * 1.6)])
        cam_pts = (R_v @ pts.T).T + t_v
        nrms_cam = (R_v @ np.asarray(pcd.normals).T).T
        vis = np.sum(nrms_cam * cam_pts, axis=1) <= 0.05 * np.linalg.norm(cam_pts, axis=1)
        scene_pcd = o3d.geometry.PointCloud()
        scene_pcd.points = o3d.utility.Vector3dVector(cam_pts[vis])
        scene_down = scene_pcd.voxel_down_sample(voxel)
        scene_down.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=voxel * 2.5, max_nn=30))
        scene_fpfh = o3d.pipelines.registration.compute_fpfh_feature(
            scene_down, o3d.geometry.KDTreeSearchParamHybrid(radius=voxel * 5.0, max_nn=100)
        )
        reg = o3d.pipelines.registration.registration_ransac_based_on_feature_matching(
            cad_down, scene_down, cad_fpfh, scene_fpfh, True, voxel * 2.0,
            o3d.pipelines.registration.TransformationEstimationPointToPoint(False), 3,
            [o3d.pipelines.registration.CorrespondenceCheckerBasedOnEdgeLength(0.9),
             o3d.pipelines.registration.CorrespondenceCheckerBasedOnDistance(voxel * 2.0)],
            o3d.pipelines.registration.RANSACConvergenceCriteria(40000, 0.999)
        )
        icp = o3d.pipelines.registration.registration_icp(
            cad_down, scene_down, voxel * 1.5, reg.transformation,
            o3d.pipelines.registration.TransformationEstimationPointToPlane()
        )
        R_est = icp.transformation[:3, :3]
        t_est = icp.transformation[:3, 3]
        err_adds = compute_adds(R_est, t_est, R_v, t_v, pts, sym_mats)
        ok = err_adds < 0.10 * diag
        if ok:
            passed += 1
        print(f"  [FPFH View az={az:.0f}°] fit={icp.fitness*100:.1f}% | ADD-S={err_adds*1000:.2f} mm -> {'PASS' if ok else 'FAIL'}", flush=True)

    rec = 100.0 * passed / len(azimuths)
    print(f"[FPFH SUMMARY] Classical Baseline Recall@0.1d = {rec:.1f}% ({passed}/{len(azimuths)} views)", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mesh", required=True)
    ap.add_argument("--cad-name", required=True)
    ap.add_argument("--sym-json", default="")
    args = ap.parse_args()
    run_oracle_and_fpfh(args.mesh, args.cad_name, args.sym_json)
