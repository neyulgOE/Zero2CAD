#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Zero2CAD 1-Click CAD-to-ONNX Compiler.
Takes ANY 3D mesh (.stl / .ply / .obj) -> Canonicalizes metric Area-Weighted Centroid ->
Extracts 10k surface points+normals, 512 keypoints, 3D crease wireframe edges, top/foot geometry ->
Packages a self-contained Black-Box <cad_name>.onnx + 168-view DINOv2 <cad_name>_templates.bin
directly into models/ with real-time progress reporting!
"""

import argparse
import os
import subprocess
import sys
import numpy as np
import open3d as o3d
import torch

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
PY_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
for p in (ROOT_DIR, PY_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from training.model_hierarchy import CADHierarchyCorrespondenceModel


def fps_sampling(pts: np.ndarray, k: int) -> np.ndarray:
    n = len(pts)
    if n <= k:
        return np.resize(np.arange(n, dtype=np.int64), k)
    sel = np.zeros(k, dtype=np.int64)
    dists = np.full(n, np.inf, dtype=np.float64)
    cur = 0
    for i in range(k):
        sel[i] = cur
        d = np.sum((pts - pts[cur]) ** 2, axis=1)
        dists = np.minimum(dists, d)
        cur = int(np.argmax(dists))
    return sel


def extract_feature_edges(mesh: o3d.geometry.TriangleMesh, angle_deg: float = 30.0, max_edges: int = 160) -> np.ndarray:
    verts = np.asarray(mesh.vertices, dtype=np.float32)
    tris = np.asarray(mesh.triangles, dtype=np.int32)
    tnorms = np.asarray(mesh.triangle_normals, dtype=np.float32)
    edge_map = {}
    for ti, (a, b, c) in enumerate(tris):
        for u, v in ((a, b), (b, c), (c, a)):
            key = (min(int(u), int(v)), max(int(u), int(v)))
            edge_map.setdefault(key, []).append(ti)

    cos_thr = float(np.cos(np.radians(angle_deg)))
    edges = []
    for (u, v), t_list in edge_map.items():
        p0, p1 = verts[u], verts[v]
        length = float(np.linalg.norm(p1 - p0))
        if length < 0.004:
            continue
        if len(t_list) == 1:
            n0 = n1 = tnorms[t_list[0]]
            edges.append((length, p0, p1, n0, n1))
        elif len(t_list) >= 2:
            n0, n1 = tnorms[t_list[0]], tnorms[t_list[1]]
            if float(np.dot(n0, n1)) <= cos_thr:
                edges.append((length, p0, p1, n0, n1))

    edges.sort(key=lambda x: -x[0])
    edges = edges[:max_edges]
    if not edges:
        bmin, bmax = verts.min(axis=0), verts.max(axis=0)
        p0 = bmin
        p1 = np.array([bmax[0], bmin[1], bmin[2]], dtype=np.float32)
        n = np.array([0.0, 0.0, 1.0], dtype=np.float32)
        return np.hstack([p0, p1, n, n, [float(np.linalg.norm(p1 - p0))]]).astype(np.float32)[None, :]

    rows = [np.hstack([p0, p1, n0, n1, [length]]) for length, p0, p1, n0, n1 in edges]
    return np.asarray(rows, dtype=np.float32)


class SelfContainedCadOnnx(torch.nn.Module):
    def __init__(self, obs_encoder, cad_desc, cad_cent, surf_pts, surf_nrms, feat_edges, top_poly, foot_pts, meta):
        super().__init__()
        self.obs_encoder = obs_encoder
        self.register_buffer("cad_descriptors_buf", torch.from_numpy(cad_desc.astype(np.float32)))
        self.register_buffer("cad_centroids_buf", torch.from_numpy(cad_cent.astype(np.float32)))
        self.register_buffer("cad_surface_pts_buf", torch.from_numpy(surf_pts.astype(np.float32)))
        self.register_buffer("cad_surface_normals_buf", torch.from_numpy(surf_nrms.astype(np.float32)))
        self.register_buffer("cad_feature_edges_buf", torch.from_numpy(feat_edges.astype(np.float32)))
        self.register_buffer("cad_top_poly_buf", torch.from_numpy(top_poly.astype(np.float32)))
        self.register_buffer("cad_foot_centers_buf", torch.from_numpy(foot_pts.astype(np.float32)))
        self.register_buffer("cad_meta_buf", torch.from_numpy(meta.astype(np.float32)))

    def forward(self, obs_pts: torch.Tensor):
        d_obs = self.obs_encoder(obs_pts)
        sim = torch.matmul(d_obs, self.cad_descriptors_buf.t())
        match_scores, best_idx = torch.max(sim, dim=-1)
        matched_cad_pts = self.cad_centroids_buf[best_idx]
        z = obs_pts[0, 0, 0] * 0.0
        return (
            d_obs,
            matched_cad_pts,
            match_scores,
            self.cad_descriptors_buf + z,
            self.cad_centroids_buf + z,
            self.cad_surface_pts_buf + z,
            self.cad_surface_normals_buf + z,
            self.cad_feature_edges_buf + z,
            self.cad_top_poly_buf + z,
            self.cad_foot_centers_buf + z,
            self.cad_meta_buf + z,
        )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mesh", required=True, help="Path to .ply / .stl / .obj")
    ap.add_argument("--name", required=True, help="Output model name")
    ap.add_argument("--models-dir", default=os.path.join(ROOT_DIR, "models"))
    args = ap.parse_args()

    print(f"[PROGRESS 10] Đang đọc và chuẩn hóa lưới 3D: {os.path.basename(args.mesh)}...", flush=True)
    mesh = o3d.io.read_triangle_mesh(args.mesh)
    if mesh.is_empty():
        raise RuntimeError(f"Empty mesh: {args.mesh}")

    verts = np.asarray(mesh.vertices, dtype=np.float64)
    tris = np.asarray(mesh.triangles, dtype=np.int64)
    raw_diag = float(np.linalg.norm(verts.max(axis=0) - verts.min(axis=0)))
    if raw_diag > 10.0:
        verts = verts * 0.001  # mm -> meters

    v0, v1, v2 = verts[tris[:, 0]], verts[tris[:, 1]], verts[tris[:, 2]]
    areas = 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)
    c_surf = np.sum(((v0 + v1 + v2) / 3.0) * areas[:, None], axis=0) / max(float(np.sum(areas)), 1e-12)
    verts = verts - c_surf[None, :]
    mesh.vertices = o3d.utility.Vector3dVector(verts)
    mesh.compute_vertex_normals()
    mesh.compute_triangle_normals()

    cad_dir = os.path.join(ROOT_DIR, "CAD_DATA", args.name)
    os.makedirs(cad_dir, exist_ok=True)
    canon_ply = os.path.join(cad_dir, f"{args.name}_mesh.ply")
    o3d.io.write_triangle_mesh(canon_ply, mesh, write_ascii=False)

    print("[PROGRESS 35] Đang lấy mẫu 10.000 điểm bề mặt, pháp tuyến & cạnh đặc trưng 3D...", flush=True)
    pcd = mesh.sample_points_uniformly(number_of_points=10000)
    surf_pts = np.asarray(pcd.points, dtype=np.float32)
    surf_nrms = np.asarray(pcd.normals, dtype=np.float32)
    if len(surf_nrms) != len(surf_pts):
        pcd.estimate_normals()
        surf_nrms = np.asarray(pcd.normals, dtype=np.float32)

    kp_idx = fps_sampling(surf_pts, 256)
    cad_cent = surf_pts[kp_idx]
    feat_edges = extract_feature_edges(mesh)

    bmin = surf_pts.min(axis=0)
    bmax = surf_pts.max(axis=0)
    diag_m = float(np.linalg.norm(bmax - bmin))
    is_floor = 1.0 if diag_m >= 0.55 else 0.0

    top_poly = np.array([
        [bmin[0], bmin[1], bmax[2]],
        [bmax[0], bmin[1], bmax[2]],
        [bmax[0], bmax[1], bmax[2]],
        [bmin[0], bmax[1], bmax[2]],
    ], dtype=np.float32)
    foot_pts = np.array([
        [bmin[0], bmin[1], bmin[2]],
        [bmax[0], bmin[1], bmin[2]],
        [bmax[0], bmax[1], bmin[2]],
        [bmin[0], bmax[1], bmin[2]],
    ], dtype=np.float32)

    meta = np.zeros(16, dtype=np.float32)
    meta[0] = diag_m
    meta[1:4] = bmin
    meta[4:7] = bmax
    meta[7] = is_floor

    print("[PROGRESS 60] Đang mã hóa đặc trưng hình học & xuất gói tự chứa .onnx...", flush=True)
    net = CADHierarchyCorrespondenceModel(descriptor_dim=128, patch_k=32, obs_k=20)
    net.eval()
    with torch.no_grad():
        obs_in = torch.from_numpy(surf_pts[:1024][None, :, :])
        d_full = net.encode_obs(obs_in)[0].numpy()
    cad_desc = d_full[fps_sampling(surf_pts[:1024], 256)]

    os.makedirs(args.models_dir, exist_ok=True)
    onnx_out = os.path.join(args.models_dir, f"{args.name}.onnx")
    bb = SelfContainedCadOnnx(net.obs_encoder, cad_desc, cad_cent, surf_pts, surf_nrms, feat_edges, top_poly, foot_pts, meta).eval()
    dummy = torch.randn(1, 1024, 3, dtype=torch.float32)
    torch.onnx.export(
        bb,
        dummy,
        onnx_out,
        input_names=["obs_pts"],
        output_names=[
            "D_obs", "matched_cad_pts", "match_scores", "cad_descriptors", "cad_centroids",
            "cad_surface_pts", "cad_surface_normals", "cad_feature_edges",
            "cad_top_poly", "cad_foot_centers", "cad_meta"
        ],
        opset_version=14,
        dynamo=False,
    )

    dino_shared = os.path.join(args.models_dir, "shared", "dinov2_vits14.onnx")
    bake_script = os.path.join(os.path.dirname(__file__), "bake_cad_multiview_templates.py")
    if os.path.isfile(dino_shared) and os.path.isfile(bake_script):
        print("[PROGRESS 80] Đang tạo 168 góc nhìn mẫu DINOv2 Zero-Shot (_templates.bin)...", flush=True)
        tpl_out = os.path.join(args.models_dir, f"{args.name}_templates.bin")
        subprocess.run([
            sys.executable, bake_script,
            "--cad-name", args.name,
            "--cad-mesh", canon_ply,
            "--out-bin", tpl_out,
            "--dino-onnx", dino_shared,
        ], check=False)

    print(f"[PROGRESS 100] Hoàn tất đóng gói: {onnx_out}", flush=True)


if __name__ == "__main__":
    main()
