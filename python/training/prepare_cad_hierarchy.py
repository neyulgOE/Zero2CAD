#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Zero2CAD 4-Tier Canonical CAD Hierarchy & Profile Compiler.
Compiles ANY 3D mesh (.stl / .ply / .obj) into:
  - <name>_mesh.ply          (metric Area-Weighted Centroid at origin)
  - <name>_triangles.npz     (13D triangle primitives + vertices + normals + areas)
  - <name>_adjacency.npz     (dual triangle graph edges + dihedral features)
  - <name>_patches.npz       (K=32 BFS geodesic ring patches & hop distances)
  - <name>_regions.npz       (dihedral planar/smooth region IDs)
  - <name>_symmetry.json     (rotational symmetry matrices for ADD-S / InfoNCE)
  - <name>_profile.json      (universal runtime profile)
  - <name>_crease_edges.npy  (1200 sampled 3D crease edge points + normals)
"""

import argparse
from collections import deque
import json
import math
import os
import numpy as np
import open3d as o3d


def build_symmetry_dict(cad_name: str, sym_type: str) -> dict:
    mats = [np.eye(3, dtype=np.float32).tolist()]
    is_sym = True
    if sym_type == "Discrete_C2_Z":
        mats.append([[-1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0]])
    elif sym_type == "Discrete_C4_Z":
        for k in (1, 2, 3):
            a = k * math.pi * 0.5
            c, s = math.cos(a), math.sin(a)
            mats.append([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    elif sym_type == "Discrete_D2":
        mats.append([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]])
        mats.append([[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, -1.0]])
        mats.append([[-1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0]])
    elif sym_type == "Continuous_Z":
        for k in range(1, 36):
            a = k * (2.0 * math.pi / 36.0)
            c, s = math.cos(a), math.sin(a)
            mats.append([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    else:
        sym_type = "None"
        is_sym = False
    return {
        "cad_name": cad_name,
        "is_symmetric": is_sym,
        "symmetry_type": sym_type,
        "rotation_matrices": mats,
    }


def compile_cad_hierarchy(mesh_path: str,
                          cad_name: str,
                          out_dir: str,
                          symmetry_override: str = "preserve",
                          patch_k: int = 32,
                          max_triangles: int = 24000) -> dict:
    os.makedirs(out_dir, exist_ok=True)
    mesh = o3d.io.read_triangle_mesh(mesh_path)
    if mesh.is_empty() or len(mesh.triangles) == 0:
        raise RuntimeError(f"Mesh trống hoặc không hợp lệ: {mesh_path}")

    mesh.remove_degenerate_triangles()
    mesh.remove_duplicated_triangles()
    mesh.remove_duplicated_vertices()
    mesh.remove_unreferenced_vertices()

    if len(mesh.triangles) > max_triangles:
        mesh = mesh.simplify_quadric_decimation(target_number_of_triangles=max_triangles)
        mesh.remove_degenerate_triangles()
        mesh.remove_unreferenced_vertices()

    verts = np.asarray(mesh.vertices, dtype=np.float64)
    tris = np.asarray(mesh.triangles, dtype=np.int32)

    raw_diag = float(np.linalg.norm(verts.max(axis=0) - verts.min(axis=0)))
    is_canon_ply = mesh_path.endswith("_mesh.ply")
    if not is_canon_ply and raw_diag > 8.0:
        verts = verts * 0.001  # mm -> meters

    v0, v1, v2 = verts[tris[:, 0]], verts[tris[:, 1]], verts[tris[:, 2]]
    cross_v = np.cross(v1 - v0, v2 - v0)
    dbl_area = np.linalg.norm(cross_v, axis=1)
    areas = np.maximum(0.5 * dbl_area, 1e-12)
    centers = (v0 + v1 + v2) / 3.0
    c_surf = np.sum(centers * areas[:, None], axis=0) / float(np.sum(areas))
    verts = verts - c_surf[None, :]

    mesh.vertices = o3d.utility.Vector3dVector(verts)
    mesh.compute_vertex_normals()
    mesh.compute_triangle_normals()

    canon_ply = os.path.join(out_dir, f"{cad_name}_mesh.ply")
    o3d.io.write_triangle_mesh(canon_ply, mesh, write_ascii=False)

    verts_f = np.asarray(mesh.vertices, dtype=np.float32)
    v0 = verts_f[tris[:, 0]]
    v1 = verts_f[tris[:, 1]]
    v2 = verts_f[tris[:, 2]]
    centers = ((v0 + v1 + v2) / 3.0).astype(np.float32)
    normals = np.asarray(mesh.triangle_normals, dtype=np.float32)
    n_len = np.linalg.norm(normals, axis=1, keepdims=True) + 1e-8
    normals = (normals / n_len).astype(np.float32)

    e0 = v1 - v0
    e1 = v2 - v1
    e2 = v0 - v2
    l0 = np.linalg.norm(e0, axis=1)
    l1 = np.linalg.norm(e1, axis=1)
    l2 = np.linalg.norm(e2, axis=1)
    edge_lengths = np.stack([l0, l1, l2], axis=1).astype(np.float32)
    areas_f = (0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)).astype(np.float32)

    u0 = e0 / np.maximum(l0[:, None], 1e-8)
    u1 = e1 / np.maximum(l1[:, None], 1e-8)
    u2 = e2 / np.maximum(l2[:, None], 1e-8)
    a0 = np.arccos(np.clip(np.sum(u0 * (-u2), axis=1), -1.0, 1.0))
    a1 = np.arccos(np.clip(np.sum(u1 * (-u0), axis=1), -1.0, 1.0))
    a2 = np.arccos(np.clip(np.sum(u2 * (-u1), axis=1), -1.0, 1.0))
    angles = np.stack([a0, a1, a2], axis=1).astype(np.float32)

    features_13d = np.concatenate(
        [centers, normals, areas_f[:, None], edge_lengths, angles], axis=1
    ).astype(np.float32)
    tri_vertices = np.stack([v0, v1, v2], axis=1).astype(np.float32)

    np.savez_compressed(
        os.path.join(out_dir, f"{cad_name}_triangles.npz"),
        features=features_13d,
        centers=centers,
        normals=normals,
        areas=areas_f,
        vertices=tri_vertices,
    )

    # Build Dual Triangle Adjacency + Crease Edges + Dihedral Regions
    M = len(tris)
    edge_to_tris = {}
    for ti, (ia, ib, ic) in enumerate(tris):
        for u, v in ((ia, ib), (ib, ic), (ic, ia)):
            key = (int(u), int(v)) if u < v else (int(v), int(u))
            edge_to_tris.setdefault(key, []).append(ti)

    nbrs = [[] for _ in range(M)]
    adj_edges = []
    adj_feats = []
    crease_segs = []
    crease_nrms = []
    crease_lens = []
    cos_reg = math.cos(math.radians(15.0))
    cos_crease = math.cos(math.radians(28.0))

    for (u, v), tlist in edge_to_tris.items():
        p0, p1 = verts_f[u], verts_f[v]
        elen = float(np.linalg.norm(p1 - p0))
        if len(tlist) == 1 and elen > 1e-5:
            crease_segs.append((p0, p1))
            crease_nrms.append(normals[tlist[0]])
            crease_lens.append(elen)
        elif len(tlist) >= 2:
            t0, t1 = tlist[0], tlist[1]
            nbrs[t0].append(t1)
            nbrs[t1].append(t0)
            dot_n = float(np.clip(np.dot(normals[t0], normals[t1]), -1.0, 1.0))
            adj_edges.append((t0, t1))
            adj_feats.append((1.0 - dot_n, elen))
            if dot_n < cos_crease and elen > 1e-5:
                avg_n = normals[t0] + normals[t1]
                nl = float(np.linalg.norm(avg_n))
                crease_segs.append((p0, p1))
                crease_nrms.append(avg_n / nl if nl > 1e-6 else normals[t0])
                crease_lens.append(elen)

    if adj_edges:
        np.savez_compressed(
            os.path.join(out_dir, f"{cad_name}_adjacency.npz"),
            edges=np.asarray(adj_edges, dtype=np.int32),
            edge_features=np.asarray(adj_feats, dtype=np.float32),
        )
    else:
        np.savez_compressed(
            os.path.join(out_dir, f"{cad_name}_adjacency.npz"),
            edges=np.zeros((0, 2), dtype=np.int32),
            edge_features=np.zeros((0, 2), dtype=np.float32),
        )

    # Dihedral Region Connected Components
    region_ids = np.full(M, -1, dtype=np.int32)
    num_regions = 0
    for i in range(M):
        if region_ids[i] >= 0:
            continue
        region_ids[i] = num_regions
        seed_n = normals[i]
        q = deque([i])
        while q:
            cur = q.popleft()
            for nb in nbrs[cur]:
                if region_ids[nb] < 0 and float(np.dot(normals[nb], seed_n)) >= cos_reg:
                    region_ids[nb] = num_regions
                    q.append(nb)
        num_regions += 1

    np.savez_compressed(os.path.join(out_dir, f"{cad_name}_regions.npz"), region_ids=region_ids)

    # K=32 Geodesic BFS Patch Ring per triangle (with spatial KD fallback if disconnected)
    from scipy.spatial import cKDTree
    kdtree = cKDTree(centers) if M > 1 else None
    patch_indices = np.zeros((M, patch_k), dtype=np.int32)
    patch_hops = np.zeros((M, patch_k), dtype=np.int32)

    visited = np.full(M, -1, dtype=np.int32)
    for i in range(M):
        visited[i] = i
        p_idx = [i]
        p_hop = [0]
        q = deque([(i, 0)])
        while q and len(p_idx) < patch_k:
            u, h = q.popleft()
            for nb in nbrs[u]:
                if visited[nb] != i:
                    visited[nb] = i
                    p_idx.append(nb)
                    p_hop.append(h + 1)
                    if len(p_idx) >= patch_k:
                        break
                    q.append((nb, h + 1))
        if len(p_idx) < patch_k and kdtree is not None:
            _, nn_idx = kdtree.query(centers[i], k=min(M, patch_k * 2))
            for cand in np.atleast_1d(nn_idx):
                c_int = int(cand)
                if visited[c_int] != i:
                    visited[c_int] = i
                    p_idx.append(c_int)
                    p_hop.append(4)
                    if len(p_idx) >= patch_k:
                        break
        while len(p_idx) < patch_k:
            p_idx.append(i)
            p_hop.append(0)
        patch_indices[i] = p_idx[:patch_k]
        patch_hops[i] = p_hop[:patch_k]

    np.savez_compressed(
        os.path.join(out_dir, f"{cad_name}_patches.npz"),
        patch_indices=patch_indices,
        patch_triangle_indices=patch_indices,
        patch_hops=patch_hops,
    )

    # Sample 1200 3D Crease Edge Points + Normals
    rng = np.random.default_rng(42)
    if crease_segs:
        clens = np.asarray(crease_lens, dtype=np.float64)
        probs = clens / np.sum(clens)
        chosen = rng.choice(len(crease_segs), size=1200, replace=True, p=probs)
        alphas = rng.uniform(0.0, 1.0, size=1200)
        c_rows = [
            np.concatenate([(1.0 - a) * crease_segs[idx][0] + a * crease_segs[idx][1], crease_nrms[idx]])
            for idx, a in zip(chosen, alphas)
        ]
        crease_pts = np.asarray(c_rows, dtype=np.float32)
    else:
        pcd = mesh.sample_points_uniformly(number_of_points=1200)
        crease_pts = np.hstack([np.asarray(pcd.points, dtype=np.float32),
                                np.asarray(pcd.normals, dtype=np.float32)])
    np.save(os.path.join(out_dir, f"{cad_name}_crease_edges.npy"), crease_pts)

    # Symmetry JSON
    sym_path = os.path.join(out_dir, f"{cad_name}_symmetry.json")
    sym_type = "None"
    if symmetry_override == "preserve" and os.path.isfile(sym_path):
        with open(sym_path, "r", encoding="utf-8") as f:
            sym_type = json.load(f).get("symmetry_type", "None")
    elif symmetry_override not in ("preserve", "auto", ""):
        sym_type = symmetry_override
    else:
        ext_xyz = verts_f.max(axis=0) - verts_f.min(axis=0)
        xy_ratio = min(ext_xyz[0], ext_xyz[1]) / max(ext_xyz[0], ext_xyz[1], 1e-6)
        if xy_ratio > 0.94 and num_regions <= 8:
            sym_type = "Continuous_Z"
    with open(sym_path, "w", encoding="utf-8") as f:
        json.dump(build_symmetry_dict(cad_name, sym_type), f, indent=2)

    # Universal Profile JSON
    bmin = verts_f.min(axis=0).tolist()
    bmax = verts_f.max(axis=0).tolist()
    diag_m = float(np.linalg.norm(verts_f.max(axis=0) - verts_f.min(axis=0)))
    is_floor = (diag_m >= 0.55) or ("TABLE" in cad_name.upper())
    profile = {
        "cad_name": cad_name,
        "placement_mode": "FLOOR_STANDING" if is_floor else "FREE_6DOF",
        "real_bounding_diag_m": diag_m,
        "cad_min_xyz_m": bmin,
        "cad_max_xyz_m": bmax,
        "symmetry_type": sym_type,
        "num_triangles": int(M),
        "num_regions": int(num_regions),
    }
    with open(os.path.join(out_dir, f"{cad_name}_profile.json"), "w", encoding="utf-8") as f:
        json.dump(profile, f, indent=2)

    return profile


def main():
    ap = argparse.ArgumentParser(description="Compile 4-tier Canonical CAD Hierarchy & Profile")
    ap.add_argument("--mesh", required=True, help="Input .stl / .ply / .obj path")
    ap.add_argument("--cad-name", required=True, help="Canonical CAD identifier")
    ap.add_argument("--out-dir", required=True, help="Output CAD_DATA/<cad_name> directory")
    ap.add_argument("--symmetry", default="preserve",
                    help="preserve | auto | None | Discrete_C2_Z | Discrete_C4_Z | Discrete_D2 | Continuous_Z")
    args = ap.parse_args()

    prof = compile_cad_hierarchy(args.mesh, args.cad_name, args.out_dir, args.symmetry)
    print(f"[HIERARCHY OK] {args.cad_name}: {prof['num_triangles']} tris | "
          f"{prof['num_regions']} regions | sym={prof['symmetry_type']} | diag={prof['real_bounding_diag_m']*1000:.1f} mm")


if __name__ == "__main__":
    main()
