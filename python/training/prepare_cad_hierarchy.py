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
    from itertools import permutations, product
    mats = [np.eye(3, dtype=np.float32).tolist()]
    is_sym = True
    if sym_type in ("Discrete_C2_Z", "Discrete_C2_X", "Discrete_C2_Y"):
        if sym_type == "Discrete_C2_Z":
            mats.append([[-1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0]])
        elif sym_type == "Discrete_C2_X":
            mats.append([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]])
        else:
            mats.append([[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, -1.0]])
    elif sym_type == "Discrete_C4_Z":
        for k in (1, 2, 3):
            a = k * math.pi * 0.5
            c, s = math.cos(a), math.sin(a)
            mats.append([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    elif sym_type == "Discrete_D2":
        mats.append([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]])
        mats.append([[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, -1.0]])
        mats.append([[-1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0]])
    elif sym_type == "Discrete_D4_Z":
        mats = []
        for flip in (1.0, -1.0):
            Rx = np.array([[1.0, 0.0, 0.0], [0.0, flip, 0.0], [0.0, 0.0, flip]], dtype=np.float32)
            for k in range(4):
                a = k * math.pi * 0.5
                c, s = math.cos(a), math.sin(a)
                Rz = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
                mats.append((Rz @ Rx).tolist())
    elif sym_type == "Octahedral_24":
        mats = []
        for p in permutations((0, 1, 2)):
            for sx, sy, sz in product((-1.0, 1.0), repeat=3):
                M = np.zeros((3, 3), dtype=np.float32)
                M[0, p[0]] = sx
                M[1, p[1]] = sy
                M[2, p[2]] = sz
                if np.linalg.det(M) > 0.5:
                    mats.append(M.tolist())
    elif sym_type in ("Continuous_Z", "Continuous_X", "Continuous_Y"):
        ax_i = {"Continuous_X": 0, "Continuous_Y": 1, "Continuous_Z": 2}[sym_type]
        for k in range(1, 36):
            a = k * (2.0 * math.pi / 36.0)
            c, s = math.cos(a), math.sin(a)
            M = np.eye(3, dtype=np.float32)
            j0, j1 = (ax_i + 1) % 3, (ax_i + 2) % 3
            M[j0, j0] = c; M[j0, j1] = -s
            M[j1, j0] = s; M[j1, j1] = c
            mats.append(M.tolist())
    else:
        sym_type = "None"
        is_sym = False
    return {
        "cad_name": cad_name,
        "is_symmetric": is_sym,
        "symmetry_type": sym_type,
        "rotation_matrices": mats,
        "symmetry_transforms": mats,
    }


def _rot_axis_angle(axis_idx: int, deg: float) -> np.ndarray:
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    M = np.eye(3, dtype=np.float64)
    j0, j1 = (axis_idx + 1) % 3, (axis_idx + 2) % 3
    M[j0, j0] = c; M[j0, j1] = -s
    M[j1, j0] = s; M[j1, j1] = c
    return M


def detect_3d_geometric_symmetry(tri_vertices: np.ndarray, areas_f: np.ndarray, diag_m: float) -> str:
    """Detect exact 3D geometric symmetry group using bidirectional 95th-percentile Chamfer test."""
    from scipy.spatial import cKDTree
    if len(tri_vertices) == 0 or diag_m <= 1e-6:
        return "None"
    rng = np.random.default_rng(42)
    probs = np.maximum(areas_f.astype(np.float64), 0.0)
    tot = float(np.sum(probs))
    probs = probs / tot if tot > 1e-12 else (np.ones(len(tri_vertices), dtype=np.float64) / len(tri_vertices))
    n_ref = 10000
    ti = rng.choice(len(tri_vertices), size=n_ref, replace=True, p=probs)
    r1 = np.sqrt(rng.random(n_ref))[:, None]
    r2 = rng.random(n_ref)[:, None]
    pts_ref = ((1.0 - r1) * tri_vertices[ti, 0] + (r1 * (1.0 - r2)) * tri_vertices[ti, 1] + (r1 * r2) * tri_vertices[ti, 2]).astype(np.float64)
    pts_q = pts_ref[:1500]

    tree = cKDTree(pts_ref)
    tol = max(0.0025, 0.035 * float(diag_m))

    def _passes(R: np.ndarray) -> bool:
        d1, _ = tree.query(pts_q @ R.T)
        d2, _ = tree.query(pts_q @ R)
        return max(float(np.percentile(d1, 95)), float(np.percentile(d2, 95))) <= tol

    for ax_idx, ax_name in ((2, "Z"), (1, "Y"), (0, "X")):
        if all(_passes(_rot_axis_angle(ax_idx, d)) for d in (37.0, 73.0, 137.0)):
            return f"Continuous_{ax_name}"

    rx90 = _rot_axis_angle(0, 90.0)
    ry90 = _rot_axis_angle(1, 90.0)
    rz90 = _rot_axis_angle(2, 90.0)
    if _passes(rx90) and _passes(ry90) and _passes(rz90):
        return "Octahedral_24"

    rx180 = _rot_axis_angle(0, 180.0)
    ry180 = _rot_axis_angle(1, 180.0)
    rz180 = _rot_axis_angle(2, 180.0)
    if _passes(rz90) and _passes(rx180):
        return "Discrete_D4_Z"
    if _passes(rz90):
        return "Discrete_C4_Z"
    if _passes(rx180) and _passes(ry180):
        return "Discrete_D2"
    if _passes(rz180):
        return "Discrete_C2_Z"
    if _passes(ry180):
        return "Discrete_C2_Y"
    if _passes(rx180):
        return "Discrete_C2_X"
    return "None"


def _subdivide_oversized_triangles(
    verts: np.ndarray,
    tris: np.ndarray,
    vcols: np.ndarray,
    max_edge: float,
    max_tris: int = 9000,
):
    """Watertight midpoint subdivision of edges exceeding max_edge (handles sparse STL CAD meshes)."""
    has_vc = vcols is not None and len(vcols) == len(verts)
    for _ in range(8):
        if len(tris) == 0 or len(tris) >= max_tris:
            break
        v0, v1, v2 = verts[tris[:, 0]], verts[tris[:, 1]], verts[tris[:, 2]]
        l0 = np.linalg.norm(v1 - v0, axis=1)
        l1 = np.linalg.norm(v2 - v1, axis=1)
        l2 = np.linalg.norm(v0 - v2, axis=1)
        split_e0 = l0 > max_edge
        split_e1 = l1 > max_edge
        split_e2 = l2 > max_edge
        if not (np.any(split_e0) or np.any(split_e1) or np.any(split_e2)):
            break

        edge_mid_map = {}
        new_verts_list = [verts]
        new_cols_list = [vcols] if has_vc else []
        next_vid = len(verts)

        def _get_mid(u: int, v: int) -> int:
            nonlocal next_vid
            key = (u, v) if u < v else (v, u)
            mid = edge_mid_map.get(key)
            if mid is None:
                mid = next_vid
                next_vid += 1
                edge_mid_map[key] = mid
            return mid

        # Pre-register all long edges
        for ti, (ia, ib, ic) in enumerate(tris):
            if split_e0[ti]:
                _get_mid(int(ia), int(ib))
            if split_e1[ti]:
                _get_mid(int(ib), int(ic))
            if split_e2[ti]:
                _get_mid(int(ic), int(ia))

        if edge_mid_map:
            add_v = np.empty((len(edge_mid_map), 3), dtype=np.float64)
            add_c = np.empty((len(edge_mid_map), 3), dtype=np.float64) if has_vc else None
            base_id = len(verts)
            for (u, v), mid_id in edge_mid_map.items():
                add_v[mid_id - base_id] = 0.5 * (verts[u] + verts[v])
                if has_vc:
                    add_c[mid_id - base_id] = 0.5 * (vcols[u] + vcols[v])
            new_verts_list.append(add_v)
            if has_vc:
                new_cols_list.append(add_c)

        new_tris = []
        for ia, ib, ic in tris:
            a, b, c = int(ia), int(ib), int(ic)
            mab = edge_mid_map.get((a, b) if a < b else (b, a), -1)
            mbc = edge_mid_map.get((b, c) if b < c else (c, b), -1)
            mca = edge_mid_map.get((c, a) if c < a else (a, c), -1)
            cnt = int(mab >= 0) + int(mbc >= 0) + int(mca >= 0)
            if cnt == 0:
                new_tris.append((a, b, c))
            elif cnt == 1:
                if mab >= 0:
                    new_tris.append((a, mab, c)); new_tris.append((mab, b, c))
                elif mbc >= 0:
                    new_tris.append((a, b, mbc)); new_tris.append((a, mbc, c))
                else:
                    new_tris.append((a, b, mca)); new_tris.append((mca, b, c))
            elif cnt == 2:
                if mab < 0:
                    new_tris.append((a, b, mbc)); new_tris.append((a, mbc, mca)); new_tris.append((mbc, c, mca))
                elif mbc < 0:
                    new_tris.append((a, mab, mca)); new_tris.append((mab, b, c)); new_tris.append((mab, c, mca))
                else:
                    new_tris.append((a, mab, c)); new_tris.append((mab, mbc, c)); new_tris.append((mab, b, mbc))
            else:
                new_tris.append((a, mab, mca))
                new_tris.append((mab, b, mbc))
                new_tris.append((mca, mbc, c))
                new_tris.append((mab, mbc, mca))

        verts = np.vstack(new_verts_list)
        if has_vc:
            vcols = np.vstack(new_cols_list)
        tris = np.asarray(new_tris, dtype=np.int32)
    return verts, tris, vcols


def _ensure_outward_winding(verts: np.ndarray, tris: np.ndarray, diag_m: float) -> np.ndarray:
    """Verify outward face normals using area-weighted dense surface sampling across 26 views."""
    if len(tris) == 0:
        return tris
    v0, v1, v2 = verts[tris[:, 0]], verts[tris[:, 1]], verts[tris[:, 2]]
    fn_raw = np.cross(v1 - v0, v2 - v0)
    fl = np.linalg.norm(fn_raw, axis=1)
    areas = 0.5 * fl
    ok_t = fl > 1e-12
    total_area = float(np.sum(areas))
    if not np.any(ok_t) or total_area <= 1e-16:
        return tris

    fn = np.zeros_like(fn_raw)
    fn[ok_t] = fn_raw[ok_t] / fl[ok_t, None]

    rng = np.random.default_rng(42)
    probs = areas / total_area
    n_s = 4096
    ti = rng.choice(len(tris), size=n_s, replace=True, p=probs)
    r1 = np.sqrt(rng.random(n_s))[:, None]
    r2 = rng.random(n_s)[:, None]
    pts = (1.0 - r1) * v0[ti] + (r1 * (1.0 - r2)) * v1[ti] + (r1 * r2) * v2[ti]
    nrms = fn[ti]

    c_mid = 0.5 * (verts.min(axis=0) + verts.max(axis=0))
    dist = 3.0 * max(diag_m, 1e-4)
    out_hits = 0
    in_hits = 0
    g = 16
    for sx in (-1, 0, 1):
        for sy in (-1, 0, 1):
            for sz in (-1, 0, 1):
                if sx == 0 and sy == 0 and sz == 0:
                    continue
                d = np.array([sx, sy, sz], dtype=np.float64)
                d /= np.linalg.norm(d)
                cam_pos = c_mid + dist * d
                up_h = np.array([0.0, 0.0, 1.0]) if abs(d[2]) < 0.9 else np.array([0.0, 1.0, 0.0])
                zc = -d
                xc = np.cross(zc, up_h)
                xc /= max(1e-9, float(np.linalg.norm(xc)))
                yc = np.cross(zc, xc)
                R = np.stack([xc, yc, zc], axis=0)
                pc = (pts - cam_pos[None, :]) @ R.T
                nf = nrms @ R.T
                u = pc[:, 0] / pc[:, 2]
                v = pc[:, 1] / pc[:, 2]
                bx = np.clip(((u - u.min()) / max(1e-6, u.max() - u.min()) * (g - 1)).astype(np.int32), 0, g - 1)
                by = np.clip(((v - v.min()) / max(1e-6, v.max() - v.min()) * (g - 1)).astype(np.int32), 0, g - 1)
                cidx = by * g + bx
                zmin = np.full(g * g, np.inf)
                np.minimum.at(zmin, cidx, pc[:, 2])
                front = (pc[:, 2] <= zmin[cidx] + 0.015 * diag_m) & (np.abs(nf[:, 2]) > 0.15)
                dots = np.sum(nf[front] * pc[front], axis=1)
                out_hits += int(np.count_nonzero(dots < 0.0))
                in_hits += int(np.count_nonzero(dots > 0.0))

    if (out_hits + in_hits) >= 20 and (float(out_hits) / float(out_hits + in_hits)) < 0.45:
        return tris[:, [0, 2, 1]].copy()
    return tris


def compile_cad_hierarchy(mesh_path: str,
                          cad_name: str,
                          out_dir: str,
                          symmetry_override: str = "preserve",
                          patch_k: int = 32,
                          max_triangles: int = 24000) -> dict:
    from scipy.spatial import cKDTree
    os.makedirs(out_dir, exist_ok=True)
    mesh = o3d.io.read_triangle_mesh(mesh_path)
    if mesh.is_empty() or len(mesh.triangles) == 0:
        raise RuntimeError(f"Mesh trống hoặc không hợp lệ: {mesh_path}")

    verts = np.asarray(mesh.vertices, dtype=np.float64)
    tris = np.asarray(mesh.triangles, dtype=np.int32)
    raw_diag = float(np.linalg.norm(verts.max(axis=0) - verts.min(axis=0)))
    is_canon_ply = mesh_path.endswith("_mesh.ply")
    if (not is_canon_ply and raw_diag > 8.0) or (raw_diag > 10.0):
        verts = verts * 0.001  # mm -> meters

    v0_c, v1_c, v2_c = verts[tris[:, 0]], verts[tris[:, 1]], verts[tris[:, 2]]
    areas_c = np.maximum(0.5 * np.linalg.norm(np.cross(v1_c - v0_c, v2_c - v0_c), axis=1), 1e-12)
    c_surf = np.sum(((v0_c + v1_c + v2_c) / 3.0) * areas_c[:, None], axis=0) / float(np.sum(areas_c))
    verts = verts - c_surf[None, :]
    mesh.vertices = o3d.utility.Vector3dVector(verts)

    orig_has_vc = mesh.has_vertex_colors() and (len(mesh.vertex_colors) == len(verts))
    orig_verts = verts.copy()
    orig_vcols = np.asarray(mesh.vertex_colors, dtype=np.float64).copy() if orig_has_vc else None
    has_meaningful_color = bool(orig_has_vc and np.max(np.std(orig_vcols, axis=0)) >= 0.045)

    diag_now = max(1e-4, float(np.linalg.norm(verts.max(axis=0) - verts.min(axis=0))))
    mesh.merge_close_vertices(max(1e-7, 1e-5 * diag_now))
    mesh.remove_degenerate_triangles()
    mesh.remove_duplicated_triangles()
    mesh.remove_unreferenced_vertices()

    verts_w = np.asarray(mesh.vertices, dtype=np.float64)
    tris_w = _ensure_outward_winding(verts_w, np.asarray(mesh.triangles, dtype=np.int32), diag_now)
    vcols_w = np.asarray(mesh.vertex_colors, dtype=np.float64) if (orig_has_vc and len(mesh.vertex_colors) == len(verts_w)) else None

    v0_w, v1_w, v2_w = verts_w[tris_w[:, 0]], verts_w[tris_w[:, 1]], verts_w[tris_w[:, 2]]
    edge_lens_w = np.concatenate([
        np.linalg.norm(v1_w - v0_w, axis=1),
        np.linalg.norm(v2_w - v1_w, axis=1),
        np.linalg.norm(v0_w - v2_w, axis=1),
    ])
    p95_edge = float(np.percentile(edge_lens_w, 95)) if len(edge_lens_w) > 0 else 0.0

    if len(tris_w) < 6000 or p95_edge > 0.060 * diag_now:
        verts_w, tris_w, vcols_w = _subdivide_oversized_triangles(
            verts_w, tris_w, vcols_w, max_edge=0.055 * diag_now, max_tris=9000)
        mesh.vertices = o3d.utility.Vector3dVector(verts_w)
        mesh.triangles = o3d.utility.Vector3iVector(tris_w)
        if vcols_w is not None:
            mesh.vertex_colors = o3d.utility.Vector3dVector(np.clip(vcols_w, 0.0, 1.0))
    elif len(tris_w) > 12000:
        mesh.triangles = o3d.utility.Vector3iVector(tris_w)
        mesh = mesh.simplify_quadric_decimation(target_number_of_triangles=min(10000, max_triangles))
        mesh.remove_degenerate_triangles()
        mesh.remove_duplicated_triangles()
        mesh.remove_unreferenced_vertices()
        if orig_has_vc and orig_vcols is not None and len(mesh.vertices) > 0:
            dec_v = np.asarray(mesh.vertices, dtype=np.float64)
            d_c, idx_c = cKDTree(orig_verts).query(dec_v, k=min(3, len(orig_verts)))
            if idx_c.ndim == 1:
                dec_c = orig_vcols[idx_c]
            else:
                w_c = 1.0 / np.maximum(d_c, 1e-6)
                w_c /= np.sum(w_c, axis=1, keepdims=True)
                dec_c = np.sum(orig_vcols[idx_c] * w_c[..., None], axis=1)
            mesh.vertex_colors = o3d.utility.Vector3dVector(np.clip(dec_c, 0.0, 1.0))
    else:
        mesh.triangles = o3d.utility.Vector3iVector(tris_w)

    verts = np.asarray(mesh.vertices, dtype=np.float64)
    tris = np.asarray(mesh.triangles, dtype=np.int32)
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
    interior_edges = []
    added_crease_keys = set()
    diag_m = max(1e-4, float(np.linalg.norm(verts_f.max(axis=0) - verts_f.min(axis=0))))
    cos_reg = math.cos(math.radians(15.0))
    cos_crease = math.cos(math.radians(24.0))
    cos_bevel = math.cos(math.radians(38.0))

    for (u, v), tlist in edge_to_tris.items():
        p0, p1 = verts_f[u], verts_f[v]
        elen = float(np.linalg.norm(p1 - p0))
        if len(tlist) == 1 and elen > 1e-5:
            crease_segs.append((p0, p1))
            crease_nrms.append(normals[tlist[0]])
            crease_lens.append(elen)
            added_crease_keys.add((u, v))
        elif len(tlist) >= 2:
            t0, t1 = tlist[0], tlist[1]
            nbrs[t0].append(t1)
            nbrs[t1].append(t0)
            dot_n = float(np.clip(np.dot(normals[t0], normals[t1]), -1.0, 1.0))
            adj_edges.append((t0, t1))
            adj_feats.append((1.0 - dot_n, elen))
            interior_edges.append((u, v, p0, p1, t0, t1, elen))
            if dot_n < cos_crease and elen > 1e-5:
                avg_n = normals[t0] + normals[t1]
                nl = float(np.linalg.norm(avg_n))
                crease_segs.append((p0, p1))
                crease_nrms.append(avg_n / nl if nl > 1e-6 else normals[t0])
                crease_lens.append(elen)
                added_crease_keys.add((u, v))

    # 2-hop bevel crease fallback for smoothed TSDF scans where chamfered edges stay below 24 deg per hop
    if float(sum(crease_lens)) < 0.6 * diag_m and interior_edges:
        for u, v, p0, p1, t0, t1, elen in interior_edges:
            if (u, v) in added_crease_keys or elen <= 1e-5:
                continue
            nset0 = [normals[t0]] + [normals[nb] for nb in nbrs[t0][:6]]
            nset1 = [normals[t1]] + [normals[nb] for nb in nbrs[t1][:6]]
            min_dot = 1.0
            for na in nset0:
                for nb in nset1:
                    d_ab = float(np.dot(na, nb))
                    if d_ab < min_dot:
                        min_dot = d_ab
            if min_dot < cos_bevel:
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

    # Symmetry JSON (true 3D Chamfer detection instead of bounding-ratio heuristic)
    sym_path = os.path.join(out_dir, f"{cad_name}_symmetry.json")
    sym_type = "None"
    if symmetry_override == "preserve" and os.path.isfile(sym_path):
        with open(sym_path, "r", encoding="utf-8") as f:
            sym_type = json.load(f).get("symmetry_type", "None")
    elif symmetry_override not in ("preserve", "auto", ""):
        sym_type = symmetry_override
    else:
        sym_type = detect_3d_geometric_symmetry(tri_vertices, areas_f, diag_m)
    with open(sym_path, "w", encoding="utf-8") as f:
        json.dump(build_symmetry_dict(cad_name, sym_type), f, indent=2)

    # Universal Profile JSON
    bmin = verts_f.min(axis=0).tolist()
    bmax = verts_f.max(axis=0).tolist()
    is_floor = (diag_m >= 0.55) or ("TABLE" in cad_name.upper())
    profile = {
        "cad_name": cad_name,
        "placement_mode": "FLOOR_STANDING" if is_floor else "FREE_6DOF",
        "real_bounding_diag_m": diag_m,
        "cad_min_xyz_m": bmin,
        "cad_max_xyz_m": bmax,
        "symmetry_type": sym_type,
        "has_meaningful_color": has_meaningful_color,
        "source_regime": "scan_colored" if has_meaningful_color else "cad_or_mono",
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
