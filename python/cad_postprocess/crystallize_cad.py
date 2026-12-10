#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Zero2CAD v3 — Stage 5: Patch-Level Hybrid B-Rep Crystallizer & Z-Buffer Color Baker.

Upgrades raw watertight meshes into crisp, metric-aligned CAD models without "Winner-Takes-All"
global shape assumptions:
  1. Topological manifold cleanup & crease-preserving Sun Bilateral Normal Filtering.
  2. Weingarten 2-ring curvature + dihedral crease patch segmentation.
  3. Competitive BIC multi-primitive fitting per patch:
       Plane | Cylinder (full & partial arc) | Cone | Sphere | Cubic B-Spline Revolve |
       Cubic B-Spline Extrude | Freeform C2 preservation.
  4. Conditional datum orthogonality / parallelism locking (+-4.0 deg Manhattan-lite).
  5. Topology-preserving analytic surface projection + 2-surface seam & 3-surface corner
     damped Gauss-Newton intersection solver (with fillet protection & triangle flip guard).
  6. Quadric decimation (4k-12k tris) + post-decimation analytic re-projection + Raycast Z-buffer
     glare-free multi-view color baking (or closest-surface color transfer when standalone).
"""

import argparse
from collections import deque
import json
import math
import os
import sys
import time
from typing import Dict, List, Optional, Tuple

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_RECON_DIR = os.path.abspath(os.path.join(_THIS_DIR, "..", "reconstruction"))
if _RECON_DIR not in sys.path:
    sys.path.insert(0, _RECON_DIR)
try:
    import v2_env  # noqa: F401 - AMD Ryzen TSC guard before torch if available
except Exception:
    pass

import cv2
import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree


# ── 1. Topology & Bilateral Normal Filtering (Backward-Compatible API) ───────

def clean_topology(
    mesh: o3d.geometry.TriangleMesh,
    merge_eps: float = 1e-6,
    keep_largest_only: bool = True,
) -> o3d.geometry.TriangleMesh:
    if merge_eps > 0.0:
        mesh.merge_close_vertices(merge_eps)
    mesh.remove_degenerate_triangles()
    mesh.remove_duplicated_triangles()
    mesh.remove_duplicated_vertices()
    if not mesh.is_edge_manifold():
        mesh.remove_non_manifold_edges()
    mesh.remove_unreferenced_vertices()
    if keep_largest_only:
        labels, counts, _ = mesh.cluster_connected_triangles()
        if len(counts) > 1:
            largest = int(np.argmax(counts))
            mask = np.asarray(labels) != largest
            mesh.remove_triangles_by_mask(mask)
            mesh.remove_unreferenced_vertices()
    mesh.compute_vertex_normals()
    mesh.compute_triangle_normals()
    return mesh


def bilateral_normal_smooth(
    mesh: o3d.geometry.TriangleMesh,
    normal_iters: int = 5,
    vertex_iters: int = 8,
    sigma_angle_deg: float = 25.0,
) -> o3d.geometry.TriangleMesh:
    verts = np.asarray(mesh.vertices, dtype=np.float64).copy()
    tris = np.asarray(mesh.triangles, dtype=np.int64)
    if len(tris) < 20:
        return mesh

    v_to_f: List[List[int]] = [[] for _ in range(len(verts))]
    for fi, (a, b, c) in enumerate(tris):
        v_to_f[a].append(fi); v_to_f[b].append(fi); v_to_f[c].append(fi)

    src_l, dst_l = [], []
    for fi, (a, b, c) in enumerate(tris):
        nbrs = (set(v_to_f[a]) | set(v_to_f[b]) | set(v_to_f[c])) - {fi}
        if nbrs:
            src_l.extend([fi] * len(nbrs))
            dst_l.extend(nbrs)
    if not src_l:
        return mesh
    src = np.asarray(src_l, dtype=np.int64)
    dst = np.asarray(dst_l, dtype=np.int64)

    v0, v1, v2 = verts[tris[:, 0]], verts[tris[:, 1]], verts[tris[:, 2]]
    centroids = (v0 + v1 + v2) / 3.0
    cross = np.cross(v1 - v0, v2 - v0)
    areas = 0.5 * np.linalg.norm(cross, axis=1)
    normals = cross / np.maximum(2.0 * areas[:, None], 1e-12)

    edges = np.linalg.norm(v1 - v0, axis=1)
    sigma_s = max(float(np.median(edges)) * 2.0, 1e-4)
    sigma_r = 2.0 * math.sin(math.radians(sigma_angle_deg) * 0.5)
    w_spatial = np.exp(-np.sum((centroids[src] - centroids[dst]) ** 2, axis=1) / (2.0 * sigma_s ** 2)) * np.maximum(areas[dst], 1e-10)

    for _ in range(normal_iters):
        diff_n = normals[src] - normals[dst]
        w = w_spatial * np.exp(-np.sum(diff_n * diff_n, axis=1) / (2.0 * sigma_r ** 2))
        accum = normals * np.maximum(areas[:, None], 1e-10)
        np.add.at(accum, src, normals[dst] * w[:, None])
        normals = accum / np.maximum(np.linalg.norm(accum, axis=1, keepdims=True), 1e-12)

    # Protect open boundary vertices if present
    all_edges = np.sort(np.vstack([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]]), axis=1)
    u_edges, e_cnts = np.unique(all_edges, axis=0, return_counts=True)
    bnd_verts = np.unique(u_edges[e_cnts == 1])
    is_bnd = np.zeros(len(verts), dtype=bool)
    if len(bnd_verts) > 0:
        is_bnd[bnd_verts] = True

    vf_v = tris.reshape(-1)
    vf_f = np.repeat(np.arange(len(tris), dtype=np.int64), 3)
    v_deg = np.maximum(np.bincount(vf_v, minlength=len(verts)).astype(np.float64), 1.0)

    for _ in range(vertex_iters):
        c_cur = (verts[tris[:, 0]] + verts[tris[:, 1]] + verts[tris[:, 2]]) / 3.0
        proj = np.sum((c_cur[vf_f] - verts[vf_v]) * normals[vf_f], axis=1)
        disp = np.zeros_like(verts)
        np.add.at(disp, vf_v, normals[vf_f] * proj[:, None])
        step = disp / v_deg[:, None]
        if np.any(is_bnd):
            step[is_bnd] *= 0.25
        verts += step

    mesh.vertices = o3d.utility.Vector3dVector(verts)
    mesh.compute_vertex_normals()
    mesh.compute_triangle_normals()
    return mesh


def canonicalize_area_weighted(mesh: o3d.geometry.TriangleMesh) -> o3d.geometry.TriangleMesh:
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    tris = np.asarray(mesh.triangles, dtype=np.int64)
    if len(verts) == 0 or len(tris) == 0:
        return mesh
    diag = float(np.linalg.norm(verts.max(axis=0) - verts.min(axis=0)))
    if diag > 10.0:
        verts = verts * 0.001  # mm -> meters

    v0, v1, v2 = verts[tris[:, 0]], verts[tris[:, 1]], verts[tris[:, 2]]
    areas = 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)
    total_area = float(np.sum(areas))
    if total_area > 1e-14:
        c_surf = np.sum(((v0 + v1 + v2) / 3.0) * areas[:, None], axis=0) / total_area
    else:
        c_surf = verts.mean(axis=0)

    mesh.vertices = o3d.utility.Vector3dVector(verts - c_surf[None, :])
    mesh.compute_vertex_normals()
    mesh.compute_triangle_normals()
    return mesh


# ── 2. Analytic & B-Spline B-Rep Primitive Hierarchy (Exact f(x) & grad f(x)) ─

def _orthonormal_tangent_basis(axis: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    a = axis / max(1e-12, float(np.linalg.norm(axis)))
    ref = np.array([1.0, 0.0, 0.0], dtype=np.float64) if abs(a[0]) < 0.82 else np.array([0.0, 1.0, 0.0], dtype=np.float64)
    u = np.cross(ref, a)
    u /= max(1e-12, float(np.linalg.norm(u)))
    v = np.cross(a, u)
    return u, v


class AnalyticPrimitive:
    kind: str = "base"
    dof: int = 3

    def eval_fg(self, pts: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Return (signed_distance_m: (N,), unit_gradient: (N, 3)) oriented with surface normals."""
        raise NotImplementedError


class PlanePrimitive(AnalyticPrimitive):
    kind = "plane"
    dof = 3

    def __init__(self, normal: np.ndarray, d: float):
        n = np.asarray(normal, dtype=np.float64)
        self.normal = n / max(1e-12, float(np.linalg.norm(n)))
        self.d = float(d)

    def eval_fg(self, pts: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        f = pts @ self.normal + self.d
        g = np.broadcast_to(self.normal[None, :], pts.shape).copy()
        return f, g


class CylinderPrimitive(AnalyticPrimitive):
    kind = "cylinder"
    dof = 5

    def __init__(self, center: np.ndarray, axis: np.ndarray, radius: float, sign: float = 1.0):
        a = np.asarray(axis, dtype=np.float64)
        self.axis = a / max(1e-12, float(np.linalg.norm(a)))
        c = np.asarray(center, dtype=np.float64)
        self.center = c - float(np.dot(c, self.axis)) * self.axis
        self.radius = max(1e-4, float(radius))
        self.sign = 1.0 if sign >= 0.0 else -1.0

    def eval_fg(self, pts: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        rel = pts - self.center[None, :]
        axial = (rel @ self.axis)[:, None] * self.axis[None, :]
        perp = rel - axial
        r = np.linalg.norm(perp, axis=1)
        u_rad = perp / np.maximum(r[:, None], 1e-9)
        f = self.sign * (r - self.radius)
        g = self.sign * u_rad
        return f, g


class ConePrimitive(AnalyticPrimitive):
    kind = "cone"
    dof = 6

    def __init__(self, center: np.ndarray, axis: np.ndarray, r0: float, slope: float, sign: float = 1.0):
        a = np.asarray(axis, dtype=np.float64)
        self.axis = a / max(1e-12, float(np.linalg.norm(a)))
        self.center = np.asarray(center, dtype=np.float64)
        self.r0 = max(1e-4, float(r0))
        self.slope = float(slope)  # dR / dz = tan(phi)
        self.cos_phi = 1.0 / math.sqrt(1.0 + self.slope * self.slope)
        self.sin_phi = self.slope * self.cos_phi
        self.sign = 1.0 if sign >= 0.0 else -1.0

    def eval_fg(self, pts: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        rel = pts - self.center[None, :]
        z = rel @ self.axis
        perp = rel - z[:, None] * self.axis[None, :]
        r = np.linalg.norm(perp, axis=1)
        u_rad = perp / np.maximum(r[:, None], 1e-9)
        r_cone = np.maximum(1e-4, self.r0 + self.slope * z)
        f = self.sign * (r - r_cone) * self.cos_phi
        g = self.sign * (self.cos_phi * u_rad - self.sin_phi * self.axis[None, :])
        return f, g


class SpherePrimitive(AnalyticPrimitive):
    kind = "sphere"
    dof = 4

    def __init__(self, center: np.ndarray, radius: float, sign: float = 1.0):
        self.center = np.asarray(center, dtype=np.float64)
        self.radius = max(1e-4, float(radius))
        self.sign = 1.0 if sign >= 0.0 else -1.0

    def eval_fg(self, pts: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        rel = pts - self.center[None, :]
        r = np.linalg.norm(rel, axis=1)
        u = rel / np.maximum(r[:, None], 1e-9)
        f = self.sign * (r - self.radius)
        g = self.sign * u
        return f, g


def _eval_natural_cubic_hermite_grid(
    x_knots: np.ndarray,
    y_knots: np.ndarray,
    slopes_knots: np.ndarray,
    x_query: np.ndarray,
    periodic: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """Evaluate C1 piecewise cubic Hermite spline y(x) and dy/dx(x) cleanly with linear end clamping."""
    K = len(x_knots)
    x0, x1 = float(x_knots[0]), float(x_knots[-1])
    if periodic:
        period = max(1e-9, x1 - x0)
        xq = x0 + np.mod(x_query - x0, period)
    else:
        xq = np.clip(x_query, x0, x1)

    idx = np.clip(np.searchsorted(x_knots, xq, side="right") - 1, 0, K - 2)
    xa = x_knots[idx]
    xb = x_knots[idx + 1]
    h = np.maximum(1e-9, xb - xa)
    t = (xq - xa) / h

    ya, yb = y_knots[idx], y_knots[idx + 1]
    ma, mb = slopes_knots[idx], slopes_knots[idx + 1]

    t2 = t * t
    t3 = t2 * t
    h00 = 2.0 * t3 - 3.0 * t2 + 1.0
    h10 = t3 - 2.0 * t2 + t
    h01 = -2.0 * t3 + 3.0 * t2
    h11 = t3 - t2
    val = h00 * ya + h10 * h * ma + h01 * yb + h11 * h * mb

    dh00 = 6.0 * t2 - 6.0 * t
    dh10 = 3.0 * t2 - 4.0 * t + 1.0
    dh01 = -6.0 * t2 + 6.0 * t
    dh11 = 3.0 * t2 - 2.0 * t
    deriv = (dh00 * ya + dh01 * yb) / h + dh10 * ma + dh11 * mb

    if not periodic:
        low = x_query < x0
        high = x_query > x1
        if np.any(low):
            val[low] = y_knots[0] + slopes_knots[0] * (x_query[low] - x0)
            deriv[low] = slopes_knots[0]
        if np.any(high):
            val[high] = y_knots[-1] + slopes_knots[-1] * (x_query[high] - x1)
            deriv[high] = slopes_knots[-1]
    return val, deriv


def _fit_regularized_1d_spline(
    x_obs: np.ndarray,
    y_obs: np.ndarray,
    x_min: float,
    x_max: float,
    n_knots: int = 8,
    ridge_lam: float = 0.08,
    periodic: bool = False,
) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Fit ridge-regularized 1D cubic Hermite knot values + finite-difference C1 slopes."""
    if x_max <= x_min + 1e-5 or len(x_obs) < n_knots * 3:
        return None
    x_knots = np.linspace(x_min, x_max, n_knots, dtype=np.float64)
    h = (x_max - x_min) / float(n_knots - 1)
    xq = (x_min + np.mod(x_obs - x_min, x_max - x_min)) if periodic else np.clip(x_obs, x_min, x_max)
    idx = np.clip(np.floor((xq - x_min) / max(1e-9, h)).astype(np.int64), 0, n_knots - 2)
    alpha = (xq - x_knots[idx]) / max(1e-9, h)

    # Linear hat basis matrix B (N, K) + second-difference smoothness penalty D2
    M_vars = (n_knots - 1) if periodic else n_knots
    B = np.zeros((len(x_obs), M_vars), dtype=np.float64)
    rows = np.arange(len(x_obs))
    B[rows, idx % M_vars] += 1.0 - alpha
    B[rows, (idx + 1) % M_vars] += alpha

    D2 = np.zeros((M_vars, M_vars), dtype=np.float64)
    for k in range(M_vars):
        if periodic:
            D2[k, (k - 1) % M_vars] = 1.0
            D2[k, k] = -2.0
            D2[k, (k + 1) % M_vars] = 1.0
        elif 0 < k < M_vars - 1:
            D2[k, k - 1] = 1.0
            D2[k, k] = -2.0
            D2[k, k + 1] = 1.0

    A = (B.T @ B) / float(len(x_obs)) + ridge_lam * (D2.T @ D2) + 1e-8 * np.eye(M_vars)
    rhs = (B.T @ y_obs) / float(len(x_obs))
    try:
        c_sol = np.linalg.solve(A, rhs)
    except np.linalg.LinAlgError:
        return None

    if periodic:
        y_knots = np.append(c_sol, c_sol[0])
        slopes = np.zeros(n_knots, dtype=np.float64)
        for k in range(M_vars):
            slopes[k] = (c_sol[(k + 1) % M_vars] - c_sol[(k - 1) % M_vars]) / (2.0 * h)
        slopes[-1] = slopes[0]
    else:
        y_knots = c_sol
        slopes = np.gradient(y_knots, x_knots)
    return x_knots, y_knots, slopes


class BSplineRevolvePrimitive(AnalyticPrimitive):
    kind = "bspline_revolve"

    def __init__(
        self,
        center: np.ndarray,
        axis: np.ndarray,
        z_knots: np.ndarray,
        r_knots: np.ndarray,
        r_slopes: np.ndarray,
        sign: float = 1.0,
    ):
        a = np.asarray(axis, dtype=np.float64)
        self.axis = a / max(1e-12, float(np.linalg.norm(a)))
        self.center = np.asarray(center, dtype=np.float64)
        self.z_knots = z_knots
        self.r_knots = np.maximum(1e-4, r_knots)
        self.r_slopes = r_slopes
        self.sign = 1.0 if sign >= 0.0 else -1.0
        self.dof = 4 + len(z_knots)

    def eval_fg(self, pts: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        rel = pts - self.center[None, :]
        z = rel @ self.axis
        perp = rel - z[:, None] * self.axis[None, :]
        r = np.linalg.norm(perp, axis=1)
        u_rad = perp / np.maximum(r[:, None], 1e-9)
        rz, dr_dz = _eval_natural_cubic_hermite_grid(self.z_knots, self.r_knots, self.r_slopes, z, periodic=False)
        rz = np.maximum(1e-4, rz)
        inv_sec = 1.0 / np.sqrt(1.0 + dr_dz * dr_dz)
        f = self.sign * (r - rz) * inv_sec
        g = self.sign * (u_rad - dr_dz[:, None] * self.axis[None, :]) * inv_sec[:, None]
        return f, g


class BSplineExtrudePrimitive(AnalyticPrimitive):
    kind = "bspline_extrude"

    def __init__(
        self,
        center: np.ndarray,
        axis: np.ndarray,
        u_ax: np.ndarray,
        v_ax: np.ndarray,
        th_knots: np.ndarray,
        r_knots: np.ndarray,
        r_slopes: np.ndarray,
        sign: float = 1.0,
    ):
        self.center = np.asarray(center, dtype=np.float64)
        self.axis = np.asarray(axis, dtype=np.float64)
        self.u_ax = np.asarray(u_ax, dtype=np.float64)
        self.v_ax = np.asarray(v_ax, dtype=np.float64)
        self.th_knots = th_knots
        self.r_knots = np.maximum(1e-4, r_knots)
        self.r_slopes = r_slopes
        self.sign = 1.0 if sign >= 0.0 else -1.0
        self.dof = 4 + len(th_knots) - 1

    def eval_fg(self, pts: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        rel = pts - self.center[None, :]
        x2 = rel @ self.u_ax
        y2 = rel @ self.v_ax
        r = np.hypot(x2, y2)
        r_safe = np.maximum(r, 1e-8)
        th = np.mod(np.arctan2(y2, x2), 2.0 * math.pi)
        r_th, dr_dth = _eval_natural_cubic_hermite_grid(self.th_knots, self.r_knots, self.r_slopes, th, periodic=True)
        r_th = np.maximum(1e-4, r_th)

        e_r = (x2 / r_safe)[:, None] * self.u_ax[None, :] + (y2 / r_safe)[:, None] * self.v_ax[None, :]
        e_t = (-y2 / r_safe)[:, None] * self.u_ax[None, :] + (x2 / r_safe)[:, None] * self.v_ax[None, :]
        slope_t = dr_dth / np.maximum(r_th, 1e-4)
        inv_sec = 1.0 / np.sqrt(1.0 + slope_t * slope_t)
        f = self.sign * (r - r_th) * inv_sec
        g = self.sign * (e_r - slope_t[:, None] * e_t) * inv_sec[:, None]
        return f, g


# ── 3. Differential Curvature Patch Segmentation & Competitive BIC Fitting ───

def _estimate_vertex_principal_curvatures(
    verts: np.ndarray,
    v_normals: np.ndarray,
    tris: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Estimate principal curvatures (|k1| >= |k2|) via 1-ring Weingarten shape operator."""
    n_v = len(verts)
    k1 = np.zeros(n_v, dtype=np.float64)
    k2 = np.zeros(n_v, dtype=np.float64)
    if n_v < 12 or len(tris) < 12:
        return k1, k2

    edges = np.vstack([
        tris[:, [0, 1]], tris[:, [1, 0]],
        tris[:, [1, 2]], tris[:, [2, 1]],
        tris[:, [2, 0]], tris[:, [0, 2]],
    ])
    src = edges[:, 0]
    dst = edges[:, 1]

    n_src = v_normals[src]
    t1 = np.cross(
        np.where(np.abs(n_src[:, 0:1]) < 0.82, np.array([[1.0, 0.0, 0.0]]), np.array([[0.0, 1.0, 0.0]])),
        n_src,
    )
    t1 /= np.maximum(1e-12, np.linalg.norm(t1, axis=1, keepdims=True))
    t2 = np.cross(n_src, t1)

    dp = verts[dst] - verts[src]
    dn = v_normals[dst] - n_src
    u1 = np.sum(dp * t1, axis=1)
    u2 = np.sum(dp * t2, axis=1)
    dn1 = np.sum(dn * t1, axis=1)
    dn2 = np.sum(dn * t2, axis=1)

    # Accumulate 2x2 least squares S = (U^T U + eps I)^-1 (U^T dN) per vertex
    uu11 = np.bincount(src, weights=u1 * u1, minlength=n_v) + 1e-10
    uu12 = np.bincount(src, weights=u1 * u2, minlength=n_v)
    uu22 = np.bincount(src, weights=u2 * u2, minlength=n_v) + 1e-10

    un11 = np.bincount(src, weights=u1 * dn1, minlength=n_v)
    un12 = np.bincount(src, weights=u1 * dn2, minlength=n_v)
    un21 = np.bincount(src, weights=u2 * dn1, minlength=n_v)
    un22 = np.bincount(src, weights=u2 * dn2, minlength=n_v)

    det = np.maximum(1e-20, uu11 * uu22 - uu12 * uu12)
    s11 = (uu22 * un11 - uu12 * un21) / det
    s12_a = (uu22 * un12 - uu12 * un22) / det
    s21_a = (-uu12 * un11 + uu11 * un21) / det
    s22 = (-uu12 * un12 + uu11 * un22) / det
    s12 = 0.5 * (s12_a + s21_a)

    tr = s11 + s22
    disc = np.sqrt(np.maximum(0.0, (s11 - s22) ** 2 + 4.0 * s12 * s12))
    ev1 = 0.5 * (tr + disc)
    ev2 = 0.5 * (tr - disc)
    swap = np.abs(ev2) > np.abs(ev1)
    k1 = np.where(swap, ev2, ev1)
    k2 = np.where(swap, ev1, ev2)
    return k1, k2


def _segment_initial_patches(
    verts: np.ndarray,
    tris: np.ndarray,
    crease_deg: float = 24.0,
    v_normals: Optional[np.ndarray] = None,
) -> Tuple[List[np.ndarray], Dict[int, List[int]], np.ndarray, np.ndarray]:
    """Segment mesh triangles into bevel-safe planar faces + curved patches (with multi-pass sliver merging)."""
    n_t = len(tris)
    v0, v1, v2 = verts[tris[:, 0]], verts[tris[:, 1]], verts[tris[:, 2]]
    cr = np.cross(v1 - v0, v2 - v0)
    areas = 0.5 * np.linalg.norm(cr, axis=1)
    f_normals = cr / np.maximum(2.0 * areas[:, None], 1e-12)
    f_cent = (v0 + v1 + v2) / 3.0

    if v_normals is None:
        v_nrms_acc = np.zeros_like(verts)
        wn = f_normals * areas[:, None]
        for k_col in range(3):
            np.add.at(v_nrms_acc, tris[:, k_col], wn)
        ln = np.linalg.norm(v_nrms_acc, axis=1, keepdims=True)
        v_normals = v_nrms_acc / np.maximum(ln, 1e-12)

    k1, _ = _estimate_vertex_principal_curvatures(verts, v_normals, tris)
    f_kmax = np.max(np.abs(k1[tris]), axis=1)

    # Build dual triangle adjacency across shared undirected edges
    edge_to_tris: Dict[Tuple[int, int], List[int]] = {}
    for fi, (a, b, c) in enumerate(tris):
        ia, ib, ic = int(a), int(b), int(c)
        for u, v in ((ia, ib), (ib, ic), (ic, ia)):
            ek = (u, v) if u < v else (v, u)
            edge_to_tris.setdefault(ek, []).append(fi)

    f_adj: Dict[int, List[int]] = {i: [] for i in range(n_t)}
    soft_adj: Dict[int, List[int]] = {i: [] for i in range(n_t)}
    cos_crease = math.cos(math.radians(crease_deg))

    for f_list in edge_to_tris.values():
        if len(f_list) == 2:
            f1, f2 = f_list[0], f_list[1]
            f_adj[f1].append(f2)
            f_adj[f2].append(f1)
            dot_n = float(np.dot(f_normals[f1], f_normals[f2]))
            if dot_n >= cos_crease:
                soft_adj[f1].append(f2)
                soft_adj[f2].append(f1)

    visited = np.zeros(n_t, dtype=bool)
    patches: List[np.ndarray] = []
    planar_patch_ids = set()
    tot_area = max(1e-12, float(np.sum(areas)))
    min_patch_tris = max(24, int(0.004 * n_t))
    order_seeds = np.argsort(-areas)

    # Phase A: Bevel-Safe Planar Face Extraction (stops cleanly at rounded chamfer/fillet borders)
    cos_p_edge = math.cos(math.radians(15.0))
    cos_p_mean = math.cos(math.radians(14.0))
    min_planar_tris = max(24, int(0.012 * n_t))
    for seed in order_seeds:
        s = int(seed)
        if visited[s] or f_kmax[s] >= 14.0:
            continue
        comp = [s]
        visited[s] = True
        a_s = max(1e-12, float(areas[s]))
        n_sum = f_normals[s] * a_s
        c_sum = f_cent[s] * a_s
        a_sum = a_s
        q = deque([s])
        while q:
            u = q.popleft()
            n_mean = n_sum / max(1e-12, float(np.linalg.norm(n_sum)))
            c_mean = c_sum / max(1e-12, a_sum)
            for nb in f_adj[u]:
                if visited[nb]:
                    continue
                if float(np.dot(f_normals[u], f_normals[nb])) < cos_p_edge:
                    continue
                if float(np.dot(f_normals[nb], n_mean)) < cos_p_mean:
                    continue
                if abs(float(np.dot(f_cent[nb] - c_mean, n_mean))) > 0.0025:
                    continue
                visited[nb] = True
                comp.append(nb)
                a_nb = max(1e-12, float(areas[nb]))
                n_sum = n_sum + f_normals[nb] * a_nb
                c_sum = c_sum + f_cent[nb] * a_nb
                a_sum += a_nb
                q.append(nb)

        keep_planar = False
        if len(comp) >= min_planar_tris and a_sum >= 0.015 * tot_area:
            comp_arr = np.asarray(comp, dtype=np.int64)
            n_fin = n_sum / max(1e-12, float(np.linalg.norm(n_sum)))
            pts_p = f_cent[comp_arr]
            w_p = areas[comp_arr] / max(1e-12, float(np.sum(areas[comp_arr])))
            mu_p = np.sum(pts_p * w_p[:, None], axis=0)
            cov_p = ((pts_p - mu_p[None, :]) * w_p[:, None]).T @ (pts_p - mu_p[None, :])
            _, ev_p = np.linalg.eigh(cov_p)
            n_svd = ev_p[:, 0]
            if float(np.dot(n_svd, n_fin)) < 0.0:
                n_svd = -n_svd
            res_p = (pts_p - mu_p[None, :]) @ n_svd
            plane_rmse = float(np.sqrt(np.sum(w_p * (res_p * res_p))))
            if plane_rmse <= 0.0014:
                keep_planar = True
                planar_patch_ids.add(len(patches))
                patches.append(comp_arr)
        if not keep_planar:
            for ft in comp:
                visited[ft] = False

    # Phase B: Curved / Freeform Dihedral BFS across remaining triangles
    for seed in order_seeds:
        s = int(seed)
        if visited[s]:
            continue
        comp = []
        q = deque([s])
        visited[s] = True
        while q:
            u = q.popleft()
            comp.append(u)
            for nb in soft_adj[u]:
                if not visited[nb]:
                    visited[nb] = True
                    q.append(nb)
        patches.append(np.asarray(comp, dtype=np.int64))

    # Phase C: Multi-pass sliver island absorber (protecting confirmed planar boundaries within 22 deg)
    tri_patch = np.full(n_t, -1, dtype=np.int64)
    patch_mean_n: List[np.ndarray] = []
    for pid, p_tris in enumerate(patches):
        tri_patch[p_tris] = pid
        pm = np.sum(f_normals[p_tris] * areas[p_tris, None], axis=0)
        patch_mean_n.append(pm / max(1e-12, float(np.linalg.norm(pm))))

    cos_planar_merge = math.cos(math.radians(22.0))
    for _merge_pass in range(3):
        merged_any = False
        for pid in range(len(patches)):
            p_tris = patches[pid]
            if len(p_tris) == 0:
                continue
            if len(p_tris) >= min_patch_tris or float(np.sum(areas[p_tris])) >= 0.004 * tot_area:
                continue
            n_mean = np.sum(f_normals[p_tris] * areas[p_tris, None], axis=0)
            n_mean /= max(1e-12, float(np.linalg.norm(n_mean)))
            nbr_stats: Dict[int, List[float]] = {}
            for ft in p_tris:
                for nb in f_adj[int(ft)]:
                    npid = int(tri_patch[nb])
                    if npid != pid and len(patches[npid]) > 0:
                        if npid in planar_patch_ids and float(np.dot(n_mean, patch_mean_n[npid])) < cos_planar_merge:
                            continue
                        dot_v = float(np.dot(n_mean, f_normals[nb]))
                        st = nbr_stats.get(npid)
                        if st is None:
                            nbr_stats[npid] = [dot_v, 1.0, float(len(patches[npid]))]
                        else:
                            st[0] = max(st[0], dot_v)
                            st[1] += 1.0
            if not nbr_stats:
                continue
            # Prefer larger adjacent patch with strong normal similarity
            big_nbrs = {k: v for k, v in nbr_stats.items() if len(patches[k]) >= min_patch_tris}
            cands = big_nbrs if big_nbrs else nbr_stats
            best_npid, best_st = max(cands.items(), key=lambda kv: (kv[1][0] + 0.05 * kv[1][1], kv[1][2]))
            if best_st[0] >= 0.35 or len(p_tris) < 12:
                patches[best_npid] = np.concatenate([patches[best_npid], p_tris])
                tri_patch[p_tris] = best_npid
                patches[pid] = np.empty(0, dtype=np.int64)
                pm_u = np.sum(f_normals[patches[best_npid]] * areas[patches[best_npid], None], axis=0)
                patch_mean_n[best_npid] = pm_u / max(1e-12, float(np.linalg.norm(pm_u)))
                merged_any = True
        if not merged_any:
            break

    clean_patches = [p for p in patches if len(p) > 0]
    clean_patches.sort(key=lambda p: -float(np.sum(areas[p])))
    return clean_patches, f_adj, f_normals, areas


def _fit_plane_candidate(pts: np.ndarray, nrms: np.ndarray, weights: np.ndarray) -> Optional[PlanePrimitive]:
    if len(pts) < 15:
        return None
    w = weights / max(1e-12, float(np.sum(weights)))
    mu = np.sum(pts * w[:, None], axis=0)
    centered = pts - mu[None, :]
    cov = (centered * w[:, None]).T @ centered
    _, evecs = np.linalg.eigh(cov)
    n = evecs[:, 0]
    if float(np.sum((nrms @ n) * w)) < 0.0:
        n = -n

    # Scale-invariant curvature rejection gate (never flatten gentle cylinders/spheres!)
    u_maj, u_min = evecs[:, 2], evecs[:, 1]
    for ax in (u_min, u_maj):
        c_ax = centered @ ax
        n_ax = nrms @ ax
        if float(np.std(c_ax)) > 0.005 and float(np.std(n_ax)) > 0.045:
            corr = float(np.corrcoef(c_ax, n_ax)[0, 1])
            if np.isfinite(corr) and abs(corr) > 0.40:
                return None

    c_min = centered @ u_min
    span_min = float(np.percentile(c_min, 95) - np.percentile(c_min, 5))
    if span_min > 0.014:
        sd = centered @ n
        qa = np.abs(c_min)
        in_m = qa <= np.percentile(qa, 35)
        out_m = qa >= np.percentile(qa, 70)
        if np.any(in_m) and np.any(out_m):
            sag = abs(float(np.median(sd[in_m]) - np.median(sd[out_m])))
            if sag > 0.0012 and (span_min * span_min) / (8.0 * sag) < 0.24:
                return None

    d = -float(np.dot(n, mu))
    return PlanePrimitive(n, d)


def _estimate_revolution_axis_2d_irls(
    pts: np.ndarray,
    nrms: np.ndarray,
    rng: np.random.Generator,
) -> Optional[Tuple[np.ndarray, np.ndarray, float]]:
    """Estimate common revolution/cylinder axis (center_3d, unit_axis, sign) via 2-normal RANSAC + IRLS."""
    n_pts = len(pts)
    if n_pts < 25:
        return None
    diag = float(np.linalg.norm(pts.max(axis=0) - pts.min(axis=0)))
    max_r = max(0.04, 1.5 * diag)

    best_axis = None
    best_c0 = None
    best_sign = 1.0
    best_inl = 0

    i1s = rng.integers(0, n_pts, size=140)
    i2s = rng.integers(0, n_pts, size=140)
    for i1, i2 in zip(i1s.tolist(), i2s.tolist()):
        if i1 == i2:
            continue
        n1, n2 = nrms[i1], nrms[i2]
        ax = np.cross(n1, n2)
        an = float(np.linalg.norm(ax))
        if an < 0.20:
            continue
        ax /= an
        u, v = _orthonormal_tangent_basis(ax)
        p1_2 = np.array([np.dot(pts[i1], u), np.dot(pts[i1], v)])
        p2_2 = np.array([np.dot(pts[i2], u), np.dot(pts[i2], v)])
        d1_2 = np.array([np.dot(n1, u), np.dot(n1, v)])
        d2_2 = np.array([np.dot(n2, u), np.dot(n2, v)])
        l1, l2 = float(np.linalg.norm(d1_2)), float(np.linalg.norm(d2_2))
        if l1 < 0.45 or l2 < 0.45:
            continue
        d1_2 /= l1; d2_2 /= l2
        det = d1_2[0] * (-d2_2[1]) - d1_2[1] * (-d2_2[0])
        if abs(det) < 0.18:
            continue
        rhs = p2_2 - p1_2
        t1 = (rhs[0] * (-d2_2[1]) - rhs[1] * (-d2_2[0])) / det
        t2 = (d1_2[0] * rhs[1] - d1_2[1] * rhs[0]) / det
        c2 = 0.5 * ((p1_2 + t1 * d1_2) + (p2_2 + t2 * d2_2))
        if max(abs(t1), abs(t2)) > max_r:
            continue

        # Coplanarity of normals with axis (tx * dx + ty * dy == 0 in 2D plane)
        px = pts @ u - c2[0]
        py = pts @ v - c2[1]
        nx = nrms @ u
        ny = nrms @ v
        nxy = np.hypot(nx, ny)
        valid_n = nxy > 0.40
        if int(np.count_nonzero(valid_n)) < 20:
            continue
        perp_err = np.abs((-ny[valid_n] * px[valid_n] + nx[valid_n] * py[valid_n]) / nxy[valid_n])
        inl = int(np.count_nonzero(perp_err <= 0.0032))
        if inl > best_inl:
            best_inl = inl
            best_axis = ax
            z_mean = float(np.mean(pts @ ax))
            best_c0 = c2[0] * u + c2[1] * v + z_mean * ax
            rad_dot = px[valid_n] * nx[valid_n] + py[valid_n] * ny[valid_n]
            best_sign = 1.0 if float(np.median(rad_dot)) >= 0.0 else -1.0

    if best_axis is None or best_inl < max(20, int(0.35 * n_pts)):
        return None

    # Refine 2D center in plane perpendicular to best_axis via 3-step Huber IRLS
    u, v = _orthonormal_tangent_basis(best_axis)
    px = pts @ u
    py = pts @ v
    nx = nrms @ u
    ny = nrms @ v
    nxy = np.hypot(nx, ny)
    ok = nxy > 0.40
    if int(np.count_nonzero(ok)) >= 20:
        tk = np.column_stack([-ny[ok] / nxy[ok], nx[ok] / nxy[ok]])
        pk = np.column_stack([px[ok], py[ok]])
        w_h = np.ones(len(tk), dtype=np.float64)
        c2 = np.array([np.dot(best_c0, u), np.dot(best_c0, v)])
        for _ in range(3):
            wt = tk * w_h[:, None]
            try:
                c2 = np.linalg.solve(wt.T @ tk + 1e-8 * np.eye(2), wt.T @ np.sum(tk * pk, axis=1))
            except np.linalg.LinAlgError:
                break
            res = np.abs(np.sum(tk * (pk - c2[None, :]), axis=1))
            w_h = np.where(res <= 0.003, 1.0, 0.003 / np.maximum(res, 1e-6))
        z_mean = float(np.mean(pts @ best_axis))
        best_c0 = c2[0] * u + c2[1] * v + z_mean * best_axis

    return best_c0, best_axis, best_sign


def _check_arc_span_deg(pts: np.ndarray, center: np.ndarray, axis: np.ndarray) -> float:
    u, v = _orthonormal_tangent_basis(axis)
    rel = pts - center[None, :]
    x2 = rel @ u
    y2 = rel @ v
    angs = np.sort(np.mod(np.degrees(np.arctan2(y2, x2)), 360.0))
    if len(angs) < 6:
        return 0.0
    gaps = np.append(np.diff(angs), 360.0 - angs[-1] + angs[0])
    return float(360.0 - np.max(gaps))


def _fit_cylinder_candidate(pts: np.ndarray, nrms: np.ndarray, rng: np.random.Generator) -> Optional[CylinderPrimitive]:
    ax_res = _estimate_revolution_axis_2d_irls(pts, nrms, rng)
    if ax_res is None:
        return None
    c0, axis, sign = ax_res
    if abs(float(np.median(nrms @ axis))) > 0.22:
        return None
    if _check_arc_span_deg(pts, c0, axis) < 40.0:
        return None
    rel = pts - c0[None, :]
    perp = rel - (rel @ axis)[:, None] * axis[None, :]
    r_vals = np.linalg.norm(perp, axis=1)
    r_med = float(np.median(r_vals))
    diag = float(np.linalg.norm(pts.max(axis=0) - pts.min(axis=0)))
    if r_med < 0.003 or r_med > max(0.08, 1.8 * diag):
        return None
    return CylinderPrimitive(c0, axis, r_med, sign=sign)


def _fit_cone_candidate(pts: np.ndarray, nrms: np.ndarray, rng: np.random.Generator) -> Optional[ConePrimitive]:
    """Closed-form Gauss-sphere 3-normal Cone RANSAC + linear mantle fit."""
    n_pts = len(pts)
    if n_pts < 30:
        return None

    best_ax = None
    best_inl = 0
    idx3 = rng.integers(0, n_pts, size=(120, 3))
    ones = np.ones(3, dtype=np.float64)
    for i0, i1, i2 in idx3.tolist():
        N3 = np.vstack([nrms[i0], nrms[i1], nrms[i2]])
        if abs(float(np.linalg.det(N3))) < 0.06:
            continue
        try:
            v_sol = np.linalg.solve(N3, ones)
        except np.linalg.LinAlgError:
            continue
        vn = float(np.linalg.norm(v_sol))
        if vn < 1.06 or vn > 19.0:  # half-angle phi in [~3 deg, ~70 deg]
            continue
        ax = v_sol / vn
        sin_p = 1.0 / vn
        inl = int(np.count_nonzero(np.abs(nrms @ ax - sin_p) <= 0.055))
        if inl > best_inl:
            best_inl = inl
            best_ax = ax

    if best_ax is None or best_inl < int(0.45 * n_pts):
        return None

    # Refine axis center in 2D plane perpendicular to best_ax
    u, v = _orthonormal_tangent_basis(best_ax)
    nx, ny = nrms @ u, nrms @ v
    nxy = np.hypot(nx, ny)
    ok = nxy > 0.35
    if int(np.count_nonzero(ok)) < 25:
        return None
    tk = np.column_stack([-ny[ok] / nxy[ok], nx[ok] / nxy[ok]])
    pk = np.column_stack([(pts @ u)[ok], (pts @ v)[ok]])
    try:
        c2 = np.linalg.solve(tk.T @ tk + 1e-8 * np.eye(2), tk.T @ np.sum(tk * pk, axis=1))
    except np.linalg.LinAlgError:
        return None

    z_mean = float(np.mean(pts @ best_ax))
    c0 = c2[0] * u + c2[1] * v + z_mean * best_ax
    if _check_arc_span_deg(pts, c0, best_ax) < 45.0:
        return None

    rel = pts - c0[None, :]
    z = rel @ best_ax
    if float(np.percentile(z, 95) - np.percentile(z, 5)) < 0.012:
        return None
    r = np.hypot(rel @ u, rel @ v)
    rad_dot = (rel @ u) * nx + (rel @ v) * ny
    sign = 1.0 if float(np.median(rad_dot)) >= 0.0 else -1.0

    slope, r0 = np.polyfit(z, r, 1)
    phi_deg = abs(math.degrees(math.atan(float(slope))))
    if phi_deg < 2.8 or phi_deg > 72.0 or r0 <= 0.001:
        return None
    return ConePrimitive(c0, best_ax, float(r0), float(slope), sign=sign)


def _fit_sphere_candidate(pts: np.ndarray, nrms: np.ndarray, rng: np.random.Generator) -> Optional[SpherePrimitive]:
    n_pts = len(pts)
    if n_pts < 30:
        return None
    # Check 3D normal spread (must bend along TWO independent directions!)
    cov_n = (nrms.T @ nrms) / float(n_pts)
    eigs_n = np.linalg.eigvalsh(cov_n)
    if float(eigs_n[1]) < 0.025:
        return None

    # Least-squares 3D normal line intersection: sum (I - n_i n_i^T) c = sum (I - n_i n_i^T) p_i
    A = np.zeros((3, 3), dtype=np.float64)
    b = np.zeros(3, dtype=np.float64)
    step = max(1, n_pts // 300)
    for p_i, n_i in zip(pts[::step], nrms[::step]):
        P_ort = np.eye(3) - np.outer(n_i, n_i)
        A += P_ort
        b += P_ort @ p_i
    if abs(float(np.linalg.det(A))) < 1e-6:
        return None
    try:
        c0 = np.linalg.solve(A, b)
    except np.linalg.LinAlgError:
        return None
    rel = pts - c0[None, :]
    r_vals = np.linalg.norm(rel, axis=1)
    r_med = float(np.median(r_vals))
    diag = float(np.linalg.norm(pts.max(axis=0) - pts.min(axis=0)))
    if r_med < 0.004 or r_med > max(0.10, 1.8 * diag):
        return None
    sign = 1.0 if float(np.median(np.sum(rel * nrms, axis=1))) >= 0.0 else -1.0
    return SpherePrimitive(c0, r_med, sign=sign)


def _fit_bspline_revolve_candidate(pts: np.ndarray, nrms: np.ndarray, rng: np.random.Generator) -> Optional[BSplineRevolvePrimitive]:
    ax_res = _estimate_revolution_axis_2d_irls(pts, nrms, rng)
    if ax_res is None:
        return None
    c0, axis, sign = ax_res
    if _check_arc_span_deg(pts, c0, axis) < 65.0:
        return None
    rel = pts - c0[None, :]
    z = rel @ axis
    z_lo, z_hi = float(np.min(z)), float(np.max(z))
    if z_hi - z_lo < 0.018:
        return None
    perp = rel - z[:, None] * axis[None, :]
    r = np.linalg.norm(perp, axis=1)
    n_knots = int(np.clip(round((z_hi - z_lo) / 0.012) + 2, 6, 10))
    sp = _fit_regularized_1d_spline(z, r, z_lo, z_hi, n_knots=n_knots, ridge_lam=0.06, periodic=False)
    if sp is None:
        return None
    zk, rk, sk = sp
    if np.any(rk < 0.002):
        return None
    return BSplineRevolvePrimitive(c0, axis, zk, rk, sk, sign=sign)


def _fit_bspline_extrude_candidate(pts: np.ndarray, nrms: np.ndarray) -> Optional[BSplineExtrudePrimitive]:
    """Fit generalized extruded 2D B-spline profile when normals lie perpendicular to a common extrusion axis."""
    if len(pts) < 60:
        return None
    _, evecs = np.linalg.eigh((nrms.T @ nrms) / float(len(nrms)))
    axis = evecs[:, 0]
    if float(np.percentile(np.abs(nrms @ axis), 85)) > 0.18:
        return None
    u, v = _orthonormal_tangent_basis(axis)
    c0 = pts.mean(axis=0)
    if _check_arc_span_deg(pts, c0, axis) < 210.0:
        return None
    rel = pts - c0[None, :]
    if float(np.percentile(rel @ axis, 95) - np.percentile(rel @ axis, 5)) < 0.015:
        return None
    x2, y2 = rel @ u, rel @ v
    r = np.hypot(x2, y2)
    th = np.mod(np.arctan2(y2, x2), 2.0 * math.pi)
    sp = _fit_regularized_1d_spline(th, r, 0.0, 2.0 * math.pi, n_knots=13, ridge_lam=0.05, periodic=True)
    if sp is None:
        return None
    tk, rk, sk = sp
    sign = 1.0 if float(np.median(x2 * (nrms @ u) + y2 * (nrms @ v))) >= 0.0 else -1.0
    return BSplineExtrudePrimitive(c0, axis, u, v, tk, rk, sk, sign=sign)


def _select_best_primitive_bic(
    pts: np.ndarray,
    nrms: np.ndarray,
    areas_v: np.ndarray,
    rng: np.random.Generator,
    max_rmse_m: float = 0.0014,
    min_normal_cos: float = 0.90,
) -> Optional[Tuple[AnalyticPrimitive, float]]:
    """Evaluate all 6 analytic/spline families on patch vertices and pick winner via BIC."""
    cands: List[AnalyticPrimitive] = []
    pl = _fit_plane_candidate(pts, nrms, areas_v)
    if pl is not None:
        cands.append(pl)
    cy = _fit_cylinder_candidate(pts, nrms, rng)
    if cy is not None:
        cands.append(cy)
    co = _fit_cone_candidate(pts, nrms, rng)
    if co is not None:
        cands.append(co)
    sp = _fit_sphere_candidate(pts, nrms, rng)
    if sp is not None:
        cands.append(sp)
    br = _fit_bspline_revolve_candidate(pts, nrms, rng)
    if br is not None:
        cands.append(br)
    be = _fit_bspline_extrude_candidate(pts, nrms)
    if be is not None:
        cands.append(be)

    if not cands:
        return None

    n_eff = float(min(len(pts), 380))
    sigma0_sq = 0.00055 ** 2
    best_prim = None
    best_bic = 1e18
    best_rmse = 999.0

    for pr in cands:
        f, g = pr.eval_fg(pts)
        rmse = float(np.sqrt(np.mean(f * f)))
        ncos = float(np.mean(np.sum(g * nrms, axis=1)))
        if rmse > max_rmse_m or ncos < min_normal_cos:
            continue
        bic = n_eff * math.log(max(rmse * rmse, sigma0_sq)) + float(pr.dof) * math.log(max(10.0, n_eff))
        if bic < best_bic:
            best_bic = bic
            best_prim = pr
            best_rmse = rmse

    return (best_prim, best_rmse) if best_prim is not None else None


def _split_hybrid_patch_and_fit(
    p_tris: np.ndarray,
    verts: np.ndarray,
    v_normals: np.ndarray,
    tris: np.ndarray,
    f_adj: Dict[int, List[int]],
    f_normals: np.ndarray,
    f_areas: np.ndarray,
    rng: np.random.Generator,
    max_rmse_m: float = 0.0014,
) -> List[Tuple[np.ndarray, Optional[AnalyticPrimitive]]]:
    """Fit patch directly, or split smooth hybrid patches (e.g. mug body + welded handle) into contiguous sub-patches."""
    def _patch_vert_samples(t_arr: np.ndarray):
        v_ids = np.unique(tris[t_arr].reshape(-1))
        if len(v_ids) > 1600:
            v_ids = v_ids[:: max(1, len(v_ids) // 1600)]
        w_v = np.ones(len(v_ids), dtype=np.float64)
        return verts[v_ids], v_normals[v_ids], w_v

    pts, nrms, w_v = _patch_vert_samples(p_tris)
    direct = _select_best_primitive_bic(pts, nrms, w_v, rng, max_rmse_m=max_rmse_m)
    if direct is not None or len(p_tris) < 120:
        return [(p_tris, direct[0] if direct is not None else None)]

    # Smooth hybrid patch (e.g. revolved body + smooth handle weld): probe RANSAC sub-regions
    t_centers = (verts[tris[p_tris, 0]] + verts[tris[p_tris, 1]] + verts[tris[p_tris, 2]]) / 3.0
    t_nrms = f_normals[p_tris]
    p_set = set(p_tris.tolist())

    best_sub = None
    best_sub_count = 0
    best_sub_prim = None
    step_s = max(1, len(p_tris) // 8)
    tree_tc = cKDTree(t_centers)
    diag = float(np.linalg.norm(t_centers.max(axis=0) - t_centers.min(axis=0)))

    for s_i in range(0, len(p_tris), step_s):
        loc_ids = tree_tc.query_ball_point(t_centers[s_i], r=0.45 * diag)
        if len(loc_ids) < 60:
            continue
        loc_arr = np.asarray(loc_ids, dtype=np.int64)
        cand_fit = _select_best_primitive_bic(
            t_centers[loc_arr], t_nrms[loc_arr], f_areas[p_tris[loc_arr]], rng, max_rmse_m=max_rmse_m * 1.15
        )
        if cand_fit is None:
            continue
        prim_c = cand_fit[0]
        f_all, g_all = prim_c.eval_fg(t_centers)
        inl_mask = (np.abs(f_all) <= max_rmse_m * 1.8) & (np.sum(g_all * t_nrms, axis=1) >= 0.86)
        inl_global = set(p_tris[inl_mask].tolist())
        if len(inl_global) < max(60, int(0.25 * len(p_tris))):
            continue

        seen_c = set()
        for st_t in inl_global:
            if st_t in seen_c:
                continue
            comp_c = []
            q = deque([st_t])
            seen_c.add(st_t)
            while q:
                u = q.popleft()
                comp_c.append(u)
                for nb in f_adj[u]:
                    if nb in inl_global and nb not in seen_c:
                        seen_c.add(nb)
                        q.append(nb)
            if len(comp_c) > best_sub_count:
                best_sub_count = len(comp_c)
                best_sub = np.asarray(comp_c, dtype=np.int64)
                best_sub_prim = prim_c

    if best_sub is None or best_sub_count < max(60, int(0.25 * len(p_tris))):
        return [(p_tris, None)]

    pts_s, nrms_s, w_s = _patch_vert_samples(best_sub)
    refit = _select_best_primitive_bic(pts_s, nrms_s, w_s, rng, max_rmse_m=max_rmse_m * 1.1)
    final_prim = refit[0] if refit is not None else best_sub_prim

    out_list: List[Tuple[np.ndarray, Optional[AnalyticPrimitive]]] = [(best_sub, final_prim)]
    rem_set = p_set - set(best_sub.tolist())
    seen_r = set()
    for rt in rem_set:
        if rt in seen_r:
            continue
        comp_r = []
        q = deque([rt])
        seen_r.add(rt)
        while q:
            u = q.popleft()
            comp_r.append(u)
            for nb in f_adj[u]:
                if nb in rem_set and nb not in seen_r:
                    seen_r.add(nb)
                    q.append(nb)
        rem_arr = np.asarray(comp_r, dtype=np.int64)
        if len(rem_arr) >= 40:
            pr_r, nr_r, wr_r = _patch_vert_samples(rem_arr)
            fit_r = _select_best_primitive_bic(pr_r, nr_r, wr_r, rng, max_rmse_m=max_rmse_m)
            out_list.append((rem_arr, fit_r[0] if fit_r is not None else None))
        else:
            out_list.append((rem_arr, None))
    return out_list


# ── 4. Conditional Datum Locking (±4.0 deg) & 2/3-Surface Gauss-Newton Snap ──

def _lock_conditional_datum_orientations(
    patch_records: List[Tuple[np.ndarray, Optional[AnalyticPrimitive], float]],
    verts: np.ndarray,
    tris: np.ndarray,
    tol_deg: float = 4.0,
) -> int:
    """Lock nearly parallel/orthogonal planes & revolution axes within +-tol_deg (preserves 30/45 deg chamfers!)."""
    sin_tol = math.sin(math.radians(tol_deg))
    cos_tol = math.cos(math.radians(tol_deg))
    locked_dirs: List[np.ndarray] = []
    snapped_datums = 0

    order = sorted(range(len(patch_records)), key=lambda i: -patch_records[i][2])
    for idx in order:
        p_tris, prim, _ = patch_records[idx]
        if prim is None:
            continue
        vec = None
        if isinstance(prim, PlanePrimitive):
            vec = prim.normal.copy()
        elif isinstance(prim, (CylinderPrimitive, ConePrimitive, BSplineRevolvePrimitive, BSplineExtrudePrimitive)):
            vec = prim.axis.copy()
        if vec is None:
            continue

        new_vec = vec.copy()
        changed = False
        # 1. Parallel / anti-parallel snap
        for d_ref in locked_dirs:
            dot = float(np.dot(new_vec, d_ref))
            if abs(dot) >= cos_tol:
                new_vec = d_ref.copy() if dot >= 0.0 else (-d_ref.copy())
                changed = True
                break

        # 2. Orthogonal snap (against up to 2 mutually orthogonal locked datums)
        if not changed:
            ortho_refs = [d_ref for d_ref in locked_dirs if abs(float(np.dot(new_vec, d_ref))) <= sin_tol]
            if len(ortho_refs) >= 2 and abs(float(np.dot(ortho_refs[0], ortho_refs[1]))) <= 0.02:
                cr = np.cross(ortho_refs[0], ortho_refs[1])
                cr /= max(1e-12, float(np.linalg.norm(cr)))
                new_vec = cr if float(np.dot(new_vec, cr)) >= 0.0 else -cr
                changed = True
            elif len(ortho_refs) >= 1:
                d_ref = ortho_refs[0]
                new_vec = new_vec - float(np.dot(new_vec, d_ref)) * d_ref
                new_vec /= max(1e-12, float(np.linalg.norm(new_vec)))
                changed = True

        if changed:
            v_ids = np.unique(tris[p_tris].reshape(-1))
            pts_p = verts[v_ids]
            if isinstance(prim, PlanePrimitive):
                prim.normal = new_vec
                prim.d = -float(np.median(pts_p @ new_vec))
                snapped_datums += 1
            elif isinstance(prim, CylinderPrimitive):
                c_mean = pts_p.mean(axis=0)
                prim.axis = new_vec
                prim.center = c_mean - float(np.dot(c_mean, new_vec)) * new_vec
                rel = pts_p - prim.center[None, :]
                prim.radius = float(np.median(np.linalg.norm(rel - (rel @ new_vec)[:, None] * new_vec[None, :], axis=1)))
                snapped_datums += 1

        if not any(abs(float(np.dot(new_vec, d_ref))) > 0.999 for d_ref in locked_dirs):
            locked_dirs.append(new_vec)

    return snapped_datums


def _is_vertex_move_safe_local(
    vi: int,
    new_pos: np.ndarray,
    verts: np.ndarray,
    tris: np.ndarray,
    v_to_tris: List[List[int]],
) -> bool:
    for fi in v_to_tris[vi]:
        a, b, c = int(tris[fi, 0]), int(tris[fi, 1]), int(tris[fi, 2])
        p0, p1, p2 = verts[a], verts[b], verts[c]
        old_n = np.cross(p1 - p0, p2 - p0)
        old_l = float(np.linalg.norm(old_n))
        if old_l < 1e-12:
            continue
        q0 = new_pos if a == vi else p0
        q1 = new_pos if b == vi else p1
        q2 = new_pos if c == vi else p2
        new_n = np.cross(q1 - q0, q2 - q0)
        new_l = float(np.linalg.norm(new_n))
        if new_l < 1e-11 or float(np.dot(old_n, new_n)) / (old_l * new_l) < 0.24:
            return False
    return True


def _project_vertices_onto_patches_and_seams(
    verts: np.ndarray,
    tris: np.ndarray,
    primitives: List[AnalyticPrimitive],
    vert_prim_sets: List[List[int]],
    vert_touches_freeform: np.ndarray,
    snap_radius_m: float = 0.0030,
    interior_alpha: float = 0.88,
) -> Tuple[np.ndarray, int, int, int]:
    """Project interior vertices onto primitives and boundary vertices onto 2/3-surface Newton intersections."""
    out_v = verts.copy()
    v_to_tris: List[List[int]] = [[] for _ in range(len(verts))]
    for fi, (a, b, c) in enumerate(tris):
        v_to_tris[a].append(fi); v_to_tris[b].append(fi); v_to_tris[c].append(fi)

    interior_cnt = 0
    seam_cnt = 0
    corner_cnt = 0

    for vi, p_list in enumerate(vert_prim_sets):
        if not p_list:
            continue
        x0 = out_v[vi].copy()
        x_cur = x0.copy()
        k_p = len(p_list)

        if k_p == 1:
            pr = primitives[p_list[0]]
            f, g = pr.eval_fg(x_cur[None, :])
            alpha = 0.45 if vert_touches_freeform[vi] else interior_alpha
            x_cur = x_cur - (alpha * float(f[0])) * g[0]
        elif k_p == 2:
            pr1, pr2 = primitives[p_list[0]], primitives[p_list[1]]
            for _ in range(3):
                f1, g1 = pr1.eval_fg(x_cur[None, :])
                f2, g2 = pr2.eval_fg(x_cur[None, :])
                if abs(float(np.dot(g1[0], g2[0]))) > 0.95:
                    x_cur = x_cur - 0.5 * (float(f1[0]) * g1[0] + float(f2[0]) * g2[0])
                    break
                J = np.vstack([g1[0], g2[0]])  # (2, 3)
                f_vec = np.array([float(f1[0]), float(f2[0])], dtype=np.float64)
                try:
                    dx = -J.T @ np.linalg.solve(J @ J.T + 1e-6 * np.eye(2), f_vec)
                except np.linalg.LinAlgError:
                    break
                x_cur = x_cur + dx
                if float(np.linalg.norm(dx)) < 1e-6:
                    break
        else:
            # >= 3 primitives meeting at a corner
            sub_ps = [primitives[idx] for idx in p_list[:4]]
            for _ in range(3):
                fs, gs = [], []
                for pr in sub_ps:
                    fi, gi = pr.eval_fg(x_cur[None, :])
                    fs.append(float(fi[0]))
                    gs.append(gi[0])
                J = np.vstack(gs)
                f_vec = np.asarray(fs, dtype=np.float64)
                svals = np.linalg.svd(J, compute_uv=False)
                try:
                    if len(svals) < 3 or svals[2] < 0.18:
                        dx = -J[:2].T @ np.linalg.solve(J[:2] @ J[:2].T + 1e-6 * np.eye(2), f_vec[:2])
                    else:
                        dx = -np.linalg.solve(J.T @ J + 1e-6 * np.eye(3), J.T @ f_vec)
                except np.linalg.LinAlgError:
                    break
                x_cur = x_cur + dx
                if float(np.linalg.norm(dx)) < 1e-6:
                    break

        disp = x_cur - x0
        dn = float(np.linalg.norm(disp))
        if dn < 1e-6 or dn > snap_radius_m:
            continue

        applied = False
        for scale in (1.0, 0.5):
            cand = x0 + scale * disp
            if _is_vertex_move_safe_local(vi, cand, out_v, tris, v_to_tris):
                out_v[vi] = cand
                applied = True
                break
        if applied:
            if k_p == 1:
                interior_cnt += 1
            elif k_p == 2:
                seam_cnt += 1
            else:
                corner_cnt += 1

    return out_v, interior_cnt, seam_cnt, corner_cnt


# ── 5. Color Transfer & True Mesh-Raycast Z-Buffer Multi-View Color Baker ────

def _transfer_colors_closest_surface(
    src_colored_mesh: o3d.geometry.TriangleMesh,
    dst_mesh: o3d.geometry.TriangleMesh,
) -> None:
    """Preserve crisp vertex colors across Open3D quadric decimation via closest-surface / KDTree lookup."""
    if not src_colored_mesh.has_vertex_colors() or len(dst_mesh.vertices) == 0:
        return
    src_v = np.asarray(src_colored_mesh.vertices, dtype=np.float64)
    src_c = np.asarray(src_colored_mesh.vertex_colors, dtype=np.float64)
    dst_v = np.asarray(dst_mesh.vertices, dtype=np.float64)
    tree = cKDTree(src_v)
    dists, nn = tree.query(dst_v, k=3)
    w = 1.0 / np.maximum(dists, 1e-6)
    w /= np.sum(w, axis=1, keepdims=True)
    cols = np.sum(src_c[nn] * w[:, :, None], axis=1)
    dst_mesh.vertex_colors = o3d.utility.Vector3dVector(np.clip(cols, 0.0, 1.0))


def bake_raycast_zbuffer_colors(
    mesh: o3d.geometry.TriangleMesh,
    reg_ids: List[int],
    T_w_from_cam: Dict[int, np.ndarray],
    color_np: List[np.ndarray],
    depth_np: List[np.ndarray],
    masks: List[Optional[np.ndarray]],
    metas: List[dict],
    K: np.ndarray,
    depth_scale: float,
) -> None:
    """True 3D Mesh Raycast Z-Buffer Multi-View Color Baker (prevents handle->wall color bleed & strips glare)."""
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    nrms = np.asarray(mesh.vertex_normals, dtype=np.float64)
    if len(verts) == 0 or not reg_ids:
        return

    fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
    H, W = color_np[reg_ids[0]].shape[:2]

    # Global diffuse white-point exposure gain
    fg_vals = []
    for idx in reg_ids:
        m = masks[idx]
        if m is None:
            continue
        hsv = cv2.cvtColor(color_np[idx], cv2.COLOR_BGR2HSV)
        diff = (m > 0) & ~((hsv[:, :, 2] >= 236) & (hsv[:, :, 1] < 85))
        if np.any(diff):
            fg_vals.append(color_np[idx][diff].max(axis=1))
    exp_gain = 1.0
    if fg_vals:
        p90 = float(np.percentile(np.concatenate(fg_vals), 90)) / 255.0
        if p90 < 0.78:
            exp_gain = float(np.clip(0.88 / max(0.38, p90), 1.0, 1.65))

    def _lift(rgb_arr: np.ndarray) -> np.ndarray:
        if exp_gain <= 1.02:
            return rgb_arr
        x = rgb_arr * exp_gain
        return np.where(x <= 0.84, x, 1.0 - 0.16 * np.exp(-(x - 0.84) / 0.16))

    # Build Open3D RaycastingScene on the crystallized CAD mesh itself for exact 3D Z-buffer occlusion
    scene = None
    try:
        scene = o3d.t.geometry.RaycastingScene()
        scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
    except Exception:
        scene = None

    prior_cols = (
        np.asarray(mesh.vertex_colors, dtype=np.float64).copy()
        if mesh.has_vertex_colors() and len(mesh.vertex_colors) == len(verts)
        else np.tile(np.array([0.55, 0.55, 0.55]), (len(verts), 1))
    )
    col_acc = prior_cols * 0.04
    w_sum = np.full(len(verts), 0.04, dtype=np.float64)

    for idx in reg_ids:
        if masks[idx] is None:
            continue
        m_er = cv2.erode((masks[idx] > 0).astype(np.uint8), np.ones((5, 5), np.uint8), iterations=1)
        if int(np.count_nonzero(m_er)) < 150:
            m_er = (masks[idx] > 0).astype(np.uint8)
        hsv = cv2.cvtColor(color_np[idx], cv2.COLOR_BGR2HSV)
        glare = (hsv[:, :, 2] >= 236) & (hsv[:, :, 1] < 82)
        rgb_img = _lift(cv2.cvtColor(color_np[idx], cv2.COLOR_BGR2RGB).astype(np.float64) / 255.0)
        dm = depth_np[idx].astype(np.float64) / float(depth_scale)

        Tw = T_w_from_cam[idx]
        cam_o = Tw[:3, 3]
        T_w2c = np.linalg.inv(Tw)
        pc = (verts @ T_w2c[:3, :3].T) + T_w2c[:3, 3]
        nc = nrms @ T_w2c[:3, :3].T
        ray_to_cam = -pc / np.maximum(1e-9, np.linalg.norm(pc, axis=1, keepdims=True))
        cos_v = np.sum(nc * ray_to_cam, axis=1)

        z = pc[:, 2]
        uf = pc[:, 0] * fx / np.maximum(1e-6, z) + cx
        vf = pc[:, 1] * fy / np.maximum(1e-6, z) + cy
        ui = np.round(uf).astype(np.int32)
        vi = np.round(vf).astype(np.int32)
        inb = (z > 0.08) & (cos_v > 0.20) & (ui >= 0) & (ui < W) & (vi >= 0) & (vi < H)
        cand_ids = np.nonzero(inb)[0]
        if len(cand_ids) == 0:
            continue

        # True 3D Mesh Z-buffer occlusion test
        if scene is not None:
            vecs = verts[cand_ids] - cam_o[None, :]
            dists_v = np.linalg.norm(vecs, axis=1)
            dirs_v = vecs / np.maximum(1e-9, dists_v[:, None])
            origins = np.broadcast_to(cam_o[None, :], vecs.shape)
            rays_t = o3d.core.Tensor(np.hstack([origins, dirs_v]).astype(np.float32))
            t_hit = scene.cast_rays(rays_t)["t_hit"].numpy()
            unoccluded = (~np.isfinite(t_hit)) | (t_hit >= dists_v - 0.0028)
            cand_ids = cand_ids[unoccluded]
            if len(cand_ids) == 0:
                continue

        u_c, v_c, z_c = ui[cand_ids], vi[cand_ids], z[cand_ids]
        d_obs = dm[v_c, u_c]
        vis = (m_er[v_c, u_c] > 0) & (~glare[v_c, u_c]) & ((d_obs <= 0.05) | (np.abs(z_c - d_obs) <= 0.009))
        hit = cand_ids[vis]
        if len(hit) == 0:
            continue

        map_x = uf[hit].reshape(-1, 1).astype(np.float32)
        map_y = vf[hit].reshape(-1, 1).astype(np.float32)
        samp_rgb = cv2.remap(
            rgb_img.astype(np.float32), map_x, map_y,
            interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE,
        ).reshape(-1, 3).astype(np.float64)

        hand_pen = max(0.20, 1.0 - 0.80 * float(metas[idx].get("hand_ratio", 0.0)))
        wv = (cos_v[hit] ** 3.5) * hand_pen
        col_acc[hit] += wv[:, None] * samp_rgb
        w_sum[hit] += wv

    # Fill any grazing/unseen vertices smoothly from high-confidence colored neighbors on mesh
    obs_mask = w_sum > 0.08
    final_cols = col_acc / w_sum[:, None]
    if np.any(obs_mask) and np.any(~obs_mask):
        tree_obs = cKDTree(verts[obs_mask])
        _, nn = tree_obs.query(verts[~obs_mask], k=1)
        final_cols[~obs_mask] = final_cols[obs_mask][nn]

    mesh.vertex_colors = o3d.utility.Vector3dVector(np.clip(final_cols, 0.0, 1.0))


# ── 6. Unified Hybrid B-Rep Crystallization Pipeline Entry ───────────────────

def _untangle_local_self_intersections(
    mesh: o3d.geometry.TriangleMesh,
    max_iters: int = 12,
) -> bool:
    """Resolve minor local self-intersections after thin-wall decimation via 1-ring/2-ring smoothing."""
    if not (mesh.is_edge_manifold(allow_boundary_edges=False) and mesh.is_vertex_manifold()):
        return False
    verts = np.asarray(mesh.vertices, dtype=np.float64).copy()
    tris = np.asarray(mesh.triangles, dtype=np.int64)
    adj: List[set] = [set() for _ in range(len(verts))]
    for a, b, c in tris:
        ia, ib, ic = int(a), int(b), int(c)
        adj[ia].update((ib, ic))
        adj[ib].update((ia, ic))
        adj[ic].update((ia, ib))

    for it in range(max_iters):
        sp = np.asarray(mesh.get_self_intersecting_triangles())
        if len(sp) == 0:
            return True
        if len(sp) > 150:
            return False
        bad_v = np.unique(tris[np.unique(sp.ravel())].ravel())
        ext_v = set(bad_v.tolist())
        for vi in bad_v.tolist():
            ext_v.update(adj[vi])
        if it >= 6:
            ring1 = list(ext_v)
            for vi in ring1:
                ext_v.update(adj[vi])
            w_self, w_nb = 0.50, 0.50
        else:
            w_self, w_nb = 0.55, 0.45
        v_new = verts.copy()
        for vi in ext_v:
            nbs = list(adj[vi])
            if nbs:
                v_new[vi] = w_self * verts[vi] + w_nb * verts[nbs].mean(axis=0)
        verts = v_new
        mesh.vertices = o3d.utility.Vector3dVector(verts)

    return len(np.asarray(mesh.get_self_intersecting_triangles())) == 0


def _remesh_watertight_kuhn_sdf(
    src_mesh: o3d.geometry.TriangleMesh,
    target_tris: int = 10000,
) -> Optional[o3d.geometry.TriangleMesh]:
    """Guaranteed-watertight remesh via RaycastingScene SDF + Kuhn Marching Tetrahedra."""
    try:
        from surfel_pose_ba import _extract_watertight_kuhn_marching_tetrahedra
    except Exception:
        return None
    if len(src_mesh.vertices) < 12 or len(src_mesh.triangles) < 12:
        return None

    tot_area = max(1e-6, float(src_mesh.get_surface_area()))
    vs = float(np.clip(math.sqrt(tot_area / (max(2000, int(target_tris)) * 0.23)), 0.0012, 0.025))
    verts = np.asarray(src_mesh.vertices, dtype=np.float64)
    try:
        scene = o3d.t.geometry.RaycastingScene()
        scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(src_mesh))
    except Exception:
        return None

    best_mesh: Optional[o3d.geometry.TriangleMesh] = None
    for _attempt in range(4):
        bmin = verts.min(axis=0) - 2.0 * vs
        bmax = verts.max(axis=0) + 2.0 * vs
        xs = np.arange(bmin[0], bmax[0] + 0.5 * vs, vs, dtype=np.float32)
        ys = np.arange(bmin[1], bmax[1] + 0.5 * vs, vs, dtype=np.float32)
        zs = np.arange(bmin[2], bmax[2] + 0.5 * vs, vs, dtype=np.float32)
        if len(xs) < 4 or len(ys) < 4 or len(zs) < 4:
            return best_mesh
        GX, GY, GZ = np.meshgrid(xs, ys, zs, indexing="ij")
        pts = np.column_stack([GX.ravel(), GY.ravel(), GZ.ravel()]).astype(np.float32)
        sdf_chunks = []
        for st_r in range(0, len(pts), 500000):
            en_r = min(len(pts), st_r + 500000)
            sdf_chunks.append(
                scene.compute_signed_distance(
                    o3d.core.Tensor(pts[st_r:en_r], dtype=o3d.core.Dtype.Float32)
                ).numpy()
            )
        sdf_grid = np.concatenate(sdf_chunks).astype(np.float32).reshape(len(xs), len(ys), len(zs))
        mr = _extract_watertight_kuhn_marching_tetrahedra(sdf_grid, bmin.astype(np.float32), float(vs))
        mr = clean_topology(mr, merge_eps=0.0, keep_largest_only=True)
        n_t = len(mr.triangles)
        if 4000 <= n_t <= 12000 and mr.is_watertight():
            return mr
        if 2000 <= n_t <= 12000 and mr.is_watertight():
            best_mesh = mr
        scale = float(np.clip(math.sqrt(max(1, n_t) / float(max(4000, int(target_tris)))), 0.75, 1.45))
        vs = float(np.clip(vs * scale, 0.0012, 0.025))
    return best_mesh


def _decimate_and_untangle(
    src_mesh: o3d.geometry.TriangleMesh,
    target_n: int,
    max_err: Optional[float],
    untangle_iters: int,
    was_watertight: bool,
) -> Optional[o3d.geometry.TriangleMesh]:
    """Simplify mesh and resolve minor self-intersections, returning None if watertightness fails."""
    if len(src_mesh.triangles) <= target_n:
        return None
    if max_err is not None:
        dec = src_mesh.simplify_quadric_decimation(
            target_number_of_triangles=int(target_n),
            maximum_error=float(max_err),
            boundary_weight=5.0,
        )
    else:
        dec = src_mesh.simplify_quadric_decimation(target_number_of_triangles=int(target_n))
    dec = clean_topology(dec, merge_eps=0.0, keep_largest_only=True)
    if was_watertight and not _untangle_local_self_intersections(dec, max_iters=untangle_iters):
        return None
    return dec


def crystallize_mesh_hybrid(
    mesh: o3d.geometry.TriangleMesh,
    target_tris: int = 8000,
    smooth: bool = True,
    snap_primitives: bool = True,
    snap_radius_mm: float = 3.0,
    ortho_tol_deg: float = 4.0,
    canonicalize: bool = True,
    bake_inputs: Optional[dict] = None,
    known_watertight: Optional[bool] = None,
) -> Tuple[o3d.geometry.TriangleMesh, dict]:
    """Run full Stage-5 Patch-Level Hybrid B-Rep Crystallization on any triangle mesh."""
    t0 = time.perf_counter()
    if known_watertight is True:
        mesh = clean_topology(mesh, merge_eps=0.0)
        was_watertight = True
    else:
        mesh = clean_topology(mesh, merge_eps=1e-6)
        was_watertight = bool(mesh.is_watertight())

    verts_init = np.asarray(mesh.vertices, dtype=np.float64)
    if len(verts_init) == 0:
        return mesh, {"planes_snapped": 0, "cylinders_snapped": 0, "watertight": False}
    if float(np.linalg.norm(verts_init.max(axis=0) - verts_init.min(axis=0))) > 10.0:
        mesh.vertices = o3d.utility.Vector3dVector(verts_init * 0.001)
        mesh.compute_vertex_normals()

    verts_safe_input = np.asarray(mesh.vertices, dtype=np.float64).copy()
    mesh_safe_copy = None
    if was_watertight and target_tris and len(mesh.triangles) > target_tris > 400:
        mesh_safe_copy = o3d.geometry.TriangleMesh(mesh)

    if smooth:
        mesh = bilateral_normal_smooth(mesh, normal_iters=4, vertex_iters=6, sigma_angle_deg=25.0)

    counts_by_kind = {
        "plane": 0,
        "cylinder": 0,
        "cone": 0,
        "sphere": 0,
        "bspline_revolve": 0,
        "bspline_extrude": 0,
        "freeform": 0,
    }
    datums_locked = 0
    interior_snapped = 0
    seam_snapped = 0
    corner_snapped = 0

    primitives: List[AnalyticPrimitive] = []
    pre_verts_ref = None
    pre_vert_prim_sets: List[List[int]] = []
    pre_vert_freeform = None
    snap_radius_m = float(snap_radius_mm) / 1000.0

    if snap_primitives and len(mesh.triangles) >= 40:
        verts = np.asarray(mesh.vertices, dtype=np.float64)
        v_nrms = np.asarray(mesh.vertex_normals, dtype=np.float64)
        tris = np.asarray(mesh.triangles, dtype=np.int64)
        rng = np.random.default_rng(42)

        raw_patches, f_adj, f_normals, f_areas = _segment_initial_patches(
            verts, tris, crease_deg=24.0, v_normals=v_nrms
        )
        patch_records: List[Tuple[np.ndarray, Optional[AnalyticPrimitive], float]] = []
        for p_tris in raw_patches:
            area_p = float(np.sum(f_areas[p_tris]))
            if len(p_tris) < 24:
                patch_records.append((p_tris, None, area_p))
                continue
            sub_list = _split_hybrid_patch_and_fit(p_tris, verts, v_nrms, tris, f_adj, f_normals, f_areas, rng)
            for st_tris, st_prim in sub_list:
                patch_records.append((st_tris, st_prim, float(np.sum(f_areas[st_tris]))))

        datums_locked = _lock_conditional_datum_orientations(patch_records, verts, tris, tol_deg=ortho_tol_deg)

        tri_prim_id = np.full(len(tris), -1, dtype=np.int64)
        for st_tris, st_prim, _ in patch_records:
            if st_prim is None:
                counts_by_kind["freeform"] += 1
            else:
                pid = len(primitives)
                primitives.append(st_prim)
                tri_prim_id[st_tris] = pid
                counts_by_kind[st_prim.kind] = counts_by_kind.get(st_prim.kind, 0) + 1

        if primitives:
            vert_psets: List[set] = [set() for _ in range(len(verts))]
            vert_ff = np.zeros(len(verts), dtype=bool)
            for fi, (a, b, c) in enumerate(tris):
                pid = int(tri_prim_id[fi])
                for vi in (int(a), int(b), int(c)):
                    if pid >= 0:
                        vert_psets[vi].add(pid)
                    else:
                        vert_ff[vi] = True

            # Expand seam membership across 1-ring transition band so Marching-Tetrahedra bevel strips snap sharp
            edges = np.vstack([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]])
            edge_len_med = float(np.median(np.linalg.norm(verts[edges[:, 1]] - verts[edges[:, 0]], axis=1)))
            if edge_len_med <= snap_radius_m:
                expanded = [set(s) for s in vert_psets]
                for u, v in edges:
                    iu, iv = int(u), int(v)
                    if len(vert_psets[iu]) == 1 and len(vert_psets[iv]) == 1 and vert_psets[iu] != vert_psets[iv]:
                        if float(np.linalg.norm(verts[iu] - verts[iv])) <= 0.85 * snap_radius_m:
                            expanded[iu].update(vert_psets[iv])
                            expanded[iv].update(vert_psets[iu])
                vert_psets = expanded

            pre_vert_prim_sets = [sorted(s) for s in vert_psets]
            pre_vert_freeform = vert_ff
            new_verts, interior_snapped, seam_snapped, corner_snapped = _project_vertices_onto_patches_and_seams(
                verts, tris, primitives, pre_vert_prim_sets, pre_vert_freeform, snap_radius_m=snap_radius_m
            )
            mesh.vertices = o3d.utility.Vector3dVector(new_verts)
            mesh.compute_vertex_normals()
            pre_verts_ref = new_verts.copy()

    colored_ref = o3d.geometry.TriangleMesh(mesh) if mesh.has_vertex_colors() else None
    decimated = False

    # 3-Tier Curvature & Seam-Preserving Decimation + Guaranteed-Watertight Remesh Fallback
    if target_tris and len(mesh.triangles) > target_tris > 400:
        for tier_idx in (1, 2, 3):
            cand: Optional[o3d.geometry.TriangleMesh] = None
            if tier_idx == 1:
                cand = _decimate_and_untangle(
                    mesh, int(target_tris), max_err=1e-5, untangle_iters=10, was_watertight=was_watertight
                )
            elif tier_idx == 2 and was_watertight and mesh_safe_copy is not None:
                mesh_t5 = o3d.geometry.TriangleMesh(mesh_safe_copy).filter_smooth_taubin(5)
                t_t2 = min(12000, max(int(target_tris), 12000))
                cand = _decimate_and_untangle(
                    mesh_t5, t_t2, max_err=None, untangle_iters=14, was_watertight=True
                )
            elif tier_idx == 3 and was_watertight and mesh_safe_copy is not None:
                t_t3 = min(11000, max(int(target_tris), 9500))
                cand = _remesh_watertight_kuhn_sdf(mesh_safe_copy, target_tris=t_t3)

            if cand is None:
                continue
            mesh = cand
            decimated = True
            if primitives and pre_verts_ref is not None and len(mesh.vertices) > 0:
                dv = np.asarray(mesh.vertices, dtype=np.float64).copy()
                dt = np.asarray(mesh.triangles, dtype=np.int64)
                _, nn_p = cKDTree(pre_verts_ref).query(dv, k=1)
                dec_psets = [pre_vert_prim_sets[int(i)] for i in nn_p]
                dec_ff = pre_vert_freeform[nn_p]
                dv_snapped, _, _, _ = _project_vertices_onto_patches_and_seams(
                    dv,
                    dt,
                    primitives,
                    dec_psets,
                    dec_ff,
                    snap_radius_m=min(snap_radius_m * 0.75, 0.0020),
                    interior_alpha=0.92,
                )
                mesh.vertices = o3d.utility.Vector3dVector(dv_snapped)
                if was_watertight and not _untangle_local_self_intersections(mesh, max_iters=6):
                    mesh.vertices = o3d.utility.Vector3dVector(dv)
                mesh.compute_vertex_normals()

            if colored_ref is not None and bake_inputs is None:
                _transfer_colors_closest_surface(colored_ref, mesh)
            break

    if decimated and was_watertight:
        final_wt = bool(mesh.is_watertight())
    elif not decimated and was_watertight:
        if len(mesh.triangles) > 60000 or not _untangle_local_self_intersections(mesh, max_iters=4):
            mesh.vertices = o3d.utility.Vector3dVector(verts_safe_input)
            mesh.compute_vertex_normals()
        final_wt = True
    else:
        final_wt = bool(mesh.is_watertight())

    # True Raycast Z-Buffer Multi-View Color Baking (executed BEFORE canonical centering/rotation!)
    if bake_inputs is not None:
        bake_raycast_zbuffer_colors(
            mesh=mesh,
            reg_ids=bake_inputs["reg_ids"],
            T_w_from_cam=bake_inputs["T_w_from_cam"],
            color_np=bake_inputs["color_np"],
            depth_np=bake_inputs["depth_np"],
            masks=bake_inputs["masks"],
            metas=bake_inputs["metas"],
            K=bake_inputs["K"],
            depth_scale=bake_inputs["depth_scale"],
        )

    if canonicalize:
        mesh = canonicalize_area_weighted(mesh)

    report = {
        "planes_snapped": counts_by_kind["plane"],
        "cylinders_snapped": counts_by_kind["cylinder"],
        "cones_snapped": counts_by_kind["cone"],
        "spheres_snapped": counts_by_kind["sphere"],
        "bsplines_snapped": counts_by_kind["bspline_revolve"] + counts_by_kind["bspline_extrude"],
        "freeform_patches": counts_by_kind["freeform"],
        "datums_ortho_locked": datums_locked,
        "interior_verts_projected": interior_snapped,
        "seam_verts_snapped": seam_snapped,
        "corner_verts_snapped": corner_snapped,
        "watertight": bool(final_wt),
        "elapsed_sec": round(time.perf_counter() - t0, 3),
    }
    return mesh, report


def snap_planes_and_cylinders(
    mesh: o3d.geometry.TriangleMesh,
    plane_tol_m: float = 0.0025,
    max_planes: int = 6,
) -> Tuple[o3d.geometry.TriangleMesh, dict]:
    """Backward-compatible wrapper invoking full Stage-5 patch-level hybrid B-Rep projection."""
    _ = (plane_tol_m, max_planes)
    return crystallize_mesh_hybrid(
        mesh, target_tris=0, smooth=False, snap_primitives=True, canonicalize=False
    )


def main():
    ap = argparse.ArgumentParser(description="Zero2CAD v3 Stage-5 Hybrid B-Rep Crystallizer")
    ap.add_argument("input_mesh", help="Input .ply / .obj / .stl mesh")
    ap.add_argument("-o", "--output", required=True, help="Output canonical .ply path")
    ap.add_argument("--target-tris", type=int, default=8000, help="Target triangle count for CADHierarchy (0 = keep)")
    ap.add_argument("--smooth", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--snap-primitives", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--snap-radius-mm", type=float, default=3.0, help="Max vertex snap radius (protects real fillets)")
    ap.add_argument("--ortho-tol-deg", type=float, default=4.0, help="Conditional datum orthogonality snap tolerance")
    ap.add_argument("--canonicalize", action=argparse.BooleanOptionalAction, default=True)
    args = ap.parse_args()

    mesh = o3d.io.read_triangle_mesh(args.input_mesh)
    if mesh.is_empty():
        print(f"[Zero2CAD] ERROR: Empty mesh {args.input_mesh}", file=sys.stderr)
        sys.exit(1)

    mesh, prim_report = crystallize_mesh_hybrid(
        mesh=mesh,
        target_tris=args.target_tris,
        smooth=args.smooth,
        snap_primitives=args.snap_primitives,
        snap_radius_mm=args.snap_radius_mm,
        ortho_tol_deg=args.ortho_tol_deg,
        canonicalize=args.canonicalize,
    )

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    o3d.io.write_triangle_mesh(args.output, mesh, write_ascii=False)

    verts = np.asarray(mesh.vertices)
    diag = float(np.linalg.norm(verts.max(axis=0) - verts.min(axis=0)))
    # Strict JSON stdout contract for C++ Studio & ONNX packaging scripts
    print(json.dumps({
        "ok": True,
        "output": os.path.abspath(args.output),
        "vertices": len(mesh.vertices),
        "triangles": len(mesh.triangles),
        "bounding_diag_m": round(diag, 5),
        **prim_report,
    }))


if __name__ == "__main__":
    main()
