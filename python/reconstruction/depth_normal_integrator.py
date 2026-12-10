# -*- coding: utf-8 -*-
"""Stage 2 — Uncertainty-Weighted Perspective Screened Poisson Depth-Normal Integrator.

Eliminates 3-5 mm RealSense D435f active-stereo quantization ripples, down-weights specular
glare & grazing-angle noise, and bridges dark/glossy IR-dropout regions inside topology-safe
Stage-1 masks without hallucinating across through-holes or internal self-occlusion cliffs.
"""

import v2_env  # noqa: F401 - AMD Ryzen TSC guard must run before torch

import math
import os
import sys
import time
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F

_SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
for _cand in (
    os.path.join(_SCRIPTS_DIR, "third_party", "PromptDA"),
    os.path.join(_SCRIPTS_DIR, "v2_poc", "third_party", "PromptDA"),
):
    if os.path.isdir(_cand) and _cand not in sys.path:
        sys.path.insert(0, _cand)


def _remove_flying_depth_pixels(depth_m: np.ndarray, min_z: float = 0.08, max_z: float = 1.60) -> np.ndarray:
    """Strip range outliers and mixed-depth flying edge pixels on raw D435f depth."""
    d = depth_m.copy()
    d[(d < min_z) | (d > max_z)] = 0.0
    k3 = np.ones((3, 3), np.uint8)
    d_for_min = np.where(d > 0.0, d, 1e6).astype(np.float32)
    local_min = cv2.erode(d_for_min, k3)
    local_max = cv2.dilate(d, k3)
    step_thr = np.maximum(0.012, 0.035 * d)
    flying = (d > 0.0) & ((local_max - local_min) > step_thr)
    d[flying] = 0.0
    # Light 3x3 median spike filter preserving step edges
    med = cv2.medianBlur(d, 3)
    use_med = (d > 0.0) & (med > 0.0) & (np.abs(d - med) < 0.014)
    d[use_med] = med[use_med]
    return d


def _harmonic_init_depth_in_mask(depth_m: np.ndarray, mask_u8: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Initialize missing IR pixels inside mask smoothly from valid surrounding depth."""
    fg = mask_u8 > 0
    valid_ir = fg & (depth_m > 0.08)
    if not np.any(valid_ir):
        return depth_m.copy(), np.zeros_like(mask_u8, dtype=bool)

    # Distance in pixels from nearest valid IR measurement inside mask
    inv_valid = (~valid_ir).astype(np.uint8)
    dist_to_ir = cv2.distanceTransform(inv_valid, cv2.DIST_L2, 5)

    z_med = float(np.median(depth_m[valid_ir]))
    filled = np.where(valid_ir, depth_m, 0.0).astype(np.float32)
    for ksz, sig in ((7, 2.2), (15, 5.0), (25, 9.0), (35, 13.0)):
        v_now = (filled > 0.0).astype(np.float32)
        num = cv2.GaussianBlur(filled * v_now, (ksz, ksz), sig)
        den = cv2.GaussianBlur(v_now, (ksz, ksz), sig)
        upd = fg & (filled <= 0.0) & (den > 1e-4)
        if np.any(upd):
            filled[upd] = num[upd] / np.maximum(den[upd], 1e-5)

    still_empty = fg & (filled <= 0.0)
    if np.any(still_empty):
        filled[still_empty] = z_med
    return filled, dist_to_ir


def _normals_from_smooth_depth(
    depth_m: np.ndarray,
    mask_u8: np.ndarray,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    smooth_sigma: float = 1.6,
) -> np.ndarray:
    """Compute camera-facing 3D unit normals (H, W, 3) from a continuous depth field."""
    h, w = depth_m.shape
    out = np.zeros((h, w, 3), dtype=np.float32)
    if h < 7 or w < 7:
        return out

    val = ((mask_u8 > 0) & (depth_m > 0.08)).astype(np.float32)
    if smooth_sigma > 0.0:
        ksz = int(2 * round(2.5 * smooth_sigma) + 1)
        ksz = max(3, ksz | 1)
        num = cv2.GaussianBlur(depth_m * val, (ksz, ksz), smooth_sigma)
        den = cv2.GaussianBlur(val, (ksz, ksz), smooth_sigma)
        zs = np.where(den > 0.25, num / np.maximum(den, 1e-5), 0.0)
    else:
        zs = depth_m * val

    u = np.arange(w, dtype=np.float32)[None, :]
    v = np.arange(h, dtype=np.float32)[:, None]
    X = (u - np.float32(cx)) * zs / np.float32(fx)
    Y = (v - np.float32(cy)) * zs / np.float32(fy)
    P = np.stack([X, Y, zs], axis=-1)

    du = np.zeros_like(P)
    dv = np.zeros_like(P)
    du[:, 1:-1] = 0.5 * (P[:, 2:] - P[:, :-2])
    dv[1:-1, :] = 0.5 * (P[2:, :] - P[:-2, :])

    # Fallback one-sided differences near borders
    du[:, 0] = P[:, 1] - P[:, 0]
    du[:, -1] = P[:, -1] - P[:, -2]
    dv[0, :] = P[1, :] - P[0, :]
    dv[-1, :] = P[-1, :] - P[-2, :]

    cr = np.cross(dv, du)
    ln = np.linalg.norm(cr, axis=-1, keepdims=True)
    ok = (mask_u8 > 0) & (zs > 0.08) & (ln[..., 0] > 1e-9)
    nrm = np.where(ok[..., None], cr / np.maximum(ln, 1e-9), 0.0)

    # Orient strictly toward camera origin (0, 0, 0): n . (-P) > 0
    dots = np.sum(nrm * (-P), axis=-1, keepdims=True)
    nrm = np.where(dots < 0.0, -nrm, nrm)
    return nrm.astype(np.float32)


@torch.inference_mode()
def _diffuse_normals_chroma_bilateral_gpu(
    nrm_init: np.ndarray,
    bgr: np.ndarray,
    z_init: np.ndarray,
    ir_conf: np.ndarray,
    mask_u8: np.ndarray,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    device: torch.device,
    iters: int = 8,
) -> np.ndarray:
    """Albedo-decoupled Joint Bilateral Normal Diffusion on GPU (zero external model weights).

    Smooths out active-stereo speckle waves across curved/planar surfaces and propagates
    clean surface normals into dark/glare IR holes while preserving sharp 90-deg creases via
    CIE Lab (a*, b*) chromatic jumps, strong Scharr intensity step edges, and depth cliffs.
    """
    ys, xs = np.nonzero(mask_u8 > 0)
    if len(xs) < 30:
        return nrm_init

    h, w = mask_u8.shape
    pad = 6
    y0, y1 = max(0, int(ys.min()) - pad), min(h, int(ys.max()) + pad + 1)
    x0, x1 = max(0, int(xs.min()) - pad), min(w, int(xs.max()) + pad + 1)

    m_roi = torch.from_numpy((mask_u8[y0:y1, x0:x1] > 0).astype(np.float32)).to(device)
    n_roi = torch.from_numpy(nrm_init[y0:y1, x0:x1]).to(device)  # (Hr, Wr, 3)
    z_roi = torch.from_numpy(z_init[y0:y1, x0:x1]).to(device)
    c_roi = torch.from_numpy(np.clip(ir_conf[y0:y1, x0:x1], 0.05, 1.0)).to(device)

    lab_crop = cv2.cvtColor(bgr[y0:y1, x0:x1], cv2.COLOR_BGR2Lab).astype(np.float32)
    gray_crop = cv2.cvtColor(bgr[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    gx = cv2.Scharr(gray_crop, cv2.CV_32F, 1, 0) / 16.0
    gy = cv2.Scharr(gray_crop, cv2.CV_32F, 0, 1) / 16.0
    edge_mag = torch.from_numpy(np.hypot(gx, gy)).to(device)
    ab_t = torch.from_numpy(lab_crop[:, :, 1:3]).to(device)

    u_grid = torch.arange(x0, x1, dtype=torch.float32, device=device)[None, :]
    v_grid = torch.arange(y0, y1, dtype=torch.float32, device=device)[:, None]
    rx = (u_grid - float(cx)) / float(fx)
    ry = (v_grid - float(cy)) / float(fy)
    rx_2d, ry_2d = torch.broadcast_tensors(rx, ry)
    rays = torch.stack([rx_2d, ry_2d, torch.ones_like(rx_2d)], dim=-1)
    rays = rays / torch.clamp(torch.linalg.norm(rays, dim=-1, keepdim=True), min=1e-6)

    sigma_ab = 11.0
    sigma_n = 2.0 * math.sin(math.radians(26.0) * 0.5)
    sigma_z = 0.012
    offsets = [(-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
               (-1, -1, 0.7), (-1, 1, 0.7), (1, -1, 0.7), (1, 1, 0.7),
               (-2, 0, 0.5), (2, 0, 0.5), (0, -2, 0.5), (0, 2, 0.5)]

    n_cur = n_roi.clone()
    for _ in range(iters):
        acc = n_cur * (c_roi * m_roi).unsqueeze(-1)
        for dy, dx, w_sp in offsets:
            n_sh = torch.roll(n_cur, shifts=(dy, dx), dims=(0, 1))
            m_sh = torch.roll(m_roi, shifts=(dy, dx), dims=(0, 1))
            c_sh = torch.roll(c_roi, shifts=(dy, dx), dims=(0, 1))
            z_sh = torch.roll(z_roi, shifts=(dy, dx), dims=(0, 1))
            ab_sh = torch.roll(ab_t, shifts=(dy, dx), dims=(0, 1))
            ed_sh = torch.maximum(edge_mag, torch.roll(edge_mag, shifts=(dy, dx), dims=(0, 1)))

            # Zero wrap-around borders
            valid_nb = m_roi * m_sh
            if dy > 0:
                valid_nb[:dy, :] = 0.0
            elif dy < 0:
                valid_nb[dy:, :] = 0.0
            if dx > 0:
                valid_nb[:, :dx] = 0.0
            elif dx < 0:
                valid_nb[:, dx:] = 0.0

            d_ab2 = torch.sum((ab_t - ab_sh) ** 2, dim=-1)
            d_n2 = torch.sum((n_cur - n_sh) ** 2, dim=-1)
            d_z = torch.abs(z_roi - z_sh)

            # High intensity step edge (>0.22) acts as crease barrier on monochrome boxes
            crease_pen = torch.clamp((ed_sh - 0.18) / 0.16, 0.0, 1.0) ** 2
            w_nb = (
                float(w_sp)
                * valid_nb
                * c_sh
                * torch.exp(-d_ab2 / (2.0 * sigma_ab ** 2))
                * torch.exp(-d_n2 / (2.0 * sigma_n ** 2))
                * torch.exp(-(d_z / sigma_z) ** 2)
                * (1.0 - 0.88 * crease_pen)
            )
            acc = acc + w_nb.unsqueeze(-1) * n_sh

        ln = torch.linalg.norm(acc, dim=-1, keepdim=True)
        n_upd = torch.where(ln > 1e-6, acc / torch.clamp(ln, min=1e-6), n_cur)
        # Enforce camera-facing hemisphere: n . (-ray) >= 0.05
        dot_cam = torch.sum(n_upd * (-rays), dim=-1, keepdim=True)
        n_upd = torch.where(dot_cam < 0.0, -n_upd, n_upd)
        n_cur = n_upd * m_roi.unsqueeze(-1)

    out = nrm_init.copy()
    out[y0:y1, x0:x1] = n_cur.detach().cpu().numpy()
    return out


def _estimate_normals_batch(
    indices: List[int],
    color_np: List[np.ndarray],
    z_inits: Dict[int, np.ndarray],
    ir_confs: Dict[int, np.ndarray],
    masks: List[Optional[np.ndarray]],
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    backend: str,
    device: torch.device,
) -> Tuple[Dict[int, np.ndarray], str]:
    """Estimate crisp per-frame normal maps sequentially within VRAM budget, then unload model."""
    normals: Dict[int, np.ndarray] = {}

    # 1. Optional DSINE monocular normal predictor if installed locally
    if backend in ("auto", "dsine"):
        try:
            import dsine  # type: ignore
            predictor = dsine.DSINE.from_pretrained().to(device).eval()
            with torch.inference_mode():
                for idx in indices:
                    rgb = cv2.cvtColor(color_np[idx], cv2.COLOR_BGR2RGB)
                    rgb_t = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).float().to(device) / 255.0
                    pred_n = predictor(rgb_t)[0].permute(1, 2, 0).detach().cpu().numpy().astype(np.float32)
                    # Convert DSINE OpenGL (+X right, +Y up, +Z toward cam) -> OpenCV (+X right, +Y down, +Z forward)
                    pred_n[..., 1] *= -1.0
                    pred_n[..., 2] *= -1.0
                    ln = np.linalg.norm(pred_n, axis=-1, keepdims=True)
                    pred_n = np.where((masks[idx][..., None] > 0) & (ln > 1e-6), pred_n / np.maximum(ln, 1e-6), 0.0)
                    normals[idx] = pred_n.astype(np.float32)
            v2_env.release_vram(predictor)
            return normals, "dsine"
        except Exception:
            if backend == "dsine":
                print("   [Stage 2] DSINE unavailable -> falling back to PromptDA / Chroma-Bilateral.")

    # 2. PromptDA ViT-S RGB-guided smooth surface normal extractor (~0.55 GB VRAM)
    if backend in ("auto", "promptda"):
        try:
            from promptda.promptda import PromptDA
            from promptda_refiner import _build_masked_prompt_depth

            model = PromptDA.from_pretrained(
                "depth-anything/prompt-depth-anything-vits",
                model_kwargs={"encoder": "vits"},
            ).to(device).eval()

            H, W = color_np[indices[0]].shape[:2]
            in_h = (H // 14) * 14
            in_w = ((W + 13) // 14) * 14

            with torch.inference_mode():
                for idx in indices:
                    m_u8 = (masks[idx] > 0).astype(np.uint8)
                    rgb = cv2.cvtColor(color_np[idx], cv2.COLOR_BGR2RGB)
                    prompt_np = _build_masked_prompt_depth(z_inits[idx], m_u8 > 0, dilate_px=4, prompt_hw=(192, 256))
                    rgb_t = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).float().to(device) / 255.0
                    rgb_t = F.interpolate(rgb_t, size=(in_h, in_w), mode="bilinear", align_corners=False)
                    prompt_t = torch.from_numpy(prompt_np).unsqueeze(0).unsqueeze(0).to(device)

                    pred_t = model.predict(rgb_t, prompt_t)
                    pred_t = F.interpolate(pred_t, size=(H, W), mode="bilinear", align_corners=False)
                    pred_m = pred_t.squeeze().detach().cpu().numpy().astype(np.float32)

                    nrm_pda = _normals_from_smooth_depth(pred_m, m_u8, fx, fy, cx, cy, smooth_sigma=1.0)
                    normals[idx] = _diffuse_normals_chroma_bilateral_gpu(
                        nrm_pda, color_np[idx], z_inits[idx], np.ones_like(ir_confs[idx]),
                        m_u8, fx, fy, cx, cy, device, iters=3,
                    )
            v2_env.release_vram(model)
            return normals, "promptda_normals"
        except Exception:
            pass

    # 3. Zero-weight pure-GPU Chroma-Decoupled Joint Bilateral Normal Estimator
    for idx in indices:
        m_u8 = (masks[idx] > 0).astype(np.uint8)
        nrm_raw = _normals_from_smooth_depth(z_inits[idx], m_u8, fx, fy, cx, cy, smooth_sigma=1.8)
        normals[idx] = _diffuse_normals_chroma_bilateral_gpu(
            nrm_raw, color_np[idx], z_inits[idx], ir_confs[idx],
            m_u8, fx, fy, cx, cy, device, iters=8,
        )
    return normals, "chroma_bilateral_gpu"


def _compute_d435_confidence_map(
    bgr: np.ndarray,
    depth_clean_m: np.ndarray,
    normals: np.ndarray,
    mask_u8: np.ndarray,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
) -> np.ndarray:
    """Compute per-pixel D435f IR sensor reliability w_d in [0, 1] (glare, dark-IR & grazing gates)."""
    h, w = depth_clean_m.shape
    fg = mask_u8 > 0
    has_ir = fg & (depth_clean_m > 0.08)
    if not np.any(has_ir):
        return np.zeros((h, w), dtype=np.float32)

    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
    sat, val = hsv[:, :, 1], hsv[:, :, 2]

    # Specular highlight gate (NeRO-inspired)
    glare_deg = np.clip((val - 220.0) / 25.0, 0.0, 1.0) * np.clip((105.0 - sat) / 65.0, 0.0, 1.0)
    w_glare = 1.0 - 0.92 * glare_deg

    # IR-absorbing black material gate
    w_dark = 0.25 + 0.75 * np.clip(val / 40.0, 0.0, 1.0)

    # Grazing viewing angle gate (NeuDonatello-inspired)
    u = np.arange(w, dtype=np.float32)[None, :]
    v = np.arange(h, dtype=np.float32)[:, None]
    rx = (u - np.float32(cx)) / np.float32(fx)
    ry = (v - np.float32(cy)) / np.float32(fy)
    r_len = np.sqrt(rx * rx + ry * ry + 1.0)
    cos_theta = -(normals[:, :, 0] * rx + normals[:, :, 1] * ry + normals[:, :, 2]) / np.maximum(r_len, 1e-6)
    w_ang = np.clip((cos_theta - 0.26) / 0.64, 0.0, 1.0) ** 2

    conf = np.where(has_ir, w_glare * w_dark * w_ang, 0.0).astype(np.float32)
    return conf


@torch.inference_mode()
def _solve_screened_poisson_log_depth_roi(
    depth_clean_m: np.ndarray,
    z_init_m: np.ndarray,
    dist_to_ir: np.ndarray,
    conf_map: np.ndarray,
    normals: np.ndarray,
    mask_u8: np.ndarray,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    device: torch.device,
    data_screening: float = 0.14,
    lambda_normal: float = 1.0,
    pcg_iters: int = 32,
    max_anchor_drift_mm: float = 6.0,
    max_hole_bridge_px: int = 26,
    discontinuity_mm: float = 18.0,
) -> Tuple[np.ndarray, int]:
    """Solve Perspective Screened Poisson integration in log-depth U = ln(Z) on cropped ROI via GPU PCG."""
    ys, xs = np.nonzero(mask_u8 > 0)
    if len(xs) < 25:
        return depth_clean_m.copy(), 0

    h, w = mask_u8.shape
    pad = 4
    y0, y1 = max(0, int(ys.min()) - pad), min(h, int(ys.max()) + pad + 1)
    x0, x1 = max(0, int(xs.min()) - pad), min(w, int(xs.max()) + pad + 1)

    m_np = (mask_u8[y0:y1, x0:x1] > 0)
    # Do not invent geometry across huge unanchored missing regions (> max_hole_bridge_px from real IR)
    solvable_np = m_np & (dist_to_ir[y0:y1, x0:x1] <= float(max_hole_bridge_px))
    if int(np.count_nonzero(solvable_np)) < 25:
        return depth_clean_m.copy(), 0

    M = torch.from_numpy(solvable_np.astype(np.float64)).to(device)
    z0_crop = depth_clean_m[y0:y1, x0:x1]
    zi_crop = np.clip(z_init_m[y0:y1, x0:x1], 0.08, 2.0)
    u0_np = np.log(np.where(z0_crop > 0.08, z0_crop, zi_crop)).astype(np.float64)

    U0 = torch.from_numpy(u0_np).to(device)
    Zi = torch.from_numpy(zi_crop.astype(np.float64)).to(device)
    Wd = torch.from_numpy(conf_map[y0:y1, x0:x1].astype(np.float64)).to(device) * float(data_screening) + 1e-4
    Wd = Wd * M

    n_crop = torch.from_numpy(normals[y0:y1, x0:x1].astype(np.float64)).to(device)
    nx, ny, nz = n_crop[:, :, 0], n_crop[:, :, 1], n_crop[:, :, 2]

    u_tilde = (torch.arange(x0, x1, dtype=torch.float64, device=device)[None, :] - float(cx)) / float(fx)
    v_tilde = (torch.arange(y0, y1, dtype=torch.float64, device=device)[:, None] - float(cy)) / float(fy)

    # Exact perspective log-depth partial derivatives: d(ln Z)/du = -nx / (fx * (nx*u_t + ny*v_t + nz))
    denom = nx * u_tilde + ny * v_tilde + nz
    denom_safe = torch.clamp(denom, max=-0.22)
    gx = torch.where(M > 0.5, -nx / (float(fx) * denom_safe), torch.zeros_like(nx))
    gy = torch.where(M > 0.5, -ny / (float(fy) * denom_safe), torch.zeros_like(ny))

    # Half-way link gradients & crease/self-occlusion stopping weights
    gx_link = 0.5 * (gx[:, :-1] + gx[:, 1:])
    gy_link = 0.5 * (gy[:-1, :] + gy[1:, :])

    sigma_n = 2.0 * math.sin(math.radians(22.0) * 0.5)
    dn_x2 = torch.sum((n_crop[:, 1:, :] - n_crop[:, :-1, :]) ** 2, dim=-1)
    dn_y2 = torch.sum((n_crop[1:, :, :] - n_crop[:-1, :, :]) ** 2, dim=-1)

    # Disconnect across internal self-occlusion cliffs (e.g. mug handle overlapping mug body)
    cliff_x = torch.where(torch.abs(Zi[:, 1:] - Zi[:, :-1]) > 0.014, 0.02, 1.0)
    cliff_y = torch.where(torch.abs(Zi[1:, :] - Zi[:-1, :]) > 0.014, 0.02, 1.0)

    wx = float(lambda_normal) * (M[:, :-1] * M[:, 1:]) * torch.exp(-dn_x2 / (2.0 * sigma_n ** 2)) * cliff_x
    wy = float(lambda_normal) * (M[:-1, :] * M[1:, :]) * torch.exp(-dn_y2 / (2.0 * sigma_n ** 2)) * cliff_y

    def _apply_A(U: torch.Tensor) -> torch.Tensor:
        out = Wd * U
        dx = U[:, 1:] - U[:, :-1]
        dy = U[1:, :] - U[:-1, :]
        out[:, :-1] = out[:, :-1] - wx * dx
        out[:, 1:] = out[:, 1:] + wx * dx
        out[:-1, :] = out[:-1, :] - wy * dy
        out[1:, :] = out[1:, :] + wy * dy
        return out

    # Build RHS b = Wd * U0 + div(w * g)
    b = Wd * U0
    b[:, :-1] = b[:, :-1] - wx * gx_link
    b[:, 1:] = b[:, 1:] + wx * gx_link
    b[:-1, :] = b[:-1, :] - wy * gy_link
    b[1:, :] = b[1:, :] + wy * gy_link

    # Jacobi diagonal preconditioner
    diag = Wd.clone()
    diag[:, :-1] = diag[:, :-1] + wx
    diag[:, 1:] = diag[:, 1:] + wx
    diag[:-1, :] = diag[:-1, :] + wy
    diag[1:, :] = diag[1:, :] + wy
    inv_diag = torch.where(M > 0.5, 1.0 / torch.clamp(diag, min=1e-8), torch.zeros_like(diag))

    # Preconditioned Conjugate Gradient initialized at U0
    U = U0 * M
    r = (b - _apply_A(U)) * M
    z_pcg = inv_diag * r
    p = z_pcg.clone()
    rz_old = torch.sum(r * z_pcg)

    if float(rz_old.item()) > 1e-16:
        for _ in range(pcg_iters):
            Ap = _apply_A(p) * M
            pAp = torch.sum(p * Ap)
            if float(pAp.item()) <= 1e-18:
                break
            alpha = rz_old / pAp
            U = U + alpha * p
            r = r - alpha * Ap
            z_pcg = inv_diag * r
            rz_new = torch.sum(r * z_pcg)
            if float(rz_new.item()) < 1e-14:
                break
            p = z_pcg + (rz_new / rz_old) * p
            rz_old = rz_new

    z_sol = np.exp(U.detach().cpu().numpy()).astype(np.float32)

    # Guard metric scale on high-confidence IR anchors within +-max_anchor_drift_mm
    max_drift_m = float(max_anchor_drift_mm) / 1000.0
    strong_ir = solvable_np & (z0_crop > 0.08) & (conf_map[y0:y1, x0:x1] >= 0.35)
    if np.any(strong_ir):
        z_sol[strong_ir] = z0_crop[strong_ir] + np.clip(
            z_sol[strong_ir] - z0_crop[strong_ir], -max_drift_m, max_drift_m
        )

    out_full = np.zeros_like(depth_clean_m, dtype=np.float32)
    roi_out = np.where(solvable_np, z_sol, 0.0).astype(np.float32)

    # Strip boundary flying pixels if any remain > discontinuity_mm
    if discontinuity_mm > 0.0:
        disc_m = float(discontinuity_mm) / 1000.0
        k3 = np.ones((3, 3), np.uint8)
        d_min = cv2.erode(np.where(roi_out > 0.0, roi_out, 1e6).astype(np.float32), k3)
        d_max = cv2.dilate(roi_out, k3)
        roi_out[(roi_out > 0.0) & ((d_max - d_min) > disc_m)] = 0.0

    holes_bridged = int(np.count_nonzero((roi_out > 0.08) & (z0_crop <= 0.05)))
    out_full[y0:y1, x0:x1] = roi_out
    return out_full, holes_bridged


def integrate_multiview_depth_normals(
    color_np: List[np.ndarray],
    depth_np: List[np.ndarray],
    masks: List[Optional[np.ndarray]],
    K: np.ndarray,
    depth_scale: float = 1000.0,
    valid_indices: Optional[List[int]] = None,
    normal_backend: str = "auto",
    lambda_normal: float = 1.0,
    pcg_iters: int = 32,
    max_anchor_drift_mm: float = 6.0,
    max_hole_bridge_px: int = 26,
    discontinuity_mm: float = 18.0,
    device: Optional[torch.device] = None,
) -> Tuple[List[np.ndarray], Dict[int, np.ndarray], Dict[int, np.ndarray], dict]:
    """Run Stage 2 Uncertainty-Weighted Screened Poisson Depth-Normal Integration across keyframes."""
    t0 = time.perf_counter()
    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    fx, fy = float(K[0, 0]), float(K[1, 1])
    cx, cy = float(K[0, 2]), float(K[1, 2])

    target_ids = (
        [i for i in valid_indices if 0 <= i < len(depth_np) and masks[i] is not None]
        if valid_indices is not None
        else [i for i, m in enumerate(masks) if m is not None]
    )

    out_depths = [d.copy() for d in depth_np]
    if not target_ids:
        return out_depths, {}, {}, {"ok": False, "reason": "no_valid_masked_frames"}

    clean_m_dict: Dict[int, np.ndarray] = {}
    z_init_dict: Dict[int, np.ndarray] = {}
    dist_ir_dict: Dict[int, np.ndarray] = {}
    raw_ir_conf: Dict[int, np.ndarray] = {}

    for idx in target_ids:
        m_u8 = (masks[idx] > 0).astype(np.uint8)
        raw_m = depth_np[idx].astype(np.float32) / float(depth_scale)
        clean_m = _remove_flying_depth_pixels(raw_m)
        clean_m[m_u8 == 0] = 0.0
        z_init, dist_ir = _harmonic_init_depth_in_mask(clean_m, m_u8)

        clean_m_dict[idx] = clean_m
        z_init_dict[idx] = z_init
        dist_ir_dict[idx] = dist_ir
        raw_ir_conf[idx] = np.where((m_u8 > 0) & (clean_m > 0.08), 1.0, 0.08).astype(np.float32)

    normals_map, used_backend = _estimate_normals_batch(
        target_ids, color_np, z_init_dict, raw_ir_conf, masks, fx, fy, cx, cy, normal_backend, dev
    )

    conf_maps: Dict[int, np.ndarray] = {}
    total_bridged_px = 0
    mean_deltas_mm: List[float] = []

    for idx in target_ids:
        m_u8 = (masks[idx] > 0).astype(np.uint8)
        conf_i = _compute_d435_confidence_map(
            color_np[idx], clean_m_dict[idx], normals_map[idx], m_u8, fx, fy, cx, cy
        )
        conf_maps[idx] = conf_i

        z_refined_m, n_bridged = _solve_screened_poisson_log_depth_roi(
            depth_clean_m=clean_m_dict[idx],
            z_init_m=z_init_dict[idx],
            dist_to_ir=dist_ir_dict[idx],
            conf_map=conf_i,
            normals=normals_map[idx],
            mask_u8=m_u8,
            fx=fx, fy=fy, cx=cx, cy=cy,
            device=dev,
            lambda_normal=lambda_normal,
            pcg_iters=pcg_iters,
            max_anchor_drift_mm=max_anchor_drift_mm,
            max_hole_bridge_px=max_hole_bridge_px,
            discontinuity_mm=discontinuity_mm,
        )
        total_bridged_px += n_bridged

        both_ok = (clean_m_dict[idx] > 0.08) & (z_refined_m > 0.08)
        if np.any(both_ok):
            mean_deltas_mm.append(float(np.mean(np.abs(z_refined_m[both_ok] - clean_m_dict[idx][both_ok]))) * 1000.0)

        # Recompute final surface normals consistent with integrated depth
        normals_map[idx] = _normals_from_smooth_depth(z_refined_m, m_u8, fx, fy, cx, cy, smooth_sigma=0.8)

        orig_dt = depth_np[idx].dtype
        scaled = z_refined_m * float(depth_scale)
        if orig_dt == np.uint16:
            out_depths[idx] = np.clip(np.rint(scaled), 0, 65535).astype(np.uint16)
        else:
            out_depths[idx] = scaled.astype(orig_dt)

    v2_env.release_vram()
    elapsed = time.perf_counter() - t0
    diag = {
        "ok": True,
        "normal_backend": used_backend,
        "frames_integrated": len(target_ids),
        "ir_holes_bridged_px": total_bridged_px,
        "mean_ripple_correction_mm": round(float(np.mean(mean_deltas_mm)), 3) if mean_deltas_mm else 0.0,
        "elapsed_sec": round(elapsed, 3),
    }
    print(
        f"   [Stage 2] Screened Poisson Depth-Normal ({used_backend}) on {len(target_ids)} views "
        f"in {elapsed:.2f}s | ripple_corr={diag['mean_ripple_correction_mm']:.2f}mm | "
        f"IR_bridged={total_bridged_px:,}px"
    )
    return out_depths, normals_map, conf_maps, diag
