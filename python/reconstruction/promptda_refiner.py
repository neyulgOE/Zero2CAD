# -*- coding: utf-8 -*-
"""Clamped-Only PromptDA Depth Refiner for RealSense D435f.

Applies PromptDA (vits) with strict residual clamping [-5mm, +5mm] ONLY on pixels
with valid real IR measurements (depth_raw > 0 inside the SAM2 mask). Pixels with
depth_raw == 0 stay 0.0 so the network never hallucinates geometry on dark/edge regions.
"""

import v2_env  # noqa: F401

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


def _build_masked_prompt_depth(
    depth_m: np.ndarray,
    mask_bool: np.ndarray,
    dilate_px: int = 4,
    prompt_hw: Tuple[int, int] = (192, 256),
) -> np.ndarray:
    """Downsample valid foreground depth to (192, 256) without background leakage, then NN-fill zeros."""
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * dilate_px + 1, 2 * dilate_px + 1))
    mask_dil = cv2.dilate(mask_bool.astype(np.uint8), k) > 0
    valid = (depth_m > 0.05) & (depth_m < 3.0) & mask_dil

    fg_depth = np.where(valid, depth_m, 0.0).astype(np.float32)
    fg_weight = valid.astype(np.float32)

    ph, pw = prompt_hw
    num = cv2.resize(fg_depth, (pw, ph), interpolation=cv2.INTER_AREA)
    den = cv2.resize(fg_weight, (pw, ph), interpolation=cv2.INTER_AREA)

    prompt = np.zeros((ph, pw), dtype=np.float32)
    good = den > 1e-4
    if not np.any(good):
        return np.full((ph, pw), 0.5, dtype=np.float32)
    prompt[good] = num[good] / den[good]

    zero_mask = (~good).astype(np.uint8)
    if np.any(zero_mask):
        _, labels = cv2.distanceTransformWithLabels(
            zero_mask, cv2.DIST_L2, 3, labelType=cv2.DIST_LABEL_PIXEL
        )
        ys, xs = np.where(good)
        flat_valid = prompt[ys, xs]
        filled = prompt.copy()
        fill_idx = np.clip(labels[~good] - 1, 0, len(flat_valid) - 1)
        filled[~good] = flat_valid[fill_idx]
        prompt = filled

    return prompt


def refine_depths_promptda_clamped(
    fuse_indices: List[int],
    color_np: List[np.ndarray],
    depth_np: List[np.ndarray],
    masks: List[Optional[np.ndarray]],
    depth_scale: float = 1000.0,
    clamp_mm: float = 5.0,
    discontinuity_mm: float = 18.0,
) -> Tuple[Optional[Dict[int, np.ndarray]], Dict[str, object]]:
    """Run Clamped-Only PromptDA (vits) on selected keyframes.

    Returns:
        (refined_depth_u16_by_idx, diagnostics)
        Returns (None, diag) if PromptDA is unavailable so caller can fallback cleanly.
    """
    t0 = time.perf_counter()
    try:
        from promptda.promptda import PromptDA
    except Exception as exc:
        return None, {"ok": False, "reason": f"promptda_unavailable: {exc}"}

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = PromptDA.from_pretrained(
        "depth-anything/prompt-depth-anything-vits",
        model_kwargs={"encoder": "vits"},
    ).to(device).eval()

    H, W = color_np[fuse_indices[0]].shape[:2]
    in_h = (H // 14) * 14
    in_w = ((W + 13) // 14) * 14
    clamp_m = clamp_mm / 1000.0
    disc_m = discontinuity_mm / 1000.0
    k3 = np.ones((3, 3), np.uint8)

    refined: Dict[int, np.ndarray] = {}
    with torch.no_grad():
        for step_i, idx in enumerate(fuse_indices):
            m = masks[idx]
            if m is None:
                continue
            mask_bool = m.astype(bool)
            rgb = cv2.cvtColor(color_np[idx], cv2.COLOR_BGR2RGB)
            depth_raw_m = depth_np[idx].astype(np.float32) / float(depth_scale)

            prompt_np = _build_masked_prompt_depth(depth_raw_m, mask_bool, dilate_px=4, prompt_hw=(192, 256))
            rgb_t = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).float().to(device) / 255.0
            rgb_t = F.interpolate(rgb_t, size=(in_h, in_w), mode="bilinear", align_corners=False)
            prompt_t = torch.from_numpy(prompt_np).unsqueeze(0).unsqueeze(0).to(device)

            pred_t = model.predict(rgb_t, prompt_t)
            pred_t = F.interpolate(pred_t, size=(H, W), mode="bilinear", align_corners=False)
            pred_m = pred_t.squeeze().detach().cpu().numpy().astype(np.float32)

            # Residual clamping ONLY on real IR pixels inside mask; depth_raw==0 stays 0.0
            has_ir = mask_bool & (depth_raw_m > 0.05) & (depth_raw_m < 3.0)
            delta_z = np.clip(pred_m - depth_raw_m, -clamp_m, clamp_m)
            clean_m = np.where(has_ir, depth_raw_m + delta_z, 0.0).astype(np.float32)

            # Universal edge discontinuity filter (> 18mm jump removes flying edge pixels)
            if disc_m > 0.0:
                d_for_min = np.where(clean_m > 0.0, clean_m, 1e6).astype(np.float32)
                local_min = cv2.erode(d_for_min, k3)
                local_max = cv2.dilate(clean_m, k3)
                flying = (clean_m > 0.0) & ((local_max - local_min) > disc_m)
                clean_m[flying] = 0.0

            refined[idx] = np.clip(np.rint(clean_m * float(depth_scale)), 0, 65535).astype(np.uint16)

    v2_env.release_vram(model)
    elapsed = time.perf_counter() - t0
    print(f"   [PromptDA-Clamped] Refined {len(refined)}/{len(fuse_indices)} keyframes in {elapsed:.1f}s (clamp=±{clamp_mm}mm)")
    return refined, {"ok": True, "refined_frames": len(refined), "elapsed_sec": round(elapsed, 2)}
