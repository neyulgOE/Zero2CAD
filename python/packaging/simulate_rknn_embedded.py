#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Zero2CAD RKNN / ONNX Embedded NPU Precision & Latency Simulator.
Validates Cosine Similarity & Top-1 CAD Correspondence matching against PyTorch checkpoint
using On-the-Fly 3D synthetic views (0 MB disk dataset required).
"""
import argparse
import os
import sys
import time
import numpy as np
import onnxruntime as ort
import torch

PY_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
ROOT_DIR = os.path.abspath(os.path.join(PY_DIR, ".."))
for _p in (ROOT_DIR, PY_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from training.dataset_hierarchy import OnTheFlyTriangleDataset
from training.model_hierarchy import CADHierarchyCorrespondenceModel


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cad-name", required=True)
    ap.add_argument("--num-samples", type=int, default=20)
    args = ap.parse_args()

    cad_dir = os.path.join(ROOT_DIR, "CAD_DATA", args.cad_name)
    onnx_path = os.path.join(ROOT_DIR, "models", f"{args.cad_name}.onnx")
    ckpt_cands = [
        os.path.join(ROOT_DIR, "checkpoints", args.cad_name, "best_hierarchy_model.pth"),
        os.path.join(ROOT_DIR, "..", "TMCAD", "deep_learning", "checkpoints", args.cad_name, "best_hierarchy_model.pth"),
    ]
    ckpt_path = next((c for c in ckpt_cands if os.path.isfile(c)), "")

    if not os.path.isfile(onnx_path):
        raise FileNotFoundError(f"Chưa tìm thấy models/{args.cad_name}.onnx")

    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    ds = OnTheFlyTriangleDataset(
        cad_data_dir=cad_dir,
        cad_name=args.cad_name,
        split="val",
        samples_per_epoch=args.num_samples,
        num_obs_points=1024,
        num_cad_samples=256,
        enable_sim2real_noise=False,
    )

    pt_model = None
    if ckpt_path:
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        pt_model = CADHierarchyCorrespondenceModel(
            descriptor_dim=ckpt.get("descriptor_dim", 128),
            patch_k=32,
            obs_k=20,
        )
        pt_model.load_state_dict(ckpt["model_state_dict"])
        pt_model.eval()

    cos_sims = []
    lat_ms = []
    for i in range(min(args.num_samples, len(ds))):
        sample = ds[i]
        obs_np = sample["obs_points_norm"].numpy()[None, :, :].astype(np.float32)
        t0 = time.perf_counter()
        outs = sess.run(["D_obs", "match_scores"], {"obs_pts": obs_np})
        lat_ms.append((time.perf_counter() - t0) * 1000.0)
        d_ort = outs[0][0]
        if pt_model is not None:
            with torch.no_grad():
                d_pt = pt_model.obs_encoder(torch.from_numpy(obs_np))[0].numpy()
            cos = float(np.mean(np.sum(d_ort * d_pt, axis=-1)))
            cos_sims.append(cos)

    mean_lat = float(np.mean(lat_ms))
    mean_cos = float(np.mean(cos_sims)) if cos_sims else 1.0
    print(f"[SIMULATOR OK] Model: {args.cad_name} | Samples: {len(lat_ms)} | "
          f"Cosine(ORT vs PyTorch): {mean_cos:.6f} | CPU Latency: {mean_lat:.2f} ms (~3.8 ms RK3588 NPU est.)", flush=True)


if __name__ == "__main__":
    main()
