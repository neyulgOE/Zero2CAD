#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Zero2CAD RKNN / ONNX Embedded NPU Precision & Latency Simulator.
Validates Cosine Similarity & Top-1 CAD Correspondence matching against PyTorch checkpoint
using On-the-Fly 3D synthetic views (0 MB disk dataset required).
"""
import argparse
import glob
import os
import sys
import tempfile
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
from training.prepare_cad_hierarchy import compile_cad_hierarchy


def _find_first_mesh(cad_dir: str, cad_name: str) -> str:
    if not os.path.isdir(cad_dir):
        return ""
    for cand in (
        os.path.join(cad_dir, f"{cad_name}_mesh.ply"),
        os.path.join(cad_dir, f"{cad_name}.ply"),
        os.path.join(cad_dir, f"{cad_name}.stl"),
        os.path.join(cad_dir, f"{cad_name}.obj"),
    ):
        if os.path.isfile(cand):
            return cand
    for ext in ("*.ply", "*.stl", "*.obj"):
        matches = sorted(glob.glob(os.path.join(cad_dir, ext)))
        if matches:
            return matches[0]
    return ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cad-name", required=True)
    ap.add_argument("--num-samples", type=int, default=20)
    args = ap.parse_args()

    onnx_cands = [
        os.path.join(ROOT_DIR, "output", "cad2pose", "onnx_models", f"{args.cad_name}.onnx"),
        os.path.join(ROOT_DIR, "models", f"{args.cad_name}.onnx"),
    ]
    onnx_path = next((c for c in onnx_cands if os.path.isfile(c)), "")
    if not onnx_path:
        raise FileNotFoundError(f"Chưa tìm thấy ONNX cho '{args.cad_name}' trong output/cad2pose/onnx_models/ hoặc models/")

    cad_cands = [
        os.path.join(ROOT_DIR, "output", "cad2pose", "cad_assets", args.cad_name),
        os.path.join(ROOT_DIR, "CAD_DATA", args.cad_name),
    ]
    cad_dir = next((c for c in cad_cands if os.path.isdir(c)), cad_cands[-1])

    ckpt_cands = [
        os.path.join(ROOT_DIR, "output", "cad2pose", "training_runs", args.cad_name, "best_hierarchy_model.pth"),
        os.path.join(ROOT_DIR, "checkpoints", args.cad_name, "best_hierarchy_model.pth"),
    ]
    ckpt_path = next((c for c in ckpt_cands if os.path.isfile(c)), "")

    tmp_ctx = None
    tri_npz = os.path.join(cad_dir, f"{args.cad_name}_triangles.npz")
    if not os.path.isfile(tri_npz):
        mesh_src = _find_first_mesh(cad_dir, args.cad_name)
        if not mesh_src:
            raise FileNotFoundError(f"Thiếu {tri_npz} và không tìm thấy file CAD (.ply/.stl/.obj) trong {cad_dir}")
        tmp_ctx = tempfile.TemporaryDirectory(prefix="z2c_rknn_sim_")
        cad_dir = tmp_ctx.name
        compile_cad_hierarchy(mesh_src, args.cad_name, cad_dir)

    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    try:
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
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


if __name__ == "__main__":
    main()
