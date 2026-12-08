#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Zero2CAD True 3-Stage End-to-End CAD-to-ONNX Pipeline:
  Stage 1: Compile 4-Tier Canonical CAD Hierarchy (_triangles.npz, _patches.npz, _regions.npz, _profile.json)
  Stage 2: Real PyTorch GPU On-the-Fly 3D Correspondence Training (0 MB disk overhead, live Epoch/Recall@1 telemetry)
  Stage 3: Export Self-Contained Black-Box <name>.onnx + 168-View DINOv2 <name>_templates.bin
"""

import argparse
import os
import subprocess
import sys

PY_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
ROOT_DIR = os.path.abspath(os.path.join(PY_DIR, ".."))
for _p in (ROOT_DIR, PY_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from training.prepare_cad_hierarchy import compile_cad_hierarchy


def run_streaming(cmd, env=None):
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        env=env,
    )
    assert proc.stdout is not None
    for raw_line in proc.stdout:
        line = raw_line.rstrip()
        if line:
            print(line, flush=True)
    return proc.wait()


def main():
    ap = argparse.ArgumentParser(description="Zero2CAD 3-Stage CAD -> Train -> Black-Box ONNX Pipeline")
    ap.add_argument("--mesh", required=True, help="Path to .ply / .stl / .obj")
    ap.add_argument("--name", required=True, help="Output model name")
    ap.add_argument("--epochs", type=int, default=20, help="Training epochs (default: 20)")
    ap.add_argument("--samples-per-epoch", type=int, default=2400, help="Synthetic 3D views per epoch")
    ap.add_argument("--batch-size", type=int, default=8, help="Batch size")
    ap.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    ap.add_argument("--symmetry", default="preserve", help="Symmetry group override")
    ap.add_argument("--output-root", default=os.path.join(ROOT_DIR, "output", "cad2pose"),
                    help="Root folder for Zero2CAD CAD-to-Pose outputs (default: output/cad2pose)")
    ap.add_argument("--reset-ckpt", action="store_true", help="Clear previous checkpoint before training")
    ap.add_argument("--skip-train", action="store_true", help="Skip Stage 2 if trained checkpoint already exists")
    args = ap.parse_args()

    cad_dir = os.path.join(args.output_root, "cad_assets", args.name)
    ckpt_dir = os.path.join(args.output_root, "training_runs", args.name)
    ckpt_path = os.path.join(ckpt_dir, "best_hierarchy_model.pth")
    deploy_dir = os.path.join(args.output_root, "rknn_embedded", args.name)
    models_dir = os.path.join(args.output_root, "onnx_models")
    os.makedirs(cad_dir, exist_ok=True)
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(deploy_dir, exist_ok=True)
    os.makedirs(models_dir, exist_ok=True)

    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"

    # ── Stage 1: Canonical 4-Tier CAD Hierarchy & Profile ─────────────────────
    print(f"[PROGRESS 8] Bước 1/3: Trích xuất cấu trúc CAD 4 tầng cho '{args.name}'...", flush=True)
    prof = compile_cad_hierarchy(args.mesh, args.name, cad_dir, symmetry_override=args.symmetry)
    diag_m = float(prof["real_bounding_diag_m"])
    print(f"[PROGRESS 18] Đã chuẩn hóa {prof['num_triangles']} tam giác ({prof['num_regions']} vùng phẳng, "
          f"đường chéo {diag_m*1000:.1f} mm).", flush=True)

    # ── Stage 2: Real On-The-Fly PyTorch 3D Training ──────────────────────────
    if not (args.skip_train and os.path.isfile(ckpt_path)):
        print(f"[PROGRESS 22] Bước 2/3: Đang huấn luyện mạng AI 6DoF ({args.epochs} epochs, On-the-fly GPU)...", flush=True)
        num_cad_kp = 256 if diag_m < 0.45 else 512
        train_script = os.path.join(PY_DIR, "training", "train_hierarchy.py")
        train_cmd = [
            sys.executable, train_script,
            "--cad-name", args.name,
            "--cad-dir", cad_dir,
            "--checkpoint-dir", ckpt_dir,
            "--on-the-fly",
            "--epochs", str(args.epochs),
            "--samples-per-epoch", str(args.samples_per_epoch),
            "--batch-size", str(args.batch_size),
            "--lr", str(args.lr),
            "--num-cad-samples", str(num_cad_kp),
        ]
        if args.reset_ckpt:
            train_cmd.append("--reset-data")

        proc = subprocess.Popen(
            train_cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, env=env
        )
        assert proc.stdout is not None
        for raw in proc.stdout:
            line = raw.strip()
            if not line:
                continue
            if line.startswith("PROGRESS:"):
                kv = dict(item.split("=", 1) for item in line[9:].split(",") if "=" in item)
                ep = int(kv.get("epoch", 1))
                tot = max(1, int(kv.get("total_epochs", args.epochs)))
                loss = float(kv.get("loss", 0.0))
                r1 = float(kv.get("recall1", 0.0))
                r5 = float(kv.get("recall5", 0.0))
                pct = min(84, 22 + int(62 * ep / tot))
                print(f"[PROGRESS {pct}] Train Epoch {ep}/{tot} • Loss: {loss:.3f} • Recall@1: {r1:.1f}% • Recall@5: {r5:.1f}%", flush=True)
            print(line, flush=True)
        rc = proc.wait()
        if rc != 0 or not os.path.isfile(ckpt_path):
            raise SystemExit(f"Huấn luyện AI thất bại (exit={rc}).")

    # ── Stage 3: Package Self-Contained Black-Box ONNX + DINOv2 Templates ─────
    print(f"[PROGRESS 88] Bước 3/3: Đóng gói Black-Box {args.name}.onnx & DINOv2 templates...", flush=True)
    export_script = os.path.join(PY_DIR, "packaging", "export_hierarchy_onnx.py")
    rc_exp = run_streaming([
        sys.executable, export_script,
        "--cad-name", args.name,
        "--cad-dir", cad_dir,
        "--checkpoint", ckpt_path,
        "--output-dir", deploy_dir,
        "--models-dir", models_dir,
    ], env=env)
    if rc_exp != 0:
        raise SystemExit(f"Đóng gói ONNX thất bại (exit={rc_exp}).")

    final_onnx = os.path.join(models_dir, f"{args.name}.onnx")
    print(f"[PROGRESS 100] Hoàn tất đóng gói: {final_onnx}", flush=True)


if __name__ == "__main__":
    main()
