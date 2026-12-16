#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Convert ONNX Model to Rockchip RKNN Format for Orange Pi 5B (RK3588S / RK3588).
"""
import argparse
import os
import sys

PY_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
ROOT_DIR = os.path.abspath(os.path.join(PY_DIR, ".."))


def parse_args():
    parser = argparse.ArgumentParser(description="Convert ONNX to RKNN for Orange Pi 5B")
    parser.add_argument("--cad-name", type=str, default="", help="CAD model name")
    parser.add_argument("--onnx", type=str, default="", help="Path to ONNX model")
    parser.add_argument("--target", type=str, default="rk3588", help="Target platform (rk3588 / rk3568 / rk3566)")
    parser.add_argument("--quantize", "--dtype", dest="quantize", choices=["fp16", "int8"], default="fp16")
    parser.add_argument("--output", type=str, default="", help="Output RKNN file")
    return parser.parse_args()


def main():
    args = parse_args()
    z2c_subfolder = os.path.join(ROOT_DIR, "output", "cad2pose", "rknn_embedded", args.cad_name) if args.cad_name else ""
    z2c_onnx = os.path.join(ROOT_DIR, "output", "cad2pose", "onnx_models", f"{args.cad_name}.onnx") if args.cad_name else ""
    leg_subfolder = os.path.join(ROOT_DIR, "deploy_orange_pi_5b", args.cad_name) if args.cad_name else ""
    if not args.onnx:
        for cand in (
            os.path.join(z2c_subfolder, "model_obs_backbone.onnx"),
            os.path.join(z2c_subfolder, "model_obs_npu.onnx"),
            z2c_onnx,
            os.path.join(leg_subfolder, "model_obs_backbone.onnx"),
            os.path.join(leg_subfolder, "model_obs_npu.onnx"),
            os.path.join(ROOT_DIR, "models", f"{args.cad_name}.onnx"),
        ):
            if cand and os.path.isfile(cand):
                args.onnx = cand
                break
    if not args.output:
        if z2c_subfolder and (os.path.isdir(z2c_subfolder) or os.path.isfile(z2c_onnx)):
            out_dir = z2c_subfolder
        elif leg_subfolder:
            out_dir = leg_subfolder
        else:
            out_dir = os.path.join(ROOT_DIR, "output", "cad2pose", "rknn_embedded")
        os.makedirs(out_dir, exist_ok=True)
        args.output = os.path.join(out_dir, f"model_obs_{args.target}.rknn")

    print("============================================================", flush=True)
    print(" CONVERTING MODEL TO RKNN FOR ORANGE PI 5B", flush=True)
    print(f" CAD Model:       {args.cad_name}", flush=True)
    print(f" Source ONNX:     {args.onnx}", flush=True)
    print(f" Target Platform: {args.target} | DType: {args.quantize.upper()}", flush=True)
    print(f" Output RKNN:     {args.output}", flush=True)
    print("============================================================", flush=True)

    if not os.path.isfile(args.onnx):
        raise FileNotFoundError(f"Không tìm thấy tệp ONNX: {args.onnx}")

    try:
        from rknn.api import RKNN
    except ImportError:
        print("[ERROR] Chưa cài rknn-toolkit2 trong môi trường Python hiện tại.", flush=True)
        sys.exit(1)

    rknn = RKNN(verbose=False)
    rknn.config(target_platform=args.target, optimization_level=3)
    if rknn.load_onnx(model=args.onnx) != 0:
        sys.exit(2)
    if rknn.build(do_quantization=(args.quantize == "int8"), dataset=None) != 0:
        sys.exit(3)
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    if rknn.export_rknn(args.output) != 0:
        sys.exit(4)

    mb = os.path.getsize(args.output) / (1024 * 1024)
    print(f"[RKNN OK] Xuất thành công: {args.output} ({mb:.2f} MB)", flush=True)


if __name__ == "__main__":
    main()
