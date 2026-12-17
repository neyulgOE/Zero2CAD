#!/usr/bin/env python3
"""Run smart_multiview_builder on every benchmark session and score it against ground truth.

Scores per session (whatever ground truth is available):
  * vs CAD            : Chamfer / F-score / aligned extents (tools/eval_recon_vs_cad.py)
  * vs measured dims  : sorted minimal-OBB extents vs caliper extents (abs error, mm)
  * vs reference mesh : Chamfer to the previous known-good mesh (regression signal only)

Usage:
  python tools/run_recon_benchmark.py --tag v2_main [--pipeline-version v2] [--only hokori_mug]
  python tools/run_recon_benchmark.py --tag v2_main --compare v2_baseline   # regression gate
"""

import argparse
import importlib.util
import json
import os
import re
import subprocess
import sys
import time
from typing import List, Optional

import numpy as np
import open3d as o3d

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
_spec = importlib.util.spec_from_file_location("eval_recon_vs_cad", os.path.join(ROOT, "tools", "eval_recon_vs_cad.py"))
ev = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ev)

# Same arguments the Studio passes (src/studio/Zero2CADMainWindow.cpp)
STUDIO_ARGS = ["--voxel", "0.0018", "--max-keyframes", "24"]

# Regression gate (see recon_recovery_plan.md)
MAX_CHAMFER_REGRESSION_MM = 0.2
MAX_EXTENT_REGRESSION_MM = 1.0


def _abs(p):
    return p if (p is None or os.path.isabs(p)) else os.path.join(ROOT, p)


def _min_obb_extent_mm(path: str):
    m = o3d.io.read_triangle_mesh(path)
    v = np.asarray(m.vertices, dtype=np.float64)
    if len(v) == 0:
        return None
    if float(np.linalg.norm(v.max(0) - v.min(0))) > 5.0:
        v = v * 0.001
    pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(v))
    try:
        ext = pc.get_minimal_oriented_bounding_box().extent
    except Exception:
        ext = pc.get_oriented_bounding_box().extent
    return sorted((np.asarray(ext) * 1000.0).tolist())


def run_session(sess: dict, out_dir: str, pipeline_version: str, python_exe: str):
    out_ply = os.path.join(out_dir, f"{sess['name']}.ply")
    report_json = os.path.join(out_dir, f"{sess['name']}_report.json")
    for stale in (out_ply, report_json):
        if os.path.exists(stale):
            os.remove(stale)
    log_path = os.path.join(out_dir, f"{sess['name']}.log")
    cmd = [python_exe, os.path.join(ROOT, "python", "reconstruction", "smart_multiview_builder.py"),
           _abs(sess["session_dir"]), "--output", out_ply, "--report", report_json,
           "--pipeline-version", pipeline_version] + STUDIO_ARGS
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    elapsed = time.perf_counter() - t0
    with open(log_path, "w", encoding="utf-8") as f:
        f.write(proc.stdout)
    mode = None
    for line in proc.stdout.splitlines():
        m = re.search(r"\[SmartBuilder[^\]]*\]\s*(?:✅\s*)?(.+?) in [\d.]+s", line)
        if m:
            mode = m.group(1).strip()
    return out_ply, elapsed, proc.returncode, mode


def score(sess: dict, out_ply: str):
    res = {}
    if not os.path.exists(out_ply):
        return {"error": "no output mesh"}
    m = o3d.io.read_triangle_mesh(out_ply)
    if len(m.triangles) == 0 or len(m.vertices) == 0:
        return {"error": "empty output mesh"}
    res["triangles"] = len(m.triangles)
    res["watertight"] = bool(m.is_watertight())
    obb_ext = _min_obb_extent_mm(out_ply)
    if not obb_ext:
        return {"error": "unable to compute mesh OBB extents"}
    res["min_obb_extent_mm"] = [round(x, 1) for x in obb_ext]

    rep_path = out_ply[:-4] + "_report.json" if out_ply.endswith(".ply") else out_ply + "_report.json"
    if os.path.isfile(rep_path):
        try:
            with open(rep_path, "r", encoding="utf-8") as rf:
                rep = json.load(rf)
            for k in (
                "quality_status",
                "quality_reasons",
                "completion_basis",
                "registration_ratio",
                "passes_merged",
                "median_view_residual_mm",
                "p90_view_residual_mm",
                "max_view_residual_mm",
                "mesh_observed_coverage",
                "observed_surface_ratio",
                "multi_view_observed_surface_ratio",
                "unoccluded_visible_surface_ratio",
                "inferred_surface_ratio",
                "free_space_violation_ratio",
            ):
                if k in rep:
                    res[k] = rep[k]
        except Exception:
            pass

    if sess.get("cad"):
        cad_pts, _ = ev.load_points(_abs(sess["cad"]), sess.get("cad_unit", "mm"))
        r = ev.evaluate(out_ply, cad_pts, "auto")
        res["cad"] = {k: r[k] for k in ("chamfer_mm", "accuracy_mean_mm(rec->cad)", "completeness_mean_mm(cad->rec)",
                                        "fscore@2mm", "fscore@5mm", "aligned_extent_mm")}
        res["cad"]["exact"] = bool(sess.get("cad_exact", False))

    meas = sess.get("measured_extent_mm")
    if meas and res.get("cad", {}).get("exact") and res["cad"].get("aligned_extent_mm"):
        # CAD-aligned extents are far more stable than a minimal OBB (which flips on near-isotropic shapes)
        err = np.abs(np.asarray(res["cad"]["aligned_extent_mm"]) - np.asarray(np.ptp(ev.load_points(_abs(sess["cad"]), sess.get("cad_unit", "mm"))[0], axis=0) * 1000.0))
        res["extent_err_mm"] = [round(float(x), 1) for x in err]
        res["extent_err_max_mm"] = round(float(err.max()), 1)
    elif meas and res["min_obb_extent_mm"]:
        err = np.abs(np.asarray(res["min_obb_extent_mm"]) - np.asarray(sorted(meas)))
        res["extent_err_mm"] = [round(float(x), 1) for x in err]
        res["extent_err_max_mm"] = round(float(err.max()), 1)

    ref = _abs(sess.get("reference_mesh"))
    if ref and os.path.exists(ref):
        ref_pts, _ = ev.load_points(ref, "auto")
        r = ev.evaluate(out_ply, ref_pts, "auto")
        res["vs_reference_chamfer_mm"] = r["chamfer_mm"]
    return res


def headline(r: dict):
    """(chamfer_vs_truth or None, extent_err or None) used by the regression gate."""
    ch = r.get("cad", {}).get("chamfer_mm") if r.get("cad", {}).get("exact") else None
    return ch, r.get("extent_err_max_mm")


def compare(cur: dict, base: dict, expected_names: Optional[List[str]] = None):
    ok = True
    lines = []
    cur_sessions = cur.get("sessions", {})
    base_sessions = base.get("sessions", {})
    names = list(expected_names) if expected_names is not None else sorted(set(cur_sessions.keys()) | set(base_sessions.keys()))
    if not names:
        return False, ["EMPTY comparison set (0 sessions)"]

    for name in names:
        r = cur_sessions.get(name)
        b = base_sessions.get(name)
        if r is None:
            lines.append(f"{name:18s} MISSING in current summary | FAIL")
            ok = False
            continue
        if b is None:
            lines.append(f"{name:18s} MISSING in baseline summary | FAIL")
            ok = False
            continue

        rc_c = r.get("returncode", -1)
        rc_b = b.get("returncode", 0)
        if rc_c != 0 or rc_b != 0:
            lines.append(f"{name:18s} FAILED run (rc cur={rc_c}, base={rc_b}) | FAIL")
            ok = False
            continue

        sc_c = r.get("score") or {}
        sc_b = b.get("score") or {}
        if "error" in sc_c or "error" in sc_b or sc_c.get("triangles", 0) <= 0:
            err_msg = sc_c.get("error") or sc_b.get("error") or f"triangles={sc_c.get('triangles', 0)}"
            lines.append(f"{name:18s} SCORE_ERROR ({err_msg}) | FAIL")
            ok = False
            continue

        ch_c, ex_c = headline(sc_c)
        ch_b, ex_b = headline(sc_b)
        if (ch_b is not None and ch_c is None) or (ex_b is not None and ex_c is None) or (ch_c is None and ex_c is None):
            lines.append(f"{name:18s} chamfer {ch_b} -> {ch_c} | extent_err {ex_b} -> {ex_c} | MISSING_METRIC")
            ok = False
            continue

        verdict = "="
        extent_label = f"extent_err {ex_b} -> {ex_c}"
        if ch_c is not None and ch_b is not None:
            if ch_c > ch_b + MAX_CHAMFER_REGRESSION_MM:
                verdict, ok = "REGRESSION(chamfer)", False
            elif ch_c < ch_b - MAX_CHAMFER_REGRESSION_MM:
                verdict = "better"
        if (
            sc_b.get("watertight") is False
            and sc_c.get("watertight") is False
            and sc_b.get("min_obb_extent_mm")
            and sc_c.get("min_obb_extent_mm")
        ):
            obb_b = np.asarray(sorted(sc_b["min_obb_extent_mm"]), dtype=np.float64)
            obb_c = np.asarray(sorted(sc_c["min_obb_extent_mm"]), dtype=np.float64)
            mean_shrink = float(np.mean(obb_b - obb_c))
            max_axis_shrink = float(np.max(obb_b - obb_c))
            if mean_shrink > MAX_EXTENT_REGRESSION_MM or max_axis_shrink > 2.0 * MAX_EXTENT_REGRESSION_MM:
                verdict, ok = "REGRESSION(extent_obb)", False
            elif mean_shrink < -MAX_EXTENT_REGRESSION_MM and verdict == "=":
                verdict = "better"
            extent_label = f"min_obb {np.round(obb_b, 1).tolist()} -> {np.round(obb_c, 1).tolist()}"
        elif ex_c is not None and ex_b is not None:
            if ex_c > ex_b + MAX_EXTENT_REGRESSION_MM:
                verdict, ok = "REGRESSION(extent)", False
            elif ex_c < ex_b - MAX_EXTENT_REGRESSION_MM and verdict == "=":
                verdict = "better"
        if sc_b.get("watertight") is True and sc_c.get("watertight") is False:
            verdict, ok = "REGRESSION(non-watertight)", False
        if sc_b.get("quality_status") == "complete" and sc_c.get("quality_status") not in (None, "complete"):
            verdict, ok = "REGRESSION(quality_status)", False
        lines.append(f"{name:18s} chamfer {ch_b} -> {ch_c} | {extent_label} | {verdict}")
    return ok, lines


def check_gates(summary: dict, gt_sessions: List[dict], expected_names: List[str]):
    ok = True
    lines = []
    by_name = {s["name"]: s for s in gt_sessions}
    cur_sessions = summary.get("sessions", {})
    if not expected_names:
        return False, ["EMPTY gate set (0 sessions)"]

    for name in expected_names:
        sess = by_name.get(name, {})
        gate = sess.get("gate") or {}
        r = cur_sessions.get(name)
        if r is None:
            lines.append(f"{name:22s} MISSING in summary | FAIL")
            ok = False
            continue
        rc = r.get("returncode", -1)
        sc = r.get("score") or {}
        reasons = []
        if rc != 0:
            reasons.append(f"rc={rc}")
        if "error" in sc or sc.get("triangles", 0) <= 0:
            reasons.append(sc.get("error", f"triangles={sc.get('triangles', 0)}"))
        req_qs = gate.get("require_quality_status")
        if req_qs and sc.get("quality_status") != req_qs:
            reasons.append(f"quality_status={sc.get('quality_status')}!={req_qs}")
        if "require_watertight" in gate and gate["require_watertight"] is not None:
            exp_wt = bool(gate["require_watertight"])
            if sc.get("watertight") is not exp_wt:
                reasons.append(f"watertight={sc.get('watertight')}!={exp_wt}")
        max_ch = gate.get("max_chamfer_mm")
        if max_ch is not None:
            ch = (sc.get("cad") or {}).get("chamfer_mm")
            if ch is None or ch > float(max_ch):
                reasons.append(f"chamfer_mm={ch}>{max_ch}")
        max_ex = gate.get("max_extent_err_mm")
        if max_ex is not None:
            ex = sc.get("extent_err_max_mm")
            if ex is None or ex > float(max_ex):
                reasons.append(f"extent_err_max_mm={ex}>{max_ex}")
        min_f2 = gate.get("min_fscore_2mm")
        if min_f2 is not None:
            f2 = (sc.get("cad") or {}).get("fscore@2mm")
            if f2 is None or f2 < float(min_f2):
                reasons.append(f"fscore@2mm={f2}<{min_f2}")

        if reasons:
            ok = False
            lines.append(f"{name:22s} FAIL ({', '.join(reasons)})")
        else:
            ch = (sc.get("cad") or {}).get("chamfer_mm")
            f2 = (sc.get("cad") or {}).get("fscore@2mm")
            ex = sc.get("extent_err_max_mm")
            lines.append(
                f"{name:22s} PASS (chamfer={ch}mm, fscore@2mm={f2}, extent_err={ex}mm, "
                f"watertight={sc.get('watertight')}, status={sc.get('quality_status')})"
            )
    return ok, lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True, help="Result folder name under output/benchmarks/")
    ap.add_argument("--gt", default=os.path.join(ROOT, "benchmarks", "recon_gt.json"))
    ap.add_argument("--pipeline-version", default="v2", choices=["v2", "v3"])
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--compare", default=None, help="Baseline tag to gate against")
    ap.add_argument("--assert-gates", action="store_true", help="Assert per-session gate thresholds in GT manifest")
    ap.add_argument(
        "--verify-checksums",
        action="store_true",
        help="Verify pinned model weight SHA-256 checksums and GT dataset hashes before running",
    )
    ap.add_argument("--score-only", action="store_true", help="Re-score existing meshes without rebuilding")
    args = ap.parse_args()

    _vw_spec = importlib.util.spec_from_file_location(
        "verify_weights_and_data", os.path.join(ROOT, "tools", "verify_weights_and_data.py")
    )
    vw = importlib.util.module_from_spec(_vw_spec)
    _vw_spec.loader.exec_module(vw)

    weights_lock_verified = False
    if args.verify_checksums:
        rc_w, _ = vw.verify_weights(allow_missing=False, repo_root=ROOT)
        if rc_w != 0:
            print("[Benchmark] Model weight SHA-256 verification FAILED.", file=sys.stderr)
            sys.exit(1)
        weights_lock_verified = True

    with open(args.gt, "r", encoding="utf-8") as f:
        gt = json.load(f)
    has_gt_hashes = any(s.get("manifest_sha256") or s.get("cad_sha256") for s in gt.get("sessions", []))
    if has_gt_hashes:
        rc_gt, _ = vw.verify_gt_dataset(gt_path=args.gt, allow_missing=False, repo_root=ROOT)
        if rc_gt != 0:
            print("[Benchmark] GT dataset SHA-256 verification FAILED.", file=sys.stderr)
            sys.exit(1)
    all_names = [s["name"] for s in gt["sessions"]]
    if args.only is not None:
        unknown = [n for n in args.only if n not in all_names]
        if len(args.only) == 0 or unknown:
            print(f"[Benchmark] Invalid --only selection: {args.only} (valid: {all_names})", file=sys.stderr)
            sys.exit(2)
        expected_names = list(dict.fromkeys(args.only))
    else:
        expected_names = all_names

    out_dir = os.path.join(ROOT, "output", "benchmarks", args.tag)
    os.makedirs(out_dir, exist_ok=True)

    summary = {
        "tag": args.tag,
        "pipeline_version": args.pipeline_version,
        "weights_lock_verified": weights_lock_verified,
        "gt_checksums_verified": bool(has_gt_hashes),
        "sessions": {},
    }
    prev = {}
    prev_path = os.path.join(out_dir, "summary.json")
    if os.path.exists(prev_path):
        with open(prev_path, "r", encoding="utf-8") as f:
            prev = json.load(f).get("sessions", {})
    summary["sessions"] = dict(prev)  # keep results of sessions not re-run (e.g. with --only)
    for sess in gt["sessions"]:
        if args.only and sess["name"] not in args.only:
            continue
        if args.score_only:
            p = prev.get(sess["name"], {})
            out_ply, elapsed, rc, mode = os.path.join(out_dir, f"{sess['name']}.ply"), p.get("elapsed_sec"), p.get("returncode", 0), p.get("mode")
        else:
            out_ply, elapsed, rc, mode = run_session(sess, out_dir, args.pipeline_version, args.python)
        sc = score(sess, out_ply)
        entry = {"returncode": rc, "elapsed_sec": None if elapsed is None else round(elapsed, 1),
                 "mode": mode, "score": sc}
        summary["sessions"][sess["name"]] = entry
        print(f"[{sess['name']}] rc={rc} t={entry['elapsed_sec']}s mode={mode}")
        print("   " + json.dumps(sc, ensure_ascii=False))

    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    exit_code = 0
    if args.assert_gates:
        ok_g, g_lines = check_gates(summary, gt["sessions"], expected_names)
        print("\n=== Reproducible Accuracy Gates ===")
        for ln in g_lines:
            print("   " + ln)
        print("PASS" if ok_g else "FAIL")
        if not ok_g:
            exit_code = 1

    if args.compare:
        base_path = os.path.join(ROOT, "output", "benchmarks", args.compare, "summary.json")
        with open(base_path, "r", encoding="utf-8") as f:
            base = json.load(f)
        ok, lines = compare(summary, base, expected_names)
        print(f"\n=== Gate vs '{args.compare}' ===")
        for ln in lines:
            print("   " + ln)
        print("PASS" if ok else "FAIL")
        if not ok:
            exit_code = 2

    if exit_code != 0:
        sys.exit(exit_code)


if __name__ == "__main__":
    main()
