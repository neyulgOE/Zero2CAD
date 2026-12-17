#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Verify pinned SHA-256 checksums for Zero2CAD model weights and benchmark datasets.

Exit codes:
  0  - All requested weights / GT dataset files exist and match pinned SHA-256 & byte sizes.
  1  - Checksum mismatch, byte-size mismatch, schema error, or missing required file (strict mode).
  77 - One or more required files are absent AND --allow-missing was passed (CTest/CI SKIP).
"""

import argparse
import hashlib
import json
import os
import sys
from typing import Dict, List, Optional, Tuple

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DEFAULT_LOCK = os.path.join(ROOT, "benchmarks", "model_weights_lock.json")


def sha256_file(path: str) -> Tuple[str, int]:
    h = hashlib.sha256()
    size = 0
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
            size += len(chunk)
    return h.hexdigest(), size


def _torch_hub_checkpoint_dirs() -> List[str]:
    dirs: List[str] = []
    torch_home = os.environ.get("TORCH_HOME")
    if torch_home:
        dirs.append(os.path.join(os.path.expanduser(torch_home), "hub", "checkpoints"))
    xdg_cache = os.environ.get("XDG_CACHE_HOME")
    if xdg_cache:
        dirs.append(os.path.join(os.path.expanduser(xdg_cache), "torch", "hub", "checkpoints"))
    dirs.append(os.path.expanduser("~/.cache/torch/hub/checkpoints"))
    return dirs


def resolve_weight_path(entry: Dict, repo_root: str = ROOT) -> Optional[str]:
    name = entry["name"]
    candidates: List[str] = []
    for rel in entry.get("search_paths", []):
        candidates.append(rel if os.path.isabs(rel) else os.path.join(repo_root, rel))
    candidates.extend([
        os.path.join(repo_root, "weights", name),
        os.path.join(repo_root, "models", name),
        os.path.join(repo_root, name),
        os.path.join(repo_root, "..", "TMVisionaryViewerApp", "weights", name),
        os.path.join(repo_root, "..", "TMVisionaryViewerApp", name),
    ])
    if entry.get("torch_hub_checkpoint", False):
        for d in _torch_hub_checkpoint_dirs():
            candidates.append(os.path.join(d, name))
    for cand in candidates:
        ac = os.path.abspath(cand)
        if os.path.isfile(ac):
            return ac
    return None


def verify_weights(
    lock_path: str = DEFAULT_LOCK,
    allow_missing: bool = False,
    repo_root: str = ROOT,
    quiet: bool = False,
) -> Tuple[int, List[str]]:
    if not os.path.isfile(lock_path):
        return 1, [f"[FAIL] Missing model weights lock file: {lock_path}"]
    try:
        with open(lock_path, "r", encoding="utf-8") as f:
            lock = json.load(f)
    except Exception as exc:
        return 1, [f"[FAIL] Invalid JSON in {lock_path}: {exc}"]

    entries = lock.get("weights")
    if not isinstance(entries, list) or not entries:
        return 1, [f"[FAIL] Lock file {lock_path} has empty or invalid 'weights' list"]

    lines: List[str] = []
    has_error = False
    has_missing_req = False

    for entry in entries:
        name = entry.get("name")
        exp_sha = str(entry.get("sha256", "")).lower().strip()
        exp_size = entry.get("size_bytes")
        required = bool(entry.get("required", True))
        if not name or len(exp_sha) != 64:
            lines.append(f"[FAIL] Invalid weight entry schema: {entry}")
            has_error = True
            continue

        resolved = resolve_weight_path(entry, repo_root=repo_root)
        if resolved is None:
            if required:
                tag = "[SKIP]" if allow_missing else "[FAIL]"
                lines.append(f"{tag} Missing required weight '{name}'")
                has_missing_req = True
                if not allow_missing:
                    has_error = True
            else:
                lines.append(f"[INFO] Optional weight '{name}' not present (skipped)")
            continue

        got_sha, got_size = sha256_file(resolved)
        size_ok = (exp_size is None) or (int(got_size) == int(exp_size))
        sha_ok = (got_sha == exp_sha)
        if not (size_ok and sha_ok):
            lines.append(
                f"[FAIL] Checksum mismatch for '{name}' ({resolved}): "
                f"got sha256={got_sha} size={got_size}, expected sha256={exp_sha} size={exp_size}"
            )
            has_error = True
        else:
            lines.append(f"[PASS] Weight '{name}' verified ({got_size} bytes, sha256={got_sha[:12]}...)")

    if not quiet:
        for ln in lines:
            print(ln)
    if has_error:
        return 1, lines
    if has_missing_req and allow_missing:
        return 77, lines
    return 0, lines


def verify_gt_dataset(
    gt_path: str,
    allow_missing: bool = False,
    repo_root: str = ROOT,
    quiet: bool = False,
) -> Tuple[int, List[str]]:
    if not os.path.isfile(gt_path):
        return 1, [f"[FAIL] Missing GT manifest: {gt_path}"]
    try:
        with open(gt_path, "r", encoding="utf-8") as f:
            gt = json.load(f)
    except Exception as exc:
        return 1, [f"[FAIL] Invalid JSON in {gt_path}: {exc}"]

    sessions = gt.get("sessions")
    if not isinstance(sessions, list) or not sessions:
        return 1, [f"[FAIL] GT manifest {gt_path} has empty or invalid 'sessions' list"]

    lines: List[str] = []
    has_error = False
    has_missing = False

    def _abs(p: str) -> str:
        return p if os.path.isabs(p) else os.path.join(repo_root, p)

    for sess in sessions:
        name = sess.get("name", "<unnamed>")
        sess_dir = _abs(sess.get("session_dir", ""))
        manifest_path = os.path.join(sess_dir, "smart_manifest.json")
        exp_mf_sha = sess.get("manifest_sha256")
        if exp_mf_sha:
            exp_mf_sha = str(exp_mf_sha).lower().strip()
            if not os.path.isfile(manifest_path):
                tag = "[SKIP]" if allow_missing else "[FAIL]"
                lines.append(f"{tag} Missing session manifest for '{name}': {manifest_path}")
                has_missing = True
                if not allow_missing:
                    has_error = True
            else:
                got_sha, _ = sha256_file(manifest_path)
                if got_sha != exp_mf_sha:
                    lines.append(
                        f"[FAIL] Manifest SHA-256 mismatch for '{name}' ({manifest_path}): "
                        f"got {got_sha}, expected {exp_mf_sha}"
                    )
                    has_error = True
                else:
                    lines.append(f"[PASS] Session '{name}' manifest verified (sha256={got_sha[:12]}...)")

        cad_rel = sess.get("cad")
        exp_cad_sha = sess.get("cad_sha256")
        if cad_rel and exp_cad_sha:
            cad_path = _abs(cad_rel)
            exp_cad_sha = str(exp_cad_sha).lower().strip()
            if not os.path.isfile(cad_path):
                tag = "[SKIP]" if allow_missing else "[FAIL]"
                lines.append(f"{tag} Missing CAD file for '{name}': {cad_path}")
                has_missing = True
                if not allow_missing:
                    has_error = True
            else:
                got_sha, _ = sha256_file(cad_path)
                if got_sha != exp_cad_sha:
                    lines.append(
                        f"[FAIL] CAD SHA-256 mismatch for '{name}' ({cad_path}): "
                        f"got {got_sha}, expected {exp_cad_sha}"
                    )
                    has_error = True
                else:
                    lines.append(f"[PASS] Session '{name}' CAD verified (sha256={got_sha[:12]}...)")

    if not quiet:
        for ln in lines:
            print(ln)
    if has_error:
        return 1, lines
    if has_missing and allow_missing:
        return 77, lines
    return 0, lines


def main() -> int:
    ap = argparse.ArgumentParser(description="Verify Zero2CAD pinned model weights & GT benchmark checksums.")
    ap.add_argument("--lock", default=DEFAULT_LOCK, help="Path to model_weights_lock.json")
    ap.add_argument("--verify-weights", action="store_true", help="Verify pinned model weights")
    ap.add_argument("--verify-gt", default=None, help="Verify pinned session manifest & CAD checksums in a GT JSON")
    ap.add_argument(
        "--allow-missing",
        action="store_true",
        help="Return exit code 77 (SKIP) when required files are absent instead of failing (still fails on hash mismatch)",
    )
    args = ap.parse_args()

    if not args.verify_weights and not args.verify_gt:
        args.verify_weights = True

    rc_total = 0
    if args.verify_weights:
        rc_w, _ = verify_weights(lock_path=args.lock, allow_missing=args.allow_missing)
        if rc_w == 1:
            return 1
        if rc_w == 77:
            rc_total = 77

    if args.verify_gt:
        rc_g, _ = verify_gt_dataset(gt_path=args.verify_gt, allow_missing=args.allow_missing)
        if rc_g == 1:
            return 1
        if rc_g == 77 and rc_total == 0:
            rc_total = 77

    return rc_total


if __name__ == "__main__":
    sys.exit(main())
