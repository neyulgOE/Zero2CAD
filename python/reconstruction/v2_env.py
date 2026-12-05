# -*- coding: utf-8 -*-
"""Shared environment guard for PyTorch on AMD Ryzen (Ubuntu 22.04).

Import this module BEFORE importing torch/ultralytics/sam2/kornia/lightglue to
prevent ApproximateClock.cpp:17 TSC drift crashes on multi-core AMD Ryzen CPUs.
"""

import gc
import os

_orig_affinity = os.sched_getaffinity(0) if hasattr(os, "sched_getaffinity") else None
if _orig_affinity:
    try:
        os.sched_setaffinity(0, {min(_orig_affinity)})
    except Exception:
        pass

import torch  # noqa: E402

if _orig_affinity:
    try:
        os.sched_setaffinity(0, _orig_affinity)
    except Exception:
        pass


def release_vram(*objs) -> None:
    """Release object references, run GC, and clear PyTorch CUDA cache."""
    for obj in objs:
        del obj
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()


def get_peak_vram_mb() -> float:
    """Return peak PyTorch CUDA allocated memory in MiB."""
    if not torch.cuda.is_available():
        return 0.0
    return float(torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0)
