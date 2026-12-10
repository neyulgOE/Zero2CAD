#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Thin CLI & API shim pointing to canonical python/reconstruction/mesh_postprocess.py."""

import importlib.util
import os
import sys

_RECON_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "reconstruction"))
if _RECON_DIR not in sys.path:
    sys.path.insert(0, _RECON_DIR)

_SPEC = importlib.util.spec_from_file_location(
    "_z2c_canonical_mesh_postprocess",
    os.path.join(_RECON_DIR, "mesh_postprocess.py"),
)
_MOD = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MOD)

globals().update({k: v for k, v in vars(_MOD).items() if not k.startswith("__")})

if __name__ == "__main__":
    main()  # noqa: F821
