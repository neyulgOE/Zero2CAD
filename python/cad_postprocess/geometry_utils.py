# -*- coding: utf-8 -*-
"""Thin re-export shim pointing to canonical python/reconstruction/geometry_utils.py."""

import importlib.util
import os
import sys

_RECON_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "reconstruction"))
if _RECON_DIR not in sys.path:
    sys.path.insert(0, _RECON_DIR)

_SPEC = importlib.util.spec_from_file_location(
    "_z2c_canonical_geometry_utils",
    os.path.join(_RECON_DIR, "geometry_utils.py"),
)
_MOD = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MOD)

globals().update({k: v for k, v in vars(_MOD).items() if not k.startswith("__")})
