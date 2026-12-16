# Zero2CAD Architecture Specification

## 1. Design Philosophy: "See Once -> Master Forever"

`Zero2CAD` unifies three previously separate paradigms of 3D robot perception into a single C++17 / ONNX / Python engine:

1. **Model-Free Online 6DoF Tracking & Live 6-Face Reconstruction (`ModelFreeTracker`):**
   - Inspired by *Point2Pose*, re-engineered natively in C++17 with **zero VRAM requirement** (`18.9 MB` / `18.0 MiB` flat $128^3$ Object-Centric TSDF at `9 bytes/voxel` + `popcnt`-accelerated 256-bit `KeypointLandmarkBank` + 6×6 Schur `Map-Growth Gate`).
   - Tracks unknown objects causally from a single 2D click or bounding box, survives 100% hand/obstacle occlusions via `OCCLUDED_MEMORY` instant re-localization, and reconstructs watertight 6-face meshes (including object undersides during in-hand rotation).
2. **Reverse-CAD Crystallization (`CADHierarchyBuilder` & `python/cad_postprocess`):**
   - Upgrades scanned meshes or raw `.stl`/`.obj`/`.ply` files via Bilateral Normal Filtering, analytical Plane/Cylinder snapping, Curvature-Adaptive Quadric Decimation, **Area-Weighted Surface Centroid** canonicalization, and 4-Tier `CADHierarchy` compilation.
3. **Zero-Click Sub-2mm Production 6DoF (`UniversalPoseEstimator` + `z2c_primitives`):**
   - Self-contained Black-Box `.onnx` packages (~3 MB/object) executing in `< 11 ms` p50 on CPU (`AVX-512` / `AVX2` / `ARM64 NEON`), enhanced with `M3TContourOptimizer` 2D region correspondence lines and `KissCompatibilityGraph` $k$-core rigidity solvers.

---

## 2. Strict 5-Layer Dependency DAG

- **Layer 0 (`z2c_hal`):** `CameraIntrinsics` (with quadratic stereo bias compensation), `RgbdFrame`, `ImuSample`, pure-C++17 `CanonicalMesh` (`.ply` / `.obj` / `.stl`), `RealSenseLiveSource`, `RealSenseBagSource`, `FolderDatasetSource`, and bounded-RAM `AsyncRingRecorder`.
- **Layer 1 (`z2c_primitives`):** `Schur6D` (`analyzeHessianSchur6x6`, `so3Log`, `so3Exp`), `M3TContourOptimizer`, `KissCompatibilityGraph`, `KeypointLandmarkBank`, and `ObjectTsdfVolume`.
- **Layer 2 (`z2c_engine`):** `ModelFreeTracker`, `UniversalPoseEstimator`, `TemporalPoseTracker`, `CADSceneSegmenter`, `CADMaskMatcher`, and `SceneGraphManager`.
- **Layer 3 (`z2c_cad` & `python/`):** `CADHierarchyBuilder`, `crystallize_cad.py`, `mesh_postprocess.py`, hierarchy PyTorch training, and ONNX/DINOv2 template packaging.
- **Layer 4 (`Zero2CADStudio` & `tools/`):** Unified Qt5 + OpenGL 3-mode desktop studio (`UnifiedViewport3D`) and headless CLI benchmark (`eval_bag_pose`).
