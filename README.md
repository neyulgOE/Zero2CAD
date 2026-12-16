# Zero2CAD

**Unified 3D Spatial Perception Engine**: Model-Free Online 6DoF Tracking & Live 6-Face Reconstruction (*Point2Pose*) $\rightarrow$ Reverse-CAD Crystallization $\rightarrow$ Zero-Click Sub-2mm CAD 6DoF Metrology on CPU.

---

## Core Capabilities ("See Once $\rightarrow$ Master Forever")

1. **Zero-Prior Live 6DoF Tracking & In-Hand 3D Scanning (`ModelFreeTracker`):**
   - Click 1 point on any unknown object in an RGB-D stream to track its 6DoF pose causally in real time, recover instantaneously from 100% hand/obstacle occlusions via an Object-Centric 256-bit Landmark Bank (`f2m` hardware `popcnt`), and fuse a 6-face **Object-Centric TSDF** (`18.9 MB` / `18.0 MiB` flat RAM at `9 bytes/voxel`, `0 GB VRAM`) gated by 6×6 Schur Observability.
   - Reproducible CI verification (`z2c_unit_tests` Suite 15 + `z2c_mujoco_perception_bench` on `MuJoCoSimSource` `640×480` RGB-D) asserts `< 12 ms` p50 per-frame CPU tracking latency and 1-frame `P2P_RELOCALIZED` recovery after 100% full occlusion on textured 3D objects; real-world accuracy depends on sensor noise and surface texture.
2. **Mesh-to-CAD Crystallization (`z2c_cad` & `python/cad_postprocess`):**
   - Converts raw scanned surfaces or industrial `.stl`/`.obj`/`.ply` files into canonical metric CAD assets (`Area-Weighted Surface Centroid`, Bilateral Normal Filtering, analytical Plane/Cylinder snapping, Curvature-Adaptive Decimation, and 4-Tier `CADHierarchy`).
3. **Zero-Click Sub-2mm Production 6DoF (`UniversalPoseEstimator` + `z2c_primitives`):**
   - Self-contained Black-Box `.onnx` packages (~3 MB/object) targeting `< 12 ms` CPU inference (`AVX-512` / `AVX2` / `ARM64 NEON`), powered by Schur 6-DoF Observability, GNC Huber $\rightarrow$ Tukey ICP, DLR `M3T`-style 2D Region Contour optimization, and `KISS-Matcher` $k$-core compatibility graphs (synthetic regression gates verified in `z2c_cad_pose_6dof_bench`; production latency/accuracy varies with CPU/GPU backend and scene clutter).

---

## 5-Layer Modular Architecture

```text
Zero2CAD/
├── include/z2c/
│   ├── hal/          # Layer 0: RgbdFrame, ImuSample, CameraIntrinsics, CanonicalMesh, UnifiedSensorHub
│   ├── primitives/   # Layer 1: Schur6D, M3TContourOptimizer, KissCompatibilityGraph, KeypointLandmarkBank, ObjectTsdfVolume
│   ├── engine/       # Layer 2: ModelFreeTracker (Point2Pose C++), Model-Based CAD Engine, SceneGraphManager
│   └── cad/          # Layer 3: CADHierarchyBuilder (4-Tier Canonical CAD Compiler)
├── src/
│   ├── hal/          # RealSense Live + IMU, .bag Replay, Dataset Replay, Bounded-RAM AsyncRingRecorder
│   ├── primitives/   # Pure C++17 + OpenMP + SIMD perception solvers (0 Open3D C++ dependency)
│   ├── engine/       # Hybrid Known-CAD + Unknown-Object 6DoF execution core
│   ├── cad/          # Topological patch & symmetry compiler
│   └── studio/       # Layer 4: Zero2CADStudio (Unified Qt5 + OpenGL 3-Mode Studio)
├── python/           # Mesh-to-CAD crystallizer, PyTorch hierarchy trainer & ONNX packager
├── tools/            # Headless CLI & CI regression benchmark (eval_bag_pose)
└── tests/            # Automated unit & architectural verification suite
```

---

## Build & Quick Start

### Dependencies (Ubuntu 22.04+)
- C++17 compiler (`GCC >= 11` / `Clang >= 14`), `CMake >= 3.16`
- `OpenCV 4` (`libopencv-dev`), `OpenMP`
- **ONNX Runtime C/C++ SDK (`>= 1.16`, required):** must provide both `include/onnxruntime_cxx_api.h` and `libonnxruntime.so`. Note that the Python `pip install onnxruntime` wheel does **not** include C/C++ headers. Either extract the official Linux x64 release archive into `libs/onnxruntime/` (so `libs/onnxruntime/include/onnxruntime_cxx_api.h` and `libs/onnxruntime/lib/libonnxruntime.so` exist) or pass `-DZ2C_ONNXRUNTIME_ROOT=/path/to/onnxruntime` (or export `ONNXRUNTIME_ROOT`).
- **Optional:**
  - `librealsense2` (disable with `-DZ2C_WITH_REALSENSE=OFF`)
  - `Qt5` (`Widgets`, `OpenGL`) for desktop Studio GUI (disable with `-DZ2C_BUILD_STUDIO_GUI=OFF`)
  - **MuJoCo C/C++ SDK (`3.2.7`)** + `libegl1-mesa-dev libgl1-mesa-dev libglfw3-dev` for headless virtual RGB-D simulation & CI benchmarks (`-DZ2C_WITH_MUJOCO=ON -DZ2C_MUJOCO_ROOT=/path/to/mujoco` or `libs/mujoco/`)

### Compile & Verify
```bash
# Example: download ONNX Runtime C/C++ SDK (CPU) if not already in libs/onnxruntime/
# curl -sSL https://github.com/microsoft/onnxruntime/releases/download/v1.17.3/onnxruntime-linux-x64-1.17.3.tgz | tar -xz -C /tmp
# cmake -B build -DCMAKE_BUILD_TYPE=Release -DZ2C_ONNXRUNTIME_ROOT=/tmp/onnxruntime-linux-x64-1.17.3

cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j$(nproc)

# Run automated unit, 6DoF, MuJoCo & Python quality-gate tests
ctest --test-dir build --output-on-failure

# Launch Unified 3D Studio
./build/Zero2CADStudio

# Headless SDK build for Robot / CI (no Qt / RealSense dependencies)
cmake -B build_sdk -DCMAKE_BUILD_TYPE=Release \
  -DZ2C_BUILD_STUDIO_GUI=OFF -DZ2C_WITH_REALSENSE=OFF
cmake --build build_sdk -j$(nproc)
```
