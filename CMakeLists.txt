cmake_minimum_required(VERSION 3.16)
project(Zero2CAD VERSION 2.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_AUTOMOC ON)
set(CMAKE_AUTOUIC ON)
set(CMAKE_AUTORCC ON)

option(Z2C_BUILD_STUDIO_GUI "Build Zero2CADStudio unified Qt5/OpenGL desktop application" ON)
option(Z2C_BUILD_TESTS      "Build Zero2CAD unit & integration tests" ON)

list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")
include(CompilerSIMD)

find_package(OpenCV REQUIRED)
find_package(realsense2 REQUIRED)
find_package(OpenMP QUIET)
find_package(Python3 COMPONENTS Interpreter QUIET)

# Prefer workspace .venv_v2 python if present for locating CUDA ONNX Runtime & cuDNN
set(_Z2C_ORT_PY "${Python3_EXECUTABLE}")
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/.venv_v2/bin/python3")
    set(_Z2C_ORT_PY "${CMAKE_CURRENT_SOURCE_DIR}/.venv_v2/bin/python3")
endif()

set(ORT_PY_CAPI "")
set(Z2C_CUDNN_LIB_DIR "")
if(_Z2C_ORT_PY)
    execute_process(
        COMMAND "${_Z2C_ORT_PY}" -c "import onnxruntime, os; print(os.path.join(os.path.dirname(onnxruntime.__file__), 'capi'))"
        OUTPUT_VARIABLE ORT_PY_CAPI
        OUTPUT_STRIP_TRAILING_WHITESPACE
        ERROR_QUIET
    )
    execute_process(
        COMMAND "${_Z2C_ORT_PY}" -c "import nvidia.cudnn, os; print(os.path.join(os.path.dirname(nvidia.cudnn.__file__), 'lib'))"
        OUTPUT_VARIABLE Z2C_CUDNN_LIB_DIR
        OUTPUT_STRIP_TRAILING_WHITESPACE
        ERROR_QUIET
    )
endif()

# Locate ONNX Runtime (prefer CUDA-enabled Python capi dir first if present!)
set(ORT_INC_DIRS "${CMAKE_CURRENT_SOURCE_DIR}/libs/onnxruntime/include")
set(ORT_LINK_DIRS "")
if(ORT_PY_CAPI AND EXISTS "${ORT_PY_CAPI}/libonnxruntime_providers_cuda.so")
    list(APPEND ORT_LINK_DIRS "${ORT_PY_CAPI}")
    message(STATUS "Zero2CAD: Found CUDA ONNX Runtime CAPI at ${ORT_PY_CAPI}")
endif()
list(APPEND ORT_LINK_DIRS "${CMAKE_CURRENT_SOURCE_DIR}/libs/onnxruntime")
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../TMCAD/libs/onnxruntime/include")
    list(APPEND ORT_INC_DIRS "${CMAKE_CURRENT_SOURCE_DIR}/../TMCAD/libs/onnxruntime/include")
    list(APPEND ORT_LINK_DIRS "${CMAKE_CURRENT_SOURCE_DIR}/../TMCAD/libs/onnxruntime")
endif()
if(ORT_PY_CAPI AND EXISTS "${ORT_PY_CAPI}" AND NOT EXISTS "${ORT_PY_CAPI}/libonnxruntime_providers_cuda.so")
    list(APPEND ORT_LINK_DIRS "${ORT_PY_CAPI}")
endif()
if(Z2C_CUDNN_LIB_DIR AND EXISTS "${Z2C_CUDNN_LIB_DIR}")
    list(APPEND ORT_LINK_DIRS "${Z2C_CUDNN_LIB_DIR}")
endif()
if(EXISTS "/usr/local/cuda-12.8/lib64")
    list(APPEND ORT_LINK_DIRS "/usr/local/cuda-12.8/lib64")
endif()

# Locate MuJoCo SDK (local symlink libs/mujoco or ../TMCAD/libs/mujoco)
set(MUJOCO_INC_DIR "")
set(MUJOCO_LIB_FILE "")
foreach(_mj_root "${CMAKE_CURRENT_SOURCE_DIR}/libs/mujoco" "${CMAKE_CURRENT_SOURCE_DIR}/../TMCAD/libs/mujoco")
    if(EXISTS "${_mj_root}/include/mujoco/mujoco.h" AND EXISTS "${_mj_root}/lib/libmujoco.so")
        set(MUJOCO_INC_DIR "${_mj_root}/include")
        set(MUJOCO_LIB_FILE "${_mj_root}/lib/libmujoco.so")
        get_filename_component(MUJOCO_LIB_DIR "${MUJOCO_LIB_FILE}" DIRECTORY)
        list(APPEND ORT_LINK_DIRS "${MUJOCO_LIB_DIR}")
        break()
    endif()
endforeach()
list(JOIN ORT_LINK_DIRS ";" Z2C_RUNTIME_RPATH)

# ─── LAYER 0: Hardware Abstraction & Canonical Mesh I/O (z2c_hal) ────────────
add_library(z2c_hal STATIC
    src/hal/CanonicalMesh.cpp
    src/hal/UnifiedSensorHub.cpp
    src/hal/MuJoCoSimSource.cpp
)
target_include_directories(z2c_hal PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${OpenCV_INCLUDE_DIRS}
)
target_link_libraries(z2c_hal PUBLIC
    ${OpenCV_LIBS}
    realsense2::realsense2
)
if(MUJOCO_LIB_FILE)
    target_compile_definitions(z2c_hal PUBLIC Z2C_HAS_MUJOCO=1)
    target_include_directories(z2c_hal PRIVATE ${MUJOCO_INC_DIR})
    target_link_libraries(z2c_hal PUBLIC "${MUJOCO_LIB_FILE}" EGL GL glfw)
endif()
z2c_apply_simd(z2c_hal)

# ─── LAYER 1: Shared Perception & Optimization Primitives (z2c_primitives) ───
add_library(z2c_primitives STATIC
    src/primitives/M3TContourOptimizer.cpp
    src/primitives/KissCompatibilityGraph.cpp
    src/primitives/KeypointLandmarkBank.cpp
    src/primitives/ObjectTsdfVolume.cpp
)
target_include_directories(z2c_primitives PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)
target_link_libraries(z2c_primitives PUBLIC z2c_hal)
if(OpenMP_CXX_FOUND)
    target_link_libraries(z2c_primitives PUBLIC OpenMP::OpenMP_CXX)
endif()
z2c_apply_simd(z2c_primitives)

# ─── LAYER 2: Unified Model-Free & Model-Based 6DoF Engine (z2c_engine) ──────
add_library(z2c_engine STATIC
    src/engine/model_based/CADSceneSegmenter.cpp
    src/engine/model_based/CADMaskMatcher.cpp
    src/engine/model_based/TemporalPoseTracker.cpp
    src/engine/model_based/UniversalPoseEstimator.cpp
    src/engine/model_free/ModelFreeTracker.cpp
    src/engine/model_free/SmartKeyframeCollector.cpp
    src/engine/SceneGraphManager.cpp
)
target_include_directories(z2c_engine PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${ORT_INC_DIRS}
)
target_link_directories(z2c_engine PUBLIC ${ORT_LINK_DIRS})
target_link_libraries(z2c_engine PUBLIC
    z2c_primitives
    onnxruntime
)
z2c_apply_simd(z2c_engine)

# ─── LAYER 3: Pure C++17 Canonical CAD Hierarchy Compiler (z2c_cad) ──────────
add_library(z2c_cad STATIC
    src/cad/CADHierarchyBuilder.cpp
)
target_link_libraries(z2c_cad PUBLIC z2c_hal)
z2c_apply_simd(z2c_cad)

# ─── CLI Benchmark Tool: eval_bag_pose (Zero Open3D Dependency!) ─────────────
add_executable(eval_bag_pose tools/eval_bag_pose.cpp)
target_link_libraries(eval_bag_pose PRIVATE z2c_engine)
set_target_properties(eval_bag_pose PROPERTIES BUILD_RPATH "${Z2C_RUNTIME_RPATH}" INSTALL_RPATH "${Z2C_RUNTIME_RPATH}")
target_link_options(eval_bag_pose PRIVATE "-Wl,--disable-new-dtags")
z2c_apply_simd(eval_bag_pose)

# ─── Automated Unit & Architecture Tests ─────────────────────────────────────
if(Z2C_BUILD_TESTS)
    enable_testing()
    add_executable(z2c_unit_tests tests/z2c_unit_tests.cpp)
    target_link_libraries(z2c_unit_tests PRIVATE z2c_engine z2c_cad)
    set_target_properties(z2c_unit_tests PROPERTIES BUILD_RPATH "${Z2C_RUNTIME_RPATH}" INSTALL_RPATH "${Z2C_RUNTIME_RPATH}")
    target_link_options(z2c_unit_tests PRIVATE "-Wl,--disable-new-dtags")
    add_test(NAME z2c_unit_tests COMMAND z2c_unit_tests)
endif()

# ─── LAYER 4: Unified Desktop Application (Zero2CADStudio) ───────────────────
if(Z2C_BUILD_STUDIO_GUI)
    find_package(Qt5 REQUIRED COMPONENTS Core Gui Widgets OpenGL)
    find_package(OpenGL REQUIRED)

    add_executable(Zero2CADStudio
        src/studio/main.cpp
        src/studio/UnifiedViewport3D.h
        src/studio/UnifiedViewport3D.cpp
        src/studio/SmartVideoCanvas.h
        src/studio/SmartVideoCanvas.cpp
        src/studio/StudioDialogs.h
        src/studio/StudioDialogs.cpp
        src/studio/Zero2CADMainWindow.h
        src/studio/Zero2CADMainWindow.cpp
    )
    target_include_directories(Zero2CADStudio PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/studio)
    target_link_libraries(Zero2CADStudio PRIVATE
        z2c_engine
        z2c_cad
        Qt5::Core
        Qt5::Gui
        Qt5::Widgets
        Qt5::OpenGL
        OpenGL::GL
    )
        set_target_properties(Zero2CADStudio PROPERTIES BUILD_RPATH "${Z2C_RUNTIME_RPATH}" INSTALL_RPATH "${Z2C_RUNTIME_RPATH}")
    target_link_options(Zero2CADStudio PRIVATE "-Wl,--disable-new-dtags")
    z2c_apply_simd(Zero2CADStudio)
endif()
