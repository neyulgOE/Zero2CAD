cmake_minimum_required(VERSION 3.16)
project(Zero2CAD VERSION 2.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

option(Z2C_BUILD_STUDIO_GUI "Build Zero2CADStudio unified Qt5/OpenGL desktop application" ON)
option(Z2C_BUILD_TESTS      "Build Zero2CAD unit & integration tests" ON)
option(Z2C_WITH_REALSENSE   "Enable Intel RealSense D400 live & .bag sensor sources" ON)
option(Z2C_REQUIRE_REALSENSE "Fail configure if Z2C_WITH_REALSENSE is ON and librealsense2 is missing" OFF)
option(Z2C_WITH_MUJOCO      "Enable MuJoCo simulation sensor source when MuJoCo SDK is found" ON)

set(Z2C_ONNXRUNTIME_ROOT "$ENV{ONNXRUNTIME_ROOT}" CACHE PATH
    "Optional root directory of ONNX Runtime C/C++ SDK (containing include/ and lib/)")
set(Z2C_MUJOCO_ROOT "$ENV{MUJOCO_ROOT}" CACHE PATH
    "Optional root directory of MuJoCo C/C++ SDK (containing include/ and lib/)")
set(Z2C_PYTHON_EXECUTABLE "$ENV{Z2C_PYTHON_EXECUTABLE}" CACHE FILEPATH
    "Optional Python interpreter for locating ONNX Runtime / cuDNN wheels")

list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")
include(CompilerSIMD)

find_package(OpenCV REQUIRED)
find_package(OpenMP QUIET)
find_package(Python3 COMPONENTS Interpreter QUIET)
find_package(CUDAToolkit QUIET)

# Optional RealSense SDK
set(Z2C_HAS_REALSENSE_SDK OFF)
if(Z2C_WITH_REALSENSE)
    if(Z2C_REQUIRE_REALSENSE)
        find_package(realsense2 REQUIRED)
    else()
        find_package(realsense2 QUIET)
    endif()
    if(realsense2_FOUND)
        set(Z2C_HAS_REALSENSE_SDK ON)
        message(STATUS "Zero2CAD: Found librealsense2")
    else()
        message(STATUS "Zero2CAD: librealsense2 not found — building z2c_hal without live/.bag RealSense support")
    endif()
else()
    message(STATUS "Zero2CAD: Z2C_WITH_REALSENSE=OFF — building headless without librealsense2")
endif()

# Locate Python interpreter for optional ONNX Runtime / cuDNN wheel discovery
set(_Z2C_ORT_PY "${Python3_EXECUTABLE}")
if(Z2C_PYTHON_EXECUTABLE AND EXISTS "${Z2C_PYTHON_EXECUTABLE}")
    set(_Z2C_ORT_PY "${Z2C_PYTHON_EXECUTABLE}")
elseif(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/.venv/bin/python3")
    set(_Z2C_ORT_PY "${CMAKE_CURRENT_SOURCE_DIR}/.venv/bin/python3")
elseif(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/.venv_v2/bin/python3")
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

# Locate ONNX Runtime C/C++ SDK (fail-fast if headers or shared library are missing)
set(ORT_INC_DIRS "")
set(ORT_LINK_DIRS "")
set(ORT_LIB_SEARCH_DIRS "")

if(Z2C_ONNXRUNTIME_ROOT)
    foreach(_ort_inc
        "${Z2C_ONNXRUNTIME_ROOT}/include"
        "${Z2C_ONNXRUNTIME_ROOT}/include/onnxruntime/core/session"
    )
        if(EXISTS "${_ort_inc}/onnxruntime_cxx_api.h")
            list(APPEND ORT_INC_DIRS "${_ort_inc}")
        endif()
    endforeach()
    if(NOT ORT_INC_DIRS)
        message(FATAL_ERROR
            "Zero2CAD: Z2C_ONNXRUNTIME_ROOT='${Z2C_ONNXRUNTIME_ROOT}' does not contain "
            "include/onnxruntime_cxx_api.h.\n"
            "Note: Python 'onnxruntime' pip wheels do NOT ship C/C++ headers. "
            "Download the official ONNX Runtime C/C++ SDK release archive (containing include/ and lib/) "
            "and pass -DZ2C_ONNXRUNTIME_ROOT=/path/to/onnxruntime-linux-x64-<ver>.")
    endif()
    foreach(_ort_lib_dir
        "${Z2C_ONNXRUNTIME_ROOT}/lib"
        "${Z2C_ONNXRUNTIME_ROOT}/lib64"
        "${Z2C_ONNXRUNTIME_ROOT}"
    )
        if(EXISTS "${_ort_lib_dir}")
            list(APPEND ORT_LIB_SEARCH_DIRS "${_ort_lib_dir}")
            list(APPEND ORT_LINK_DIRS "${_ort_lib_dir}")
        endif()
    endforeach()
    unset(Z2C_ONNXRUNTIME_LIB CACHE)
    unset(Z2C_ONNXRUNTIME_LIB)
    find_library(Z2C_ONNXRUNTIME_LIB
        NAMES onnxruntime
        PATHS ${ORT_LIB_SEARCH_DIRS}
        NO_DEFAULT_PATH
    )
    if(NOT Z2C_ONNXRUNTIME_LIB)
        message(FATAL_ERROR
            "Zero2CAD: Found ONNX Runtime headers in '${ORT_INC_DIRS}', but libonnxruntime was not found "
            "under Z2C_ONNXRUNTIME_ROOT='${Z2C_ONNXRUNTIME_ROOT}' (checked: ${ORT_LIB_SEARCH_DIRS}).")
    endif()
else()
    foreach(_ort_inc
        "${CMAKE_CURRENT_SOURCE_DIR}/libs/onnxruntime/include"
        "/usr/include/onnxruntime"
        "/usr/include/onnxruntime/core/session"
        "/usr/local/include/onnxruntime"
        "/usr/local/include/onnxruntime/core/session"
    )
        if(_ort_inc AND EXISTS "${_ort_inc}/onnxruntime_cxx_api.h")
            list(APPEND ORT_INC_DIRS "${_ort_inc}")
        endif()
    endforeach()
    if(NOT ORT_INC_DIRS)
        message(FATAL_ERROR
            "Zero2CAD: Required ONNX Runtime C/C++ SDK header 'onnxruntime_cxx_api.h' was not found.\n"
            "Note: Python 'onnxruntime' pip wheels do NOT ship C/C++ headers.\n"
            "Fix options:\n"
            "  1. Download the official ONNX Runtime C/C++ SDK release archive and pass "
            "-DZ2C_ONNXRUNTIME_ROOT=/path/to/onnxruntime-linux-x64-<ver> (or export ONNXRUNTIME_ROOT), or\n"
            "  2. Extract its include/ and lib/ directories into ${CMAKE_CURRENT_SOURCE_DIR}/libs/onnxruntime/")
    endif()

    if(ORT_PY_CAPI AND EXISTS "${ORT_PY_CAPI}/libonnxruntime_providers_cuda.so")
        list(APPEND ORT_LIB_SEARCH_DIRS "${ORT_PY_CAPI}")
        list(APPEND ORT_LINK_DIRS "${ORT_PY_CAPI}")
        message(STATUS "Zero2CAD: Found CUDA ONNX Runtime CAPI at ${ORT_PY_CAPI}")
    endif()
    foreach(_ort_lib_dir
        "${CMAKE_CURRENT_SOURCE_DIR}/libs/onnxruntime/lib"
        "${CMAKE_CURRENT_SOURCE_DIR}/libs/onnxruntime"
    )
        if(EXISTS "${_ort_lib_dir}")
            list(APPEND ORT_LIB_SEARCH_DIRS "${_ort_lib_dir}")
            list(APPEND ORT_LINK_DIRS "${_ort_lib_dir}")
        endif()
    endforeach()
    if(ORT_PY_CAPI AND EXISTS "${ORT_PY_CAPI}" AND NOT EXISTS "${ORT_PY_CAPI}/libonnxruntime_providers_cuda.so")
        list(APPEND ORT_LIB_SEARCH_DIRS "${ORT_PY_CAPI}")
        list(APPEND ORT_LINK_DIRS "${ORT_PY_CAPI}")
    endif()

    unset(Z2C_ONNXRUNTIME_LIB CACHE)
    unset(Z2C_ONNXRUNTIME_LIB)
    find_library(Z2C_ONNXRUNTIME_LIB
        NAMES onnxruntime
        PATHS ${ORT_LIB_SEARCH_DIRS}
        NO_DEFAULT_PATH
    )
    if(NOT Z2C_ONNXRUNTIME_LIB)
        unset(Z2C_ONNXRUNTIME_LIB CACHE)
        unset(Z2C_ONNXRUNTIME_LIB)
        find_library(Z2C_ONNXRUNTIME_LIB NAMES onnxruntime)
    endif()
    if(NOT Z2C_ONNXRUNTIME_LIB)
        message(FATAL_ERROR
            "Zero2CAD: Found ONNX Runtime headers in '${ORT_INC_DIRS}', but libonnxruntime was not found.\n"
            "Extract the ONNX Runtime C/C++ SDK lib/ into ${CMAKE_CURRENT_SOURCE_DIR}/libs/onnxruntime/ "
            "or pass -DZ2C_ONNXRUNTIME_ROOT=/path/to/onnxruntime-linux-x64-<ver>.")
    endif()
endif()

get_filename_component(_Z2C_ORT_LIB_DIR "${Z2C_ONNXRUNTIME_LIB}" DIRECTORY)
list(PREPEND ORT_LINK_DIRS "${_Z2C_ORT_LIB_DIR}")
message(STATUS "Zero2CAD: Using ONNX Runtime C/C++ SDK (headers=${ORT_INC_DIRS}, lib=${Z2C_ONNXRUNTIME_LIB})")

if(Z2C_CUDNN_LIB_DIR AND EXISTS "${Z2C_CUDNN_LIB_DIR}")
    list(APPEND ORT_LINK_DIRS "${Z2C_CUDNN_LIB_DIR}")
endif()
if(CUDAToolkit_FOUND AND CUDAToolkit_LIBRARY_DIR)
    list(APPEND ORT_LINK_DIRS "${CUDAToolkit_LIBRARY_DIR}")
endif()

# Locate optional MuJoCo SDK (Z2C_MUJOCO_ROOT override or workspace libs/mujoco)
set(MUJOCO_INC_DIR "")
set(MUJOCO_LIB_FILE "")
if(Z2C_WITH_MUJOCO)
    foreach(_mj_root "${Z2C_MUJOCO_ROOT}" "${CMAKE_CURRENT_SOURCE_DIR}/libs/mujoco")
        if(_mj_root AND EXISTS "${_mj_root}/include/mujoco/mujoco.h" AND EXISTS "${_mj_root}/lib/libmujoco.so")
            set(MUJOCO_INC_DIR "${_mj_root}/include")
            set(MUJOCO_LIB_FILE "${_mj_root}/lib/libmujoco.so")
            get_filename_component(MUJOCO_LIB_DIR "${MUJOCO_LIB_FILE}" DIRECTORY)
            list(APPEND ORT_LINK_DIRS "${MUJOCO_LIB_DIR}")
            break()
        endif()
    endforeach()
endif()
list(REMOVE_DUPLICATES ORT_INC_DIRS)
list(REMOVE_DUPLICATES ORT_LINK_DIRS)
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
)
if(Z2C_HAS_REALSENSE_SDK)
    target_compile_definitions(z2c_hal PUBLIC Z2C_HAS_REALSENSE=1)
    target_link_libraries(z2c_hal PUBLIC realsense2::realsense2)
endif()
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
    "${Z2C_ONNXRUNTIME_LIB}"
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

add_executable(bench_cad_pose_6dof tools/bench_cad_pose_6dof.cpp)
target_link_libraries(bench_cad_pose_6dof PRIVATE z2c_engine)
set_target_properties(bench_cad_pose_6dof PROPERTIES BUILD_RPATH "${Z2C_RUNTIME_RPATH}" INSTALL_RPATH "${Z2C_RUNTIME_RPATH}")
target_link_options(bench_cad_pose_6dof PRIVATE "-Wl,--disable-new-dtags")
z2c_apply_simd(bench_cad_pose_6dof)

if(MUJOCO_LIB_FILE)
    add_executable(bench_mujoco_perception tools/bench_mujoco_perception.cpp)
    target_link_libraries(bench_mujoco_perception PRIVATE z2c_engine)
    set_target_properties(bench_mujoco_perception PROPERTIES BUILD_RPATH "${Z2C_RUNTIME_RPATH}" INSTALL_RPATH "${Z2C_RUNTIME_RPATH}")
    target_link_options(bench_mujoco_perception PRIVATE "-Wl,--disable-new-dtags")
    z2c_apply_simd(bench_mujoco_perception)
endif()

# ─── Automated Unit & Architecture Tests ─────────────────────────────────────
if(Z2C_BUILD_TESTS)
    enable_testing()
    add_executable(z2c_unit_tests tests/z2c_unit_tests.cpp)
    target_link_libraries(z2c_unit_tests PRIVATE z2c_engine z2c_cad)
    set_target_properties(z2c_unit_tests PROPERTIES BUILD_RPATH "${Z2C_RUNTIME_RPATH}" INSTALL_RPATH "${Z2C_RUNTIME_RPATH}")
    target_link_options(z2c_unit_tests PRIVATE "-Wl,--disable-new-dtags")
    z2c_apply_simd(z2c_unit_tests)

    add_test(NAME z2c_unit_tests COMMAND z2c_unit_tests --unit-only)
    set_tests_properties(z2c_unit_tests PROPERTIES LABELS "unit" TIMEOUT 30)

    add_test(NAME z2c_cad_pose_6dof_bench COMMAND bench_cad_pose_6dof --assert-gates)
    set_tests_properties(z2c_cad_pose_6dof_bench PROPERTIES LABELS "unit;benchmark" TIMEOUT 60)

    if(MUJOCO_LIB_FILE)
        add_test(
            NAME z2c_mujoco_perception_bench
            COMMAND bench_mujoco_perception --assert-gates --max-track-t-mm 4.0 --max-track-r-deg 2.5
        )
        set_tests_properties(z2c_mujoco_perception_bench PROPERTIES LABELS "unit;benchmark;mujoco" TIMEOUT 60)
    endif()

    add_test(
        NAME z2c_replay_integration_tests
        COMMAND z2c_unit_tests --integration-only
        WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
    )
    set_tests_properties(z2c_replay_integration_tests PROPERTIES LABELS "integration" TIMEOUT 120 SKIP_RETURN_CODE 77)

    if(_Z2C_ORT_PY AND EXISTS "${_Z2C_ORT_PY}")
        add_test(
            NAME z2c_python_recon_tests
            COMMAND "${_Z2C_ORT_PY}" -m unittest discover -s "${CMAKE_CURRENT_SOURCE_DIR}/tests" -p "test_*.py" -v
            WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
        )
        set_tests_properties(z2c_python_recon_tests PROPERTIES LABELS "python" TIMEOUT 90)
    else()
        message(WARNING "Zero2CAD: Python interpreter not found; z2c_python_recon_tests not registered")
    endif()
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
    set_target_properties(Zero2CADStudio PROPERTIES
        AUTOMOC ON
        AUTOUIC ON
        AUTORCC ON
        BUILD_RPATH "${Z2C_RUNTIME_RPATH}"
        INSTALL_RPATH "${Z2C_RUNTIME_RPATH}"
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
    target_link_options(Zero2CADStudio PRIVATE "-Wl,--disable-new-dtags")
    z2c_apply_simd(Zero2CADStudio)
endif()
