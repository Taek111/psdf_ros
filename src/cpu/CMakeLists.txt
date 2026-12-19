# Standalone build so that Noetic can keep its own compiler and C++ standard.
cmake_minimum_required(VERSION 3.19)
project(psdf_cpu_backends LANGUAGES CXX)
find_package(Python3 REQUIRED COMPONENTS Interpreter Development.Module)
execute_process(COMMAND "${Python3_EXECUTABLE}" -c
    "import pathlib, torch; print(pathlib.Path(torch.__file__).parent / 'include')"
    OUTPUT_VARIABLE TORCH_INCLUDE OUTPUT_STRIP_TRAILING_WHITESPACE COMMAND_ERROR_IS_FATAL ANY)
if(NOT EXISTS "${TORCH_INCLUDE}/pybind11/numpy.h")
    message(FATAL_ERROR "Missing pybind11 headers in PyTorch for ${Python3_EXECUTABLE}")
endif()

# Match the FP32 Muli revision in psdf_mpc/benchmarks/gjk_muli.
include(FetchContent)
set(MULI_COMMIT 9b4d4193646c69c03c73a8b4d08999556e31d0de)
if(POLICY CMP0135)
    cmake_policy(SET CMP0135 NEW)
endif()
FetchContent_Declare(muli
    URL https://codeload.github.com/Sopiro/Muli/tar.gz/${MULI_COMMIT}
    URL_HASH SHA256=d4f1be082bd8341300aa14032db3a9815181e71c349eaf7d5facbcd021d8f691
    SOURCE_SUBDIR no_demo_or_engine)
FetchContent_MakeAvailable(muli)

Python3_add_library(_psdf_cpu MODULE WITH_SOABI psdf_cpu.cpp)
target_compile_options(_psdf_cpu PRIVATE $<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-ffp-contract=off>)

Python3_add_library(_gjk_muli32 MODULE WITH_SOABI gjk_muli.cpp
    ${muli_SOURCE_DIR}/src/util/math.cpp
    ${muli_SOURCE_DIR}/src/geometry/geometry.cpp
    ${muli_SOURCE_DIR}/src/geometry/circle_shape.cpp
    ${muli_SOURCE_DIR}/src/geometry/polygon_shape.cpp
    ${muli_SOURCE_DIR}/src/geometry/raycast.cpp
    ${muli_SOURCE_DIR}/src/collision/collision.cpp
    ${muli_SOURCE_DIR}/src/collision/simplex.cpp
    ${muli_SOURCE_DIR}/src/collision/polytope.cpp)
target_compile_definitions(_gjk_muli32 PRIVATE MODULE_NAME=_gjk_muli32 MULI_COMMIT="${MULI_COMMIT}")
target_include_directories(_gjk_muli32 PRIVATE "${muli_SOURCE_DIR}/include")

foreach(target _psdf_cpu _gjk_muli32)
    target_include_directories(${target} PRIVATE "${TORCH_INCLUDE}")
    target_compile_features(${target} PRIVATE cxx_std_20)
    set_target_properties(${target} PROPERTIES CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON)
endforeach()
