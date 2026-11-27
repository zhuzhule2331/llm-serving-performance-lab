cmake_minimum_required(VERSION 3.16)
project(qwen3vl_single_gpu_inference LANGUAGES CXX CUDA)

# This is a release-candidate build description added during packaging.
# The historical artifacts were built with ad-hoc nvcc commands; this file
# makes the native ABI reproducible without claiming a historical CMake build.
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

if(CMAKE_VERSION VERSION_GREATER_EQUAL 3.17)
  set(CMAKE_CUDA_STANDARD 17)
  set(CMAKE_CUDA_STANDARD_REQUIRED ON)
else()
  # CMake 3.16 does not know the CUDA17 dialect flag; pass it explicitly.
  set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -std=c++17")
endif()

if(CMAKE_VERSION VERSION_GREATER_EQUAL 3.18)
  set(CMAKE_CUDA_ARCHITECTURES 86)
else()
  # CMake 3.16 does not expose CMAKE_CUDA_ARCHITECTURES.
  set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -gencode arch=compute_86,code=sm_86")
endif()

option(QWEN3VL_BUILD_CUTLASS "Build the optional CUTLASS INT8 bridge" OFF)
option(QWEN3VL_BUILD_LEGACY "Build the historical V6 comparison libraries" OFF)

add_library(w8_backend SHARED kernels/cuda/w8_backend.cu)
add_library(w8_v7 SHARED kernels/cuda/w8_v7.cu)
add_library(w8_v6c SHARED repro/cuda/w8_v6c.cu)

# Keep the exact library names required by repro/abi.py.
set_target_properties(w8_backend PROPERTIES OUTPUT_NAME w8_backend)
set_target_properties(w8_v7 PROPERTIES OUTPUT_NAME w8_v7)
set_target_properties(w8_v6c PROPERTIES OUTPUT_NAME w8_v6c)

if(QWEN3VL_BUILD_LEGACY)
  add_library(w8_v6 SHARED repro/cuda/w8_v6.cu)
  add_library(w8_v6b SHARED repro/cuda/w8_v6b.cu)
  add_library(w8_v6d SHARED repro/cuda/w8_v6d.cu)
  add_library(w8_v6e SHARED repro/cuda/w8_v6e.cu)
endif()

if(QWEN3VL_BUILD_CUTLASS)
  find_path(CUTLASS_INCLUDE_DIR
    NAMES cutlass/cutlass.h
    HINTS ${CUTLASS_INCLUDE_DIR_HINT}
    DOC "Pinned CUTLASS include directory containing cutlass/cutlass.h")
  if(NOT CUTLASS_INCLUDE_DIR)
    message(FATAL_ERROR
      "Set CUTLASS_INCLUDE_DIR to a pinned CUTLASS include directory, or leave QWEN3VL_BUILD_CUTLASS=OFF")
  endif()
  add_library(cutlass_int8 SHARED kernels/cutlass/cutlass_bridge.cu)
  target_include_directories(cutlass_int8 PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/kernels/cutlass
    ${CUTLASS_INCLUDE_DIR})
endif()

message(STATUS "Native targets: w8_backend, w8_v7, w8_v6c"
  "; CUTLASS=${QWEN3VL_BUILD_CUTLASS}; legacy=${QWEN3VL_BUILD_LEGACY}")
