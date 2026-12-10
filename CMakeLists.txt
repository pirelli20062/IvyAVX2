# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 pirelli20062
cmake_minimum_required(VERSION 3.16)
project(avx2_to_avx1 C CXX ASM)

# -DDynamoRIO_DIR=<dr>/cmake must point at a DynamoRIO build or release.
find_package(DynamoRIO 11.0 REQUIRED)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

add_library(avx2_to_avx1 SHARED
  src/client.cpp
  src/liveness.cpp
  src/temps.cpp
  src/h_simd.cpp
  src/h_fma.cpp
  src/h_gpr.cpp
  src/h_gather.cpp
  src/compat_glibc.c
  src/slowpath.cpp
  src/loops.cpp
  src/softfma.cpp
  src/thunk.S)

# The client itself must run on Ivy Bridge: AVX (VEX encodings avoid SSE/AVX
# transition penalties inside the slow path) but nothing newer.
set(A2A_ISA -mavx -mno-avx2 -mno-fma -mno-bmi -mno-bmi2 -mno-lzcnt -mno-movbe -mtune=ivybridge)
target_compile_options(avx2_to_avx1 PRIVATE
  -O2 -Wall -Wextra -Werror ${A2A_ISA}
  $<$<COMPILE_LANGUAGE:CXX>:-fno-exceptions -fno-rtti -std=c++17>)

configure_DynamoRIO_client(avx2_to_avx1)
use_DynamoRIO_extension(avx2_to_avx1 drmgr)
use_DynamoRIO_extension(avx2_to_avx1 droption)

configure_file(${CMAKE_CURRENT_SOURCE_DIR}/avx2_to_avx1.conf
               ${CMAKE_CURRENT_BINARY_DIR}/avx2_to_avx1.conf COPYONLY)

option(A2A_BUILD_TESTS "Build the test and benchmark programs" ON)
if(A2A_BUILD_TESTS)
  enable_testing()
  add_subdirectory(tests)
  add_subdirectory(bench)
endif()

# Plain C11 without _GNU_SOURCE: see the comment in the file.
set_source_files_properties(src/compat_glibc.c PROPERTIES COMPILE_OPTIONS "-Wno-error;-w;-std=c11;-U_GNU_SOURCE")
