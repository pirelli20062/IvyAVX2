# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 pirelli20062
# The same kernels at two ISA levels: bench_avx2 runs under the client,
# bench_avx1 is the "native AVX1 rebuild" baseline.
add_executable(bench_avx2 bench.c)
target_compile_options(bench_avx2 PRIVATE -O3 -mavx2 -mfma -mbmi -mbmi2 -mlzcnt -mmovbe)
add_executable(bench_avx1 bench.c)
target_compile_options(bench_avx1 PRIVATE -O3 -mavx)
configure_file(${CMAKE_CURRENT_SOURCE_DIR}/run_bench.sh ${CMAKE_CURRENT_BINARY_DIR}/run_bench.sh COPYONLY)

# Mixed application-like workloads (bench/suite.c): an AVX2 build of ordinary
# C code (BMI2 shifts, ANDN, TZCNT, scalar FMA, 256-bit vectorised loops)
# against the native Ivy Bridge build.
add_executable(suite_haswell suite.c)
target_compile_options(suite_haswell PRIVATE -O2 -march=haswell)
target_link_libraries(suite_haswell m)
add_executable(suite_ivybridge suite.c)
target_compile_options(suite_ivybridge PRIVATE -O2 -march=ivybridge)
target_link_libraries(suite_ivybridge m)
