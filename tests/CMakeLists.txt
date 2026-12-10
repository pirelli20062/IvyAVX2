# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 pirelli20062
# Test programs are built for Haswell on purpose: they must contain the
# instructions the client translates.
find_package(Python3 REQUIRED COMPONENTS Interpreter)

# Reference executor. Empty = run natively (requires an AVX2 host).  On the
# Ivy Bridge target use Intel SDE:  -DA2A_REF_CMD="sde64 -hsw --"
set(A2A_REF_CMD "" CACHE STRING "Command prefix that provides AVX2 semantics for the reference run")
set(A2A_DRRUN "${DynamoRIO_DIR}/../bin64/drrun" CACHE FILEPATH "drrun executable")
set(A2A_CLIENT $<TARGET_FILE:avx2_to_avx1>)

set(GEN ${CMAKE_CURRENT_BINARY_DIR}/gen)
add_custom_command(
  OUTPUT ${GEN}/tests_gen.S ${GEN}/tests_tab.c ${GEN}/fmaref_gen.S ${GEN}/fmaref_tab.c
  COMMAND ${CMAKE_COMMAND} -E make_directory ${GEN}
  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/gen_tests.py ${GEN}
  DEPENDS gen_tests.py
  COMMENT "Generating instruction tests")

set(TEST_CFLAGS -O2 -Wall -Wextra)
add_executable(t_main harness.c ${GEN}/tests_gen.S ${GEN}/tests_tab.c)
add_executable(t_fmaref harness.c ${GEN}/fmaref_gen.S ${GEN}/fmaref_tab.c)
add_executable(t_fault fault_test.c)
add_executable(t_mt mt_test.c)
add_executable(t_cpuid cpuid_test.c)
add_executable(t_loop loop_test.c)
foreach(t t_main t_fmaref t_fault t_mt t_cpuid t_loop)
  target_include_directories(${t} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
  target_compile_options(${t} PRIVATE ${TEST_CFLAGS})
endforeach()
target_compile_options(t_fault PRIVATE -O1)
find_package(Threads REQUIRED)
target_link_libraries(t_mt Threads::Threads)

set(CMP ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/run_compare.py "--ref=${A2A_REF_CMD}")
# -verify aborts if any instruction unsupported on Ivy Bridge survives in a
# block; -cpuid_mode mask makes libc itself take its non-AVX2 paths on newer
# hosts (a no-op on the real target).
set(RUN "${A2A_DRRUN} -c ${A2A_CLIENT} -verify -cpuid_mode mask")

function(a2a_insn_test name copts)
  add_test(NAME ${name}
    COMMAND ${CMP} --run "${RUN} ${copts} --" --bin $<TARGET_FILE:t_main> ${ARGN})
endfunction()

# integer SIMD, BMI/ADX/MOVBE/LZCNT, gathers, random blocks: bit-exact
a2a_insn_test(insn_default "" --exclude vf)
a2a_insn_test(insn_liveness_abi "-liveness abi" --exclude vf)
a2a_insn_test(insn_liveness_none "-liveness none" --exclude vf)
a2a_insn_test(insn_conservative "-no_hi_cache -no_lazy_spill -no_inplace" --exclude vf)
a2a_insn_test(insn_traces "" --exclude vf --vectors 80 --filter seq)
# tiny blocks: almost every rewritten instruction ends a fall-through block
add_test(NAME insn_tiny_blocks
  COMMAND ${CMP} --run "${A2A_DRRUN} -max_bb_instrs 3 -c ${A2A_CLIENT} -verify -cpuid_mode mask --"
          --bin $<TARGET_FILE:t_main> --filter seq)
# FMA exact mode: bit-exact against hardware/SDE, all rounding modes, FTZ, DAZ
a2a_insn_test(fma_exact "-fma_mode exact" --filter vf)
foreach(m 3f80 5f80 7f80 9f80 1fc0 ffc0)
  a2a_insn_test(fma_exact_mxcsr_${m} "-fma_mode exact" --filter vf --vectors 8 --mxcsr ${m})
endforeach()
# FMA fast mode: bit-exact against the VMUL+VADD reference binary
add_test(NAME fma_fast
  COMMAND ${CMP} --run "${RUN} --" --bin $<TARGET_FILE:t_main>
          --ref-bin $<TARGET_FILE:t_fmaref> --filter vf --canon)
add_test(NAME fma_fast_inplace_off
  COMMAND ${CMP} --run "${RUN} -no_inplace -liveness abi --" --bin $<TARGET_FILE:t_main>
          --ref-bin $<TARGET_FILE:t_fmaref> --filter vf --canon)

add_test(NAME fault_precision
  COMMAND ${CMAKE_COMMAND} -DREF=${A2A_REF_CMD} -DRUN=${RUN}\ -fma_mode\ exact
          -DBIN=$<TARGET_FILE:t_fault> -P ${CMAKE_CURRENT_SOURCE_DIR}/diff_run.cmake)
foreach(v default abi)
  if(v STREQUAL "abi")
    set(lopt "\ -liveness\ abi")
  else()
    set(lopt "")
  endif()
  add_test(NAME loops_${v}
    COMMAND ${CMAKE_COMMAND} -DREF=${A2A_REF_CMD} -DRUN=${RUN}${lopt}
            -DBIN=$<TARGET_FILE:t_loop> -P ${CMAKE_CURRENT_SOURCE_DIR}/diff_run.cmake)
endforeach()
add_test(NAME loops_no_park
  COMMAND ${CMAKE_COMMAND} -DREF=${A2A_REF_CMD} -DRUN=${RUN}\ -no_loop_park
          -DBIN=$<TARGET_FILE:t_loop> -P ${CMAKE_CURRENT_SOURCE_DIR}/diff_run.cmake)
add_test(NAME threads_signals_fork
  COMMAND ${CMAKE_COMMAND} -DREF=${A2A_REF_CMD} -DRUN=${RUN} -DBIN=$<TARGET_FILE:t_mt>
          -P ${CMAKE_CURRENT_SOURCE_DIR}/diff_run.cmake)
add_test(NAME cpuid_spoof
  COMMAND ${A2A_DRRUN} -c ${A2A_CLIENT} -cpuid_mode spoof -- $<TARGET_FILE:t_cpuid>)
set_tests_properties(cpuid_spoof PROPERTIES PASS_REGULAR_EXPRESSION
  "avx=1 fma=1 movbe=1 f16c=1 avx2=1 bmi1=1 bmi2=1 lzcnt=1 avx512f=0 sha=0 vaes=0 leaf7.1=zero flags_preserved=yes")
add_test(NAME cpuid_mask
  COMMAND ${A2A_DRRUN} -c ${A2A_CLIENT} -cpuid_mode mask -- $<TARGET_FILE:t_cpuid>)
set_tests_properties(cpuid_mask PROPERTIES PASS_REGULAR_EXPRESSION
  "avx=1 fma=0 movbe=0 f16c=1 avx2=0 bmi1=0 bmi2=0 lzcnt=0 avx512f=0 sha=0 vaes=0 leaf7.1=zero flags_preserved=yes")

# Random single-block loops with all 16 ymm live (register-allocator stress).
foreach(seed 2 7)
  set(FZ ${CMAKE_CURRENT_BINARY_DIR}/fuzz${seed})
  add_custom_command(
    OUTPUT ${FZ}/fuzz_gen.S ${FZ}/fuzz_tab.c
    COMMAND ${CMAKE_COMMAND} -E make_directory ${FZ}
    COMMAND ${CMAKE_COMMAND} -E env FZ_MAXLEN=70
            ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/gen_fuzz_loops.py ${FZ} 300 ${seed}
    DEPENDS gen_fuzz_loops.py
    COMMENT "Generating loop fuzzer (seed ${seed})")
  add_executable(t_fuzz${seed} fuzz_main.c ${FZ}/fuzz_gen.S ${FZ}/fuzz_tab.c)
  foreach(v default none)
    if(v STREQUAL "none")
      set(fopt "\ -liveness\ none")
    else()
      set(fopt "")
    endif()
    add_test(NAME fuzz_loops_${seed}_${v}
      COMMAND ${CMAKE_COMMAND} -DREF=${A2A_REF_CMD} -DRUN=${RUN}${fopt}
              -DBIN=$<TARGET_FILE:t_fuzz${seed}> -P ${CMAKE_CURRENT_SOURCE_DIR}/diff_run.cmake)
  endforeach()
endforeach()

# A hang (e.g. a broken internal loop) must fail the test instead of blocking.
get_property(a2a_all_tests DIRECTORY PROPERTY TESTS)
set_tests_properties(${a2a_all_tests} PROPERTIES TIMEOUT 180)
