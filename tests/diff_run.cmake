# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 pirelli20062
# Runs BIN under REF (reference) and under RUN (translator); fails unless the
# standard outputs are identical.  Used via: cmake -DREF=.. -DRUN=.. -DBIN=.. -P
separate_arguments(ref_cmd UNIX_COMMAND "${REF}")
separate_arguments(run_cmd UNIX_COMMAND "${RUN}")
execute_process(COMMAND ${ref_cmd} ${BIN} OUTPUT_VARIABLE ref_out RESULT_VARIABLE ref_rc)
execute_process(COMMAND ${run_cmd} -- ${BIN} OUTPUT_VARIABLE run_out RESULT_VARIABLE run_rc
                ERROR_VARIABLE run_err)
if(NOT ref_rc EQUAL 0)
  message(FATAL_ERROR "reference run failed (${ref_rc})")
endif()
if(NOT run_rc EQUAL 0)
  message(FATAL_ERROR "translated run failed (${run_rc}): ${run_err}")
endif()
if(NOT ref_out STREQUAL run_out)
  file(WRITE ${BIN}.ref.txt "${ref_out}")
  file(WRITE ${BIN}.run.txt "${run_out}")
  message(FATAL_ERROR "outputs differ: diff ${BIN}.ref.txt ${BIN}.run.txt")
endif()
message(STATUS "outputs identical")
