#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 pirelli20062
# Splits the slowdown of a translated program into its parts by running the
# same workload in four configurations:
#
#   1. native         the non-AVX2 build of the program, no DynamoRIO
#   2. DR only        the same build under DynamoRIO without a client
#                     -> cost of DynamoRIO itself (code cache, indirect branches)
#   3. client idle    the same build under the client with -cpuid_mode native
#                     -> cost of the client's infrastructure (almost nothing to translate)
#   4. translated     the AVX2 build under the client
#                     -> cost of translating AVX2/FMA/BMI
#
# Usage:
#   scripts/where_time_goes.sh <drrun> <client.so> "<native cmd>" "<avx2 cmd>" [extra client options]
# Example (Geekbench; each run prints its scores):
#   scripts/where_time_goes.sh third_party/DynamoRIO-Linux-11.3.0-1/bin64/drrun \
#       build/libavx2_to_avx1.so "./geekbench_x86_64" "./geekbench_avx2" "-cpuid_mode spoof"
#
# Output lines containing "Score" (Geekbench) are kept; for other programs the
# wall time of each run is printed.  Run on an otherwise idle machine.
set -u
DRRUN=${1:?drrun}
CLIENT=${2:?client.so}
NATIVE=${3:?native command}
AVX2=${4:?avx2 command}
EXTRA=${5:-}
DROPT="-no_enable_reset"

run() {
    local label=$1
    shift
    local t0 t1
    t0=$(date +%s.%N)
    # shellcheck disable=SC2068
    "$@" 2>&1 | grep -iE "score" | sed "s/^/  /"
    t1=$(date +%s.%N)
    printf "%-14s wall %.1f s\n" "$label" "$(echo "$t1 - $t0" | bc)"
}

echo "== 1. native"
# shellcheck disable=SC2086
run native $NATIVE
echo "== 2. DynamoRIO only"
# shellcheck disable=SC2086
run "DR only" "$DRRUN" $DROPT -- $NATIVE
echo "== 3. client, nothing to translate"
# shellcheck disable=SC2086
run "client idle" "$DRRUN" $DROPT -c "$CLIENT" -cpuid_mode native -- $NATIVE
echo "== 4. AVX2 build translated"
# shellcheck disable=SC2086
run translated "$DRRUN" $DROPT -c "$CLIENT" $EXTRA -- $AVX2
