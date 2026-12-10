#!/bin/bash
# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 pirelli20062
# Micro-benchmark matrix.  Usage: run_bench.sh <drrun> <libavx2_to_avx1.so> [seconds]
# Optional: SDE="sde64 -hsw --" adds the Intel SDE column.
set -e
DRRUN=$1; CLIENT=$2; SECS=${3:-0.5}
HERE=$(cd "$(dirname "$0")" && pwd)
run() { echo "### $1"; shift; "$@" "" "$SECS" | sed 's/ (checksum.*//'; }
run "native AVX1 rebuild (baseline)" "$HERE/bench_avx1"
grep -qw avx2 /proc/cpuinfo && run "native AVX2 (host has AVX2)" "$HERE/bench_avx2"
run "DynamoRIO without client, AVX1 build (pure DBT overhead)" "$DRRUN" -- "$HERE/bench_avx1"
run "client, -fma_mode fast" "$DRRUN" -c "$CLIENT" -- "$HERE/bench_avx2"
run "client, -fma_mode fast -liveness abi" "$DRRUN" -c "$CLIENT" -liveness abi -- "$HERE/bench_avx2"
run "client, -fma_mode exact -liveness abi" "$DRRUN" -c "$CLIENT" -fma_mode exact -liveness abi -- "$HERE/bench_avx2"
if [ -n "$SDE" ]; then run "Intel SDE" $SDE "$HERE/bench_avx2"; fi
