#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 pirelli20062
# Measures DynamoRIO option sets on THIS machine with bench/mtbench (indirect
# calls, returns, qsort; one worker per CPU by default) - the kind of code where
# DynamoRIO loses most - so the fastest set can then be checked on Geekbench.
#
#   scripts/dr_tune.sh [threads] [rounds]
#
# Needs the patched libdynamorio.so (scripts/install_patched_dynamorio.sh) for
# the -unsafe_ignore_eflags lines.  Prints the best of 3 runs per option set.
set -u
here=$(cd "$(dirname "$(readlink -f "$0")")" && pwd)
root=$(dirname "$here")
drrun=""
for d in "$root"/third_party/DynamoRIO-*/bin64/drrun; do [[ -x "$d" ]] && drrun=$d && break; done
[[ -n "$drrun" ]] || { echo "drrun not found under third_party/" >&2; exit 1; }
nt=${1:-$(nproc)}
rounds=${2:-2}
mtb="$root/prebuilt/mtbench"
if [[ ! -x "$mtb" ]]; then
    mtb=/tmp/a2a_mtbench
    gcc -O2 -march=native -pthread -o "$mtb" "$root/bench/mtbench.c" || exit 1
fi

best() {
    local b=999999 t
    for i in 1 2 3; do
        t=$("$@" "$nt" "$rounds" 2>/dev/null)
        [[ -z "$t" ]] && t=999999
        b=$(echo "if ($t < $b) $t else $b" | bc)
    done
    echo "$b"
}

printf "%-75s %10s\n" "configuration ($nt threads)" "ms"
printf "%-75s %10s\n" "native" "$(best "$mtb")"
U="-unsafe_ignore_eflags"
while IFS= read -r opts; do
    # shellcheck disable=SC2086
    printf "%-75s %10s\n" "[$opts]" "$(best "$drrun" $opts -- "$mtb")"
done <<EOF
-no_enable_reset
-no_enable_reset $U
-no_enable_reset $U -shared_bb_ibt_tables -shared_trace_ibt_tables
-no_enable_reset $U -shared_bb_ibt_tables -shared_trace_ibt_tables -shared_ibt_table_bb_init 14 -shared_ibt_table_trace_init 14
-no_enable_reset $U -private_trace_ibl_targets_init 12 -private_bb_ibl_targets_init 12
-no_enable_reset $U -trace_threshold 20
-no_enable_reset $U -disable_traces
-no_enable_reset $U -thread_private
EOF
