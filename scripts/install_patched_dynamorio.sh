#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 pirelli20062
# Installs the patched libdynamorio.so (patches/dynamorio-11.3-avx2_to_avx1.patch)
# into a DynamoRIO 11.3.0 binary release.  Needed for Wine/PortProton: stock
# DynamoRIO loses the thread when Wine sets the GS base with arch_prctl.
#
#   scripts/install_patched_dynamorio.sh <DynamoRIO dir> [patched libdynamorio.so]
#
# The original is kept as libdynamorio.so.orig; run with --restore to put it back.
set -euo pipefail
DR=${1:?DynamoRIO directory (e.g. third_party/DynamoRIO-Linux-11.3.0-1)}
here=$(cd "$(dirname "$0")" && pwd)
LIB=${2:-$here/../prebuilt/dynamorio/libdynamorio.so}
dst="$DR/lib64/release/libdynamorio.so"
[[ -f "$dst" ]] || { echo "not a DynamoRIO 64-bit release: $dst missing" >&2; exit 1; }
if [[ "$LIB" == "--restore" || "${2:-}" == "--restore" ]]; then
    [[ -f "$dst.orig" ]] || { echo "no $dst.orig" >&2; exit 1; }
    mv -f "$dst.orig" "$dst"
    echo "restored original $dst"
    exit 0
fi
[[ -f "$LIB" ]] || { echo "patched library not found: $LIB" >&2; exit 1; }
[[ -f "$dst.orig" ]] || cp -p "$dst" "$dst.orig"
cp -f "$LIB" "$dst"
echo "installed patched $dst (original: $dst.orig)"
