#!/bin/bash
# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 pirelli20062
# Fetches DynamoRIO from GitHub and builds it from source.
#   build_dynamorio.sh <dest dir> [git tag]
# Result: <dest>/dynamorio-build (usable as -DDynamoRIO_DIR=<dest>/dynamorio-build/cmake)
#
# Only the core, the extensions and the tools needed to run clients are built
# (no tests, docs or samples).  The drsyms extension needs the elfutils git
# submodule, which is fetched from sourceware.org.
set -euo pipefail
DEST=$1
TAG=${2:-release_11.3.0-1}
SRC="$DEST/dynamorio"
BLD="$DEST/dynamorio-build"
if [ ! -d "$SRC/.git" ]; then
  git clone --depth 1 --branch "$TAG" --recurse-submodules --shallow-submodules \
      https://github.com/DynamoRIO/dynamorio.git "$SRC"
fi
# Wine/PortProton support: emulate app arch_prctl(ARCH_SET_GS/GET_GS)
PATCH="$(cd "$(dirname "$0")" && pwd)/../patches/dynamorio-11.3-avx2_to_avx1.patch"
if [ -f "$PATCH" ] && ! grep -q "avx2_to_avx1 patch" "$SRC/core/unix/os.c"; then
  git -C "$SRC" apply "$PATCH"
fi
if [ ! -f "$BLD/cmake/DynamoRIOConfig.cmake" ]; then
  cmake -S "$SRC" -B "$BLD" -G Ninja -DCMAKE_BUILD_TYPE=Release \
        -DBUILD_TESTS=OFF -DBUILD_DOCS=OFF -DBUILD_SAMPLES=OFF
  cmake --build "$BLD" -j "$(nproc)"
fi
echo "DynamoRIO built in $BLD"
