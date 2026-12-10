#!/bin/bash
# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 pirelli20062
# One-command build of DynamoRIO + the avx2_to_avx1 client + tests.
#
#   ./build.sh                 build DynamoRIO from source (GitHub), then the client
#   ./build.sh --dr-prebuilt   download the official DynamoRIO binary release instead
#   ./build.sh --dr <dir>      use an existing DynamoRIO build/release directory
#   ./build.sh --test          additionally run ctest
#   ./build.sh --ref "sde64 -hsw --"   reference executor for the tests (needed on
#                              hosts without AVX2, i.e. on the Ivy Bridge target)
#   ./build.sh --debug         Debug build of the client (assertions, -O0)
#
# Kubuntu/Ubuntu prerequisites:
#   sudo apt install build-essential cmake ninja-build git python3 python3-pip \
#        zlib1g-dev libunwind-dev libsnappy-dev liblz4-dev
#   pip install --user capstone        # only for tools/avx2scan.py
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
DR_TAG=${DR_TAG:-release_11.3.0-1}
DR_VER=${DR_VER:-11.3.0}
MODE=source; DR_DIR=""; RUN_TESTS=0; REF=""; BTYPE=Release
while [ $# -gt 0 ]; do
  case "$1" in
    --dr-prebuilt) MODE=prebuilt ;;
    --dr) MODE=existing; DR_DIR=$2; shift ;;
    --test) RUN_TESTS=1 ;;
    --ref) REF=$2; shift ;;
    --debug) BTYPE=Debug ;;
    -h|--help) sed -n 2,16p "$0"; exit 0 ;;
    *) echo "unknown option $1" >&2; exit 2 ;;
  esac
  shift
done
JOBS=$(nproc)
mkdir -p "$HERE/third_party"

case $MODE in
  source)
    "$HERE/scripts/build_dynamorio.sh" "$HERE/third_party" "$DR_TAG"
    DR_DIR="$HERE/third_party/dynamorio-build" ;;
  prebuilt)
    DR_DIR="$HERE/third_party/DynamoRIO-Linux-${DR_TAG#release_}"
    if [ ! -d "$DR_DIR" ]; then
      URL="https://github.com/DynamoRIO/dynamorio/releases/download/$DR_TAG/DynamoRIO-Linux-$DR_VER.tar.gz"
      echo "== downloading $URL"
      curl -fL "$URL" -o "$HERE/third_party/dr.tar.gz"
      tar -xzf "$HERE/third_party/dr.tar.gz" -C "$HERE/third_party"
      rm -f "$HERE/third_party/dr.tar.gz"
    fi ;;
esac
[ -f "$DR_DIR/cmake/DynamoRIOConfig.cmake" ] || { echo "no DynamoRIO at $DR_DIR" >&2; exit 1; }

echo "== building avx2_to_avx1 ($BTYPE) against $DR_DIR"
cmake -S "$HERE" -B "$HERE/build" -G Ninja -DCMAKE_BUILD_TYPE=$BTYPE \
      -DDynamoRIO_DIR="$DR_DIR/cmake" -DA2A_REF_CMD="$REF"
cmake --build "$HERE/build" -j "$JOBS"

DRRUN="$DR_DIR/bin64/drrun"
cat > "$HERE/build/a2a-run" <<EOF
#!/bin/bash
# Convenience wrapper:  a2a-run [client options] -- program [args]
exec "$DRRUN" -c "$HERE/build/libavx2_to_avx1.so" "\$@"
EOF
chmod +x "$HERE/build/a2a-run"
echo "== done: $HERE/build/libavx2_to_avx1.so"
echo "   run:  $DRRUN -c $HERE/build/libavx2_to_avx1.so [options] -- ./program"

if [ $RUN_TESTS = 1 ]; then
  if [ -z "$REF" ] && ! grep -qw avx2 /proc/cpuinfo; then
    echo "!! this CPU has no AVX2: the tests need a reference executor," >&2
    echo "   e.g.  ./build.sh --test --ref \"sde64 -hsw --\"" >&2
    exit 1
  fi
  (cd "$HERE/build" && ctest --output-on-failure -j "$JOBS")
fi
