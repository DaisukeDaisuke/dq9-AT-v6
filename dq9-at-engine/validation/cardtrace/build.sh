#!/usr/bin/env bash
# Build an observational v9 clone from the original standalone v9 distribution.
# The two full source files next to this script replace their v9 counterparts.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$1" && pwd) # extracted desmume directory from dq9-headless-v9-dst-movie.zip
BUILD=${BUILD_DIR:-"$ROOT/.movie-build"}
mkdir -p "$BUILD/core"
if [[ ! -f "$BUILD/core/desmume/src/MMU.h" ]]; then
  tar xzf "$ROOT/corresponding-source/desmume-535f676.tar.gz" -C "$BUILD/core" --strip-components=1
fi
cp "$HERE/armcpu.cpp" "$BUILD/core/desmume/src/armcpu.cpp"
cp "$HERE/runner.cpp" "$ROOT/movie-native/runner.cpp"
BUILD_DIR="$BUILD" JOBS=${JOBS:-5} bash "$ROOT/movie-native/build.sh"