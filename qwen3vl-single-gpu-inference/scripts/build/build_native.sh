#!/usr/bin/env bash
# Build the native release-candidate targets without creating a CUDA context.
# The historical build used ad-hoc nvcc commands; this wrapper is new packaging.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
BUILD_DIR="${BUILD_DIR:-$ROOT/build/cmake}"
cmake -S "$ROOT" -B "$BUILD_DIR" "$@"
cmake --build "$BUILD_DIR" --parallel "${JOBS:-2}"
printf 'native build complete: %s\n' "$BUILD_DIR"
