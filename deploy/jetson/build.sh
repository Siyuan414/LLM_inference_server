#!/usr/bin/env bash
# Build serve_chunked for Orin (sm_87). Output: build/serve_chunked
set -euo pipefail
cd "$(dirname "$0")"

export PATH=/usr/local/cuda/bin:$PATH
command -v nvcc >/dev/null || { echo "nvcc not found — run setup_jetson.sh"; exit 1; }

ARCH="${CUDA_ARCH:-87}"
cmake -S server -B build \
      -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_CUDA_COMPILER="$(command -v nvcc)" \
      -DCMAKE_CUDA_ARCHITECTURES="$ARCH"
# One translation unit; nvcc on it peaks at a few GB, so no parallelism needed.
cmake --build build -j1

echo
echo "Built: $(pwd)/build/serve_chunked  (sm_$ARCH)"
