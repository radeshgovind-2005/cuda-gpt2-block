#!/bin/bash
# Build two trees on the node (run by job.sh):
#   bin-check/  built with -DCHECK: CUDA_CHECK stops on any CUDA error. Used for correctness.
#   bin-time/   the kit's default flags. Used for timing.
# The kit's CMakeLists.txt always writes binaries to bin/ (a normal set(), so a
# command-line option cannot change it). So we build one tree at a time and copy
# bin/ after each. Deleting bin/ first forces a relink, so a binary can never come
# from the other tree. bin/ ends up holding the timing build, as the kit ships it.
set -euo pipefail
cd "$(dirname "$0")/.."

targets="gelu_forward_test residual_forward_test layernorm_forward_test"
targets="$targets softmax_forward_test attention_forward_test residual_layernorm_forward_test"
targets="$targets block_forward bench_kernels"

build_tree() {
  local name=$1; shift
  rm -rf bin
  cmake -S . -B "build-$name" -DCMAKE_BUILD_TYPE=Release "$@" > "build-$name.log"
  cmake --build "build-$name" -j "$(nproc)" --target $targets >> "build-$name.log"
  rm -rf "bin-$name"
  cp -r bin "bin-$name"
  echo "built bin-$name"
}

build_tree check -DCMAKE_CUDA_FLAGS=-DCHECK -DCMAKE_CXX_FLAGS=-DCHECK
build_tree time
