#!/bin/bash
# PR 0.5 proof: break the GELU kernel on purpose and check the hardened test
# catches it. Runs on the node (job.sh neg). Works in a temporary copy of the
# repo, so the broken kernels are never written to the real source tree.
# Each case prints "expect X, got Y" and the script exits 1 if any differ.
set -uo pipefail
cd "$(dirname "$0")/.."
tmp=$(mktemp -d /tmp/neg.XXXXXX)
trap 'rm -rf "$tmp"' EXIT
rsync -a --exclude '/build*/' --exclude '/bin*/' --exclude '/results/' . "$tmp/"
cd "$tmp"
cmake -S . -B build-check -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_FLAGS=-DCHECK -DCMAKE_CXX_FLAGS=-DCHECK > /dev/null
cmake -S . -B build-time  -DCMAKE_BUILD_TYPE=Release > /dev/null

CORRECT='int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) { float x = inp[i];
      out[i] = 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x))); }'

# write_gelu <block size> <kernel body>
write_gelu() {
  cat > src/project/gelu_forward.cu <<EOF
#include <cuda_runtime.h>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include "project.h"
__global__ static void gelu_forward_kernel(float* out, const float* inp, int N) {
    $2
}
void gelu_forward(const int version, float* d_out, const float* d_inp, const int N) {
    constexpr int block = $1;
    const int grid = (N + block - 1) / block;
    switch (version) {
        case 1: gelu_forward_kernel<<<grid, block>>>(d_out, d_inp, N); break;
        default: std::cerr << "Unknown version number " << version << std::endl; std::exit(1);
    }
    CUDA_CHECK(cudaGetLastError());
}
EOF
}

fails=0
# check_case <name> <tree> <expect PASS|FAIL> <block> <body>
check_case() {
  write_gelu "$4" "$5"
  cmake --build "build-$2" --target gelu_forward_test > "neg-$1.log" 2>&1 || { echo "### $1: BUILD FAILED"; fails=1; return; }
  echo "### case $1 (bin-$2, block $4)"
  ./bin/gelu_forward_test 2>&1 | grep -E 'FAIL|Failure|Value of|Actual|Which is|count_nonfinite|sync_ok|OK \]|PASSED|FAILED  \]' | head -12
  local got=PASS; ./bin/gelu_forward_test > /dev/null 2>&1 || got=FAIL
  echo "### case $1: expect $3, got $got"
  [ "$got" = "$3" ] || fails=1
}

check_case correct   check PASS 256  "$CORRECT"
check_case empty     time  FAIL 256  ""
check_case nan       time  FAIL 256  'int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < N) out[i] = NAN;'
check_case zeros     time  FAIL 256  'int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < N) out[i] = 0.0f;'
check_case block2048 time  FAIL 2048 "$CORRECT"
check_case block2048 check FAIL 2048 "$CORRECT"

echo "### negatives done, mismatches: $fails"
exit $fails
