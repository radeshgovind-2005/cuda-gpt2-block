#!/bin/bash
# PR 0.5 proof: break the GELU kernel on purpose and check the hardened test
# catches it. Runs on the node (job.sh neg). Works in a temporary copy of the
# repo, so the broken kernels are never written to the real source tree.
# The broken file has only version 1, so the test runs with --gtest_filter='*V1'.
# Each case prints "expect X, got Y" and the script exits 1 if any differ.
set -uo pipefail
cd "$(dirname "$0")/.."
tmp=$(mktemp -d /tmp/neg.XXXXXX)
trap 'rm -rf "$tmp"' EXIT
rsync -a --exclude '/build*/' --exclude '/bin*/' --exclude '/results/' . "$tmp/"
cd "$tmp"
cp src/project/gelu_forward.cu gelu.orig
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
  ./bin/gelu_forward_test --gtest_filter='*V1' 2>&1 | grep -E 'FAIL|Failure|Value of|Actual|Which is|count_nonfinite|sync_ok|OK \]|PASSED|FAILED  \]' | head -12
  local got=PASS; ./bin/gelu_forward_test --gtest_filter='*V1' > /dev/null 2>&1 || got=FAIL
  echo "### case $1: expect $3, got $got"
  [ "$got" = "$3" ] || fails=1
}

check_case correct   check PASS 256  "$CORRECT"
check_case empty     time  FAIL 256  ""
check_case nan       time  FAIL 256  'int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < N) out[i] = NAN;'
check_case zeros     time  FAIL 256  'int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < N) out[i] = 0.0f;'
check_case block2048 time  FAIL 2048 "$CORRECT"
check_case block2048 check FAIL 2048 "$CORRECT"

# block_forward: compute the last residual add only on the warm-up pass, so
# the timed passes leave the output wrong. The NaN fill after the warm-up
# must catch it. (Needs the real kernels; first meaningful in PR 4.)
cp gelu.orig src/project/gelu_forward.cu
last='    residual_forward_stream(p.v_resid, b.resid2, b.resid1, b.ffn2_out, ROWS * C, s0);'
grep -qF "$last" src/assemble/block_forward.cu || { echo "### block case: anchor line not found"; fails=1; }
broken='    { static int pass = 0; if (pass++ == 0) residual_forward_stream(p.v_resid, b.resid2, b.resid1, b.ffn2_out, ROWS * C, s0); }'
# Plain-text replace (no regex, so "*" in the line is literal).
awk -v a="$last" -v b="$broken" '$0 == a { print b; next } { print }' src/assemble/block_forward.cu > bf.tmp && mv bf.tmp src/assemble/block_forward.cu
grep -qF "$broken" src/assemble/block_forward.cu || { echo "### block case: edit not applied"; fails=1; }
if cmake --build build-time --target block_forward > neg-block.log 2>&1; then
  echo "### case block_skip_last_residual (bin-time)"
  ./bin/block_forward 1 gpu
  got=PASS; ./bin/block_forward 1 gpu > /dev/null 2>&1 || got=FAIL
  echo "### case block_skip_last_residual: expect FAIL, got $got"
  [ "$got" = FAIL ] || fails=1
  # Same broken pass on variant 4 (PR 12): three non-blocking streams. Catches a
  # NaN fill that is not ordered before the timed passes on s0.
  # FAIL must come from the NaN check, not from a crash or a capture error.
  got=PASS; ./bin/block_forward 1 gpu 4 > neg-v4.log 2>&1 || got=FAIL
  grep -q 'non-finite' neg-v4.log || got="$got (but no non-finite message)"
  echo "### case block_skip_last_residual variant 4: expect FAIL, got $got"
  [ "$got" = FAIL ] || fails=1
  # And on variant 5 (PR 13): the graph is captured from the second call of
  # the pass, which skips the residual, so every replay must leave NaN behind.
  got=PASS; ./bin/block_forward 1 gpu 5 > neg-v5.log 2>&1 || got=FAIL
  grep -q 'non-finite' neg-v5.log || got="$got (but no non-finite message)"
  echo "### case block_skip_last_residual variant 5: expect FAIL, got $got"
  [ "$got" = FAIL ] || fails=1
else echo "### block case: BUILD FAILED"; fails=1; fi

echo "### negatives done, mismatches: $fails"
exit $fails
