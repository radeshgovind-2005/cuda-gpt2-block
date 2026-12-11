#!/bin/bash
# The OAR job body, run on an alakazam node. Started by scripts/oar.sh.
# Usage: job.sh <test|block|ceilings|neg|measure|ptxas|sass|all>
#   test      run every test in bin-check/ (all of them, then a summary)
#   block     block_forward v1: gpu in bin-check/, gpu in bin-time/, cpu
#   ceilings  measure DRAM/L2 bandwidth and launch cost -> results/ceilings.csv
#   neg       break kernels on purpose; the hardened checks must catch it
#   measure   block_forward K=11 runs -> results/pipeline.csv
#   ptxas     registers / local memory per kernel (nvcc -Xptxas -v)
set -uo pipefail
cd "$(dirname "$0")/.."
mode=${1:-all}

echo "### node $(hostname)  sha $(cat GIT_SHA)  date $(date -Is)  mode $mode"
nvidia-smi -L
scripts/build.sh || { echo "### BUILD FAILED (see build-*.log)"; exit 1; }

status=0
run() { echo "### $*"; "$@"; local rc=$?; echo "### exit $rc"; [ $rc -eq 0 ] || status=1; }

if [ "$mode" = test ] || [ "$mode" = all ]; then
  for t in bin-check/*_test; do run "$t"; done
fi
if [ "$mode" = block ] || [ "$mode" = all ]; then
  run bin-check/block_forward 1 gpu
  run bin-time/block_forward 1 gpu
  run bin-time/block_forward 1 cpu
  run bin-check/block_forward 2 gpu        # two-argument form: must behave as the kit's
  for p in 1 2 3 4 5; do run bin-check/block_forward 1 gpu "$p"; done   # every pipeline variant
fi
if [ "$mode" = ceilings ] || [ "$mode" = all ]; then
  mkdir -p results
  nvcc -O3 -arch=sm_89 tools/probe/ceilings.cu -o bin-time/ceilings \
    && run bin-time/ceilings "$(cat GIT_SHA)" results/ceilings.csv
fi

if [ "$mode" = neg ] || [ "$mode" = all ]; then
  run scripts/negatives.sh
fi

if [ "$mode" = measure ] || [ "$mode" = all ]; then
  run scripts/measure.sh
  # PR 12: the QKV step alone, 1 GEMM vs 3 GEMMs on 1 stream vs on 3 streams.
  nvcc -O3 -arch=sm_89 -Iinclude tools/probe/qkv_streams.cu src/assemble/linear_forward.cu -lcublas \
       -o bin-time/qkv_streams \
    && run bin-time/qkv_streams "$(cat GIT_SHA)" results/qkv.csv
fi
if [ "$mode" = sass ] || [ "$mode" = measure ] || [ "$mode" = all ]; then
  echo "### sass check (v1 kernels: expect some LDG.E = global loads, 0 float4 loads, 0 shuffles)"
  # Mangled names: v1 is "<op>_forward_kernelP..." and vN is "<op>_forward_kernelN...".
  for k in gelu_forward_kernelP gelu_forward_kernel2 residual_forward_kernelP residual_forward_kernel2 \
           layernorm_forward_kernelP layernorm_forward_kernel2 layernorm_forward_kernel3 softmax_forward_kernelP softmax_forward_kernel2 softmax_forward_kernel3 attention_forward_kernelP attention_forward_kernel_tiledILi32 attention_forward_kernel_tiledILi16 fused_resid_ln_kernel; do
    for pat in 'LDG.E' 'LDG.E.128' 'STG.E.128' 'SHFL' 'LDS' 'LDL'; do scripts/sass.sh "$k" "$pat"; done
  done
fi
if [ "$mode" = ptxas ] || [ "$mode" = all ]; then
  for f in src/project/*_forward.cu; do
    echo "### ptxas $f"
    nvcc -O3 -arch=sm_89 -Iinclude -Xptxas -v -c "$f" -o /dev/null 2>&1 | grep -E 'Compiling|registers|stack|spill'
  done
fi

echo "### job done, status $status"
exit $status
