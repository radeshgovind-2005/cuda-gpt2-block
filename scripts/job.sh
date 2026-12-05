#!/bin/bash
# The OAR job body, run on an alakazam node. Started by scripts/oar.sh.
# Usage: job.sh <test|block|ceilings|neg|all>
#   test      run every test in bin-check/ (all of them, then a summary)
#   block     block_forward v1: gpu in bin-check/, gpu in bin-time/, cpu
#   ceilings  measure DRAM/L2 bandwidth and launch cost -> results/ceilings.csv
#   neg       break GELU on purpose; the hardened test must catch it (PR 0.5)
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
fi
if [ "$mode" = ceilings ] || [ "$mode" = all ]; then
  mkdir -p results
  nvcc -O3 -arch=sm_89 tools/probe/ceilings.cu -o bin-time/ceilings \
    && run bin-time/ceilings "$(cat GIT_SHA)" results/ceilings.csv
fi

if [ "$mode" = neg ] || [ "$mode" = all ]; then
  run scripts/negatives.sh
fi

echo "### job done, status $status"
exit $status
