#!/bin/bash
# Run on the node (job.sh measure). Times block_forward K=11 times, each run a
# separate process, and appends median/min/max to results/pipeline.csv.
# The kernel part (bench_kernels -> results/kernels.csv) comes with PR 0.6.
set -euo pipefail
cd "$(dirname "$0")/.."
K=11
csv=results/pipeline.csv
mkdir -p results
[ -s "$csv" ] || echo "sha,node,date,target,version,variant,unit,K,median,min,max" > "$csv"

# measure <version> <gpu|cpu>: prints and appends one row
measure() {
  local vals="" v
  for _ in $(seq $K); do
    v=$(bin-time/block_forward "$1" "$2" | sed -n 's/.*: \([0-9.]*\) ms\/forward pass.*/\1/p')
    [ -n "$v" ] || { echo "no time parsed for block_forward $1 $2" >&2; exit 1; }
    vals="$vals $v"
  done
  local stats
  stats=$(printf '%s\n' $vals | sort -g | awk '{a[NR]=$1} END {printf "%s,%s,%s", a[int((NR+1)/2)], a[1], a[NR]}')
  echo "block_forward $1 $2: median,min,max ms = $stats  (K=$K)"
  echo "$(cat GIT_SHA),$(hostname),$(date -Is),block_$2,$1,0,ms,$K,$stats" >> "$csv"
}

measure 1 gpu
measure 1 cpu
