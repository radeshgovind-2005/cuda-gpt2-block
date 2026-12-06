#!/bin/bash
# Run on the node (job.sh measure). Times block_forward K=11 times, each run a
# separate process, and appends median/min/max to results/pipeline.csv.
# Then runs bench_kernels for every op at every version in VERSIONS and
# appends its CSV rows to results/kernels.csv, plus the copy calibration.
set -euo pipefail
cd "$(dirname "$0")/.."
K=11
csv=results/pipeline.csv
mkdir -p results
[ -s "$csv" ] || echo "sha,node,date,target,version,variant,unit,K,median,min,max" > "$csv"

# measure <version> <gpu|cpu> [variant]: prints and appends one row
measure() {
  local vals="" v
  for _ in $(seq $K); do
    v=$(bin-time/block_forward "$1" "$2" ${3:+"$3"} 2>/dev/null | sed -n 's/.*: \([0-9.]*\) ms\/forward pass.*/\1/p')
    [ -n "$v" ] || { echo "no time parsed for block_forward $1 $2 ${3:-}" >&2; exit 1; }
    vals="$vals $v"
  done
  local stats
  stats=$(printf '%s\n' $vals | sort -g | awk '{a[NR]=$1} END {printf "%s,%s,%s", a[int((NR+1)/2)], a[1], a[NR]}')
  echo "block_forward $1 $2 ${3:-0}: median,min,max ms = $stats  (K=$K)"
  echo "$(cat GIT_SHA),$(hostname),$(date -Is),block_$2,$1,${3:-0},ms,$K,$stats" >> "$csv"
}

measure 1 gpu
measure 1 cpu
# Pipeline variants (Phase 2): every row of VARIANTS in block_forward.cu.
for p in 1 2 3 4; do measure 1 gpu "$p"; done

# Kernels. Versions per op; Phase 3 PRs add theirs here.
kcsv=results/kernels.csv
[ -s "$kcsv" ] || echo "sha,node,date,op,version,mode,R,K,median_ms,min_ms,max_ms,bytes,gbps" > "$kcsv"
declare -A VERSIONS=( [gelu]="1 2" [residual]="1 2" [layernorm]="1 2 3" [softmax]="1 2 3" [attention]="1 2 3" )
for op in gelu residual layernorm softmax attention; do
  for v in ${VERSIONS[$op]}; do
    bin-time/bench_kernels "$op" "$v" all | tee -a "$kcsv"
  done
done
# Calibration: must match results/ceilings.csv (dram_copy, l2_copy).
bin-time/bench_kernels copy 0 cold | tee -a "$kcsv"
bin-time/bench_kernels copy 0 warm 11 1000 | tee -a "$kcsv"
