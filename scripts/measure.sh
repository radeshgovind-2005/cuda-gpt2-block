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

# measure <version> <gpu|cpu> [variant]: prints and appends one row. With a
# variant (three-argument form), block_forward also prints its host enqueue
# time per pass (PR 13); that gets its own row, target block_host, unit us.
stats() { printf '%s\n' $1 | sort -g | awk '{a[NR]=$1} END {printf "%s,%s,%s", a[int((NR+1)/2)], a[1], a[NR]}'; }
measure() {
  local vals="" hosts="" out v hv
  for _ in $(seq $K); do
    # A run that fails its correctness check exits non-zero: never record its time.
    out=$(bin-time/block_forward "$1" "$2" ${3:+"$3"} 2>/dev/null) \
      || { echo "block_forward $1 $2 ${3:-} failed its check; no row written" >&2; exit 1; }
    v=$(printf '%s\n' "$out" | sed -n 's/.*: \([0-9.]*\) ms\/forward pass.*/\1/p')
    [ -n "$v" ] || { echo "no time parsed for block_forward $1 $2 ${3:-}" >&2; exit 1; }
    vals="$vals $v"
    hv=$(printf '%s\n' "$out" | sed -n 's/^host: \([0-9.]*\) us\/pass.*/\1/p')
    [ -z "$hv" ] || hosts="$hosts $hv"
  done
  local st
  st=$(stats "$vals")
  echo "block_forward $1 $2 ${3:-0}: median,min,max ms = $st  (K=$K)"
  echo "$(cat GIT_SHA),$(hostname),$(date -Is),block_$2,$1,${3:-0},ms,$K,$st" >> "$csv"
  if [ -n "$hosts" ]; then
    st=$(stats "$hosts")
    echo "block_forward $1 $2 ${3:-0}: host enqueue median,min,max us/pass = $st  (K=$K)"
    echo "$(cat GIT_SHA),$(hostname),$(date -Is),block_host,$1,${3:-0},us,$K,$st" >> "$csv"
  fi
}

measure 1 gpu
measure 1 cpu
# Pipeline variants (Phase 2): every row of VARIANTS in block_forward.cu.
for p in 1 2 3 4 5; do measure 1 gpu "$p"; done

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
