#!/bin/bash
# Count machine instructions in one kernel of bench_kernels (run on the node).
# Usage: scripts/sass.sh <kernel-name-part> <pattern> [binary]
#   e.g. scripts/sass.sh gelu_forward_kernel 'LDG.E.128'
# Shows that an optimization (float4 loads, warp shuffles, shared memory)
# really reached the machine code.
set -euo pipefail
cd "$(dirname "$0")/.."
kernel=$1; pattern=$2; bin=${3:-bin-time/bench_kernels}
cuobjdump -sass "$bin" | awk -v k="$kernel" '
  /Function :/ { on = index($0, k) > 0; if (on) print }
  on' > /tmp/sass.$$.txt
n=$(grep -c -- "$pattern" /tmp/sass.$$.txt || true)
echo "$kernel: $n x $pattern"
rm -f /tmp/sass.$$.txt
