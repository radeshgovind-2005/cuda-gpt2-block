#!/bin/bash
# Queue one job on an alakazam node (run on the laptop).
# Usage: scripts/submit.sh <test|block|ceilings|neg|measure|ptxas|sass|all> [--wait]
#   Without --wait: prints the job id and returns. Run scripts/fetch.sh later.
#   With --wait:    polls until the job ends, then runs fetch.sh.
# Nodes can be busy for hours, so --wait is only useful when a node is free.
set -euo pipefail
cd "$(dirname "$0")/.."

mode=${1:-}
case "$mode" in
  test|block|ceilings|neg|measure|ptxas|sass|all) ;;
  *) echo "usage: $0 <test|block|ceilings|neg|measure|ptxas|sass|all> [--wait]" >&2; exit 2 ;;
esac

scripts/sync.sh
id=$(ssh dicluster "cuda-gpt2-block/scripts/oar.sh $mode" | sed -n 's/^OAR_JOB_ID=//p')
[ -n "$id" ] || { echo "oarsub gave no job id" >&2; exit 1; }
mkdir -p results/raw
echo "$id" > results/raw/last_job
echo "job $id queued ($mode, sha $(cat GIT_SHA))"
ssh dicluster "oarstat -fj $id" | grep -E 'scheduledStart' || true

if [ "${2:-}" = --wait ]; then
  until scripts/fetch.sh "$id" > /dev/null; do sleep 30; done
  scripts/fetch.sh "$id"
fi
