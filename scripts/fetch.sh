#!/bin/bash
# Bring back the results of a job (run on the laptop).
# Usage: scripts/fetch.sh [job-id]   (default: the last job submit.sh queued)
# Exit 0 when the job has ended and its output was copied back;
# exit 1 while it is still waiting or running.
set -euo pipefail
cd "$(dirname "$0")/.."

id=${1:-$(cat results/raw/last_job)}
case "$id" in *[!0-9]*|"") echo "bad job id: $id" >&2; exit 2 ;; esac

state=$(ssh dicluster "oarstat -s -j $id" | sed 's/.*: //')
case "$state" in
  Terminated|Error) ;;
  *) echo "job $id: $state"
     ssh dicluster "oarstat -fj $id" | grep -E 'scheduledStart' || true
     exit 1 ;;
esac

# Copy results back. No --delete, so nothing on the laptop is removed.
rsync -az dicluster:cuda-gpt2-block/results/ results/
echo "job $id: $state"
cat "results/raw/job.$id.out"
if [ -s "results/raw/job.$id.err" ]; then echo "--- stderr"; cat "results/raw/job.$id.err"; fi
