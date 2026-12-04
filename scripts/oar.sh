#!/bin/bash
# Runs on the cluster's login node (called by submit.sh through ssh).
# oarsub is called here, inside a script, so its quotes never pass through
# ssh. Passing them inline through ssh broke them in session 1 (see LOGS.md).
# The cluster accepts only whole-node jobs (nodes=1); a smaller request is
# refused ("'core' resource is not allowed"). That also means no other job
# shares the GPU while we time.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p results/raw
oarsub -p "cluster='alakazam'" -l nodes=1,walltime=0:20:00 \
  -O results/raw/job.%jobid%.out -E results/raw/job.%jobid%.err \
  "scripts/job.sh $1"
