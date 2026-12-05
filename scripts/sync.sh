#!/bin/bash
# Copy this repo to the cluster (laptop -> dicluster:~/cuda-gpt2-block).
#
# - The node gets no .git folder, so the commit is written to GIT_SHA first
#   ("-dirty" is added when there are uncommitted changes).
# - Build folders, results/ and docs/ are excluded. rsync --delete never
#   removes excluded paths, so the node keeps its build trees (faster rebuilds)
#   and its results/ (which submit.sh copies back).
set -euo pipefail
cd "$(dirname "$0")/.."

sha=$(git rev-parse --short HEAD)
if [ -n "$(git status --porcelain)" ]; then sha="$sha-dirty"; fi
echo "$sha" > GIT_SHA

rsync -az --delete \
  --exclude '/.git/' --exclude '/build*/' --exclude '/bin*/' \
  --exclude '/results/' --exclude '/docs/' \
  ./ dicluster:cuda-gpt2-block/
echo "synced $sha"
