#!/usr/bin/env bash
# Usage: bash marin/marathon_submit.sh tm5-NAME CLUSTER CPU MEM_GB DISK_GB TIMEOUT_SECONDS SCRIPT args...
set -euo pipefail
cd "$(dirname "$0")/.."
unset GH_TOKEN GITHUB_TOKEN HF_TOKEN WANDB_API_KEY
. marin/env.sh
name=$1 cluster=$2 cpu=$3 memory=$4 disk=$5 timeout=$6
shift 6
[[ "$name" == tm5-* ]]
bundle=$(mktemp -d)
env -u GH_TOKEN -u GITHUB_TOKEN git archive HEAD .python-version README.md LICENSE uv.lock pyproject.toml src recipes marin train_marathon.py $(git ls-files 'speedrun/*.py') | tar -x -C "$bundle"
env -u GH_TOKEN -u GITHUB_TOKEN git rev-parse HEAD > "$bundle/revision"
cd "$bundle"
iris job run --no-wait -e MARATHON_BUCKET "$MARATHON_BUCKET" -e MARATHON_ROOT "$MARATHON_ROOT" --job-name "$name" --target-cluster "$cluster" \
  --enable-extra-resources --cpu "$cpu" --memory "${memory}GB" --disk "${disk}GB" \
  --priority scavenger --timeout "$timeout" --no-sync -- bash marin/marathon_job.sh "$@"
