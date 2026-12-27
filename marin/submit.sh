#!/usr/bin/env bash
# Usage: bash marin/submit.sh tm-NAME CLUSTER GPUS CPU MEM_GB DISK_GB TIMEOUT_SECONDS stage args...
set -euo pipefail
cd "$(dirname "$0")/.."
unset GH_TOKEN GITHUB_TOKEN HF_TOKEN WANDB_API_KEY
. marin/env.sh
name=$1 cluster=$2 gpus=$3 cpu=$4 memory=$5 disk=$6 timeout=$7
shift 7
[[ ( "$name" == tm-* || "$name" == tm5-* ) && "$gpus" =~ ^(0|1|2|4|8)$ ]]
active=$(irisq --json jobs --active --grep tm-)
echo "$active"
if ((gpus)); then
  python3 marin/capacity.py "$name" "$gpus" <<<"$active"
fi
gpu=()
if ((gpus)); then
  gpu=(--gpu "H100x$gpus")
fi
bundle=$(mktemp -d)
env -u GH_TOKEN -u GITHUB_TOKEN git archive HEAD .python-version README.md LICENSE uv.lock pyproject.toml src recipes marin train_marathon.py $(git ls-files 'speedrun/*.py') | tar -x -C "$bundle"
env -u GH_TOKEN -u GITHUB_TOKEN git rev-parse HEAD > "$bundle/revision"
python3 - "$name" "$cluster" "$gpus" "$cpu" "$memory" "$disk" "$timeout" > "$bundle/launch.json" <<'PYTHON'
import json, sys, hashlib
from pathlib import Path
fields = ("job", "cluster", "gpus", "cpu", "memory_gb", "disk_gb", "timeout")
print(json.dumps(dict(zip(fields, sys.argv[1:]), iris_wrapper=hashlib.sha256(
    Path(__import__("shutil").which("iris")).read_bytes()).hexdigest(),
    source="git archive HEAD", priority="scavenger")))
PYTHON
cd "$bundle"
iris job run --no-wait -e MARATHON_BUCKET "$MARATHON_BUCKET" -e MARATHON_ROOT "$MARATHON_ROOT" --job-name "$name" --target-cluster "$cluster" "${gpu[@]}" \
  --enable-extra-resources --cpu "$cpu" --memory "${memory}GB" --disk "${disk}GB" \
  --priority scavenger --timeout "$timeout" --no-sync -- bash marin/worker.sh "$@"
