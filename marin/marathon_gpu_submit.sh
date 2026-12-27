#!/usr/bin/env bash
# Usage: bash marin/marathon_gpu_submit.sh tm5-NAME h100|h100r|gb200 VERSION TRACK [trainer args...]
set -euo pipefail
cd "$(dirname "$0")/.."
unset GH_TOKEN GITHUB_TOKEN HF_TOKEN WANDB_API_KEY
. marin/env.sh
name=$1 hw=$2 version=$3 track=$4
shift 4
[[ "$name" =~ ^tm5-[a-z0-9-]+$ ]]
case "$hw" in
  h100) gpu=H100x1 cluster=cw-us-east-02a ;;
  h100r) gpu=H100x1 cluster=cw-rno2a ;;
  gb200) gpu=GB200x1 cluster=cw-us-east-08a ;;
  *) echo "bad hw $hw" >&2; exit 2 ;;
esac
bundle=$(mktemp -d)
env -u GH_TOKEN -u GITHUB_TOKEN git archive HEAD .python-version README.md LICENSE uv.lock pyproject.toml train_marathon.py src marin | tar -x -C "$bundle"
env -u GH_TOKEN -u GITHUB_TOKEN git rev-parse HEAD > "$bundle/revision"
cd "$bundle"
iris job run --no-wait -e MARATHON_BUCKET "$MARATHON_BUCKET" -e MARATHON_ROOT "$MARATHON_ROOT" --job-name "$name" --target-cluster "$cluster" --gpu "$gpu" \
  --enable-extra-resources --cpu 8 --memory 64GB --disk 60GB --priority scavenger --timeout 21600 \
  --no-sync -- bash -ec '
    export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
    export PYTHONUNBUFFERED=1 TORCHINDUCTOR_COMPILE_THREADS=3
    nvidia-smi --query-gpu=name,memory.total --format=csv
    uv sync --locked --extra speedrun
    uv pip install --target /tmp/tm-store boto3
    export PYTHONPATH="$PWD/marin:$PWD/src:/tmp/tm-store"
    exec uv run --locked --offline --extra speedrun python -u marin/marathon_run.py "$@"
  ' marathon_run "$name" "$version" "$track" -- "$@"
rm -rf "$bundle"
