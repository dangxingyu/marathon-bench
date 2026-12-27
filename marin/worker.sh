#!/usr/bin/env bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
extras=()
if [[ "$1" == train || "$1" == smoke || "$1" == oracle ]]; then
  extras=(--extra speedrun)
  nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
elif [[ "$1" == check_exports ]]; then
  extras=(--extra speedrun)
  export CUDA_VISIBLE_DEVICES=""
fi
uv sync --locked "${extras[@]}"
uv pip install --target /tmp/tm-store boto3
export PYTHONPATH="$PWD:/tmp/tm-store"
exec uv run --locked --offline "${extras[@]}" python -u "marin/$1.py" "${@:2}"
