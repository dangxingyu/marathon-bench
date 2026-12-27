#!/usr/bin/env bash
# Iris CPU worker for Chronicle v1: bash marin/marathon_job.sh SCRIPT ARGS...
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
uv sync --locked
uv pip install --target /tmp/tm-store boto3 orjson py7zr rapidfuzz pycld2 requests
export PYTHONPATH="$PWD/marin:$PWD/src:/tmp/tm-store"
exec uv run --locked --offline python -u "marin/$1.py" "${@:2}"
