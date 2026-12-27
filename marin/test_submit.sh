#!/usr/bin/env bash
# Run the test suite on a CPU pod (no tests on the login node).
# Usage: bash marin/test_submit.sh tm5-NAME [pytest args...]
# Ships the working tree, uncommitted edits to tracked files included.
set -euo pipefail
cd "$(dirname "$0")/.."
unset GH_TOKEN GITHUB_TOKEN HF_TOKEN WANDB_API_KEY
. marin/env.sh
name=$1; shift
[[ "$name" =~ ^tm5-[a-z0-9-]+$ ]]
snap=$(git stash create)
snap=${snap:-HEAD}
bundle=$(mktemp -d)
git archive "$snap" | tar -x -C "$bundle"
git rev-parse HEAD > "$bundle/revision"
mv "$bundle/tests" "$bundle/suite_"; mv "$bundle/docs" "$bundle/docsdir_"  # iris leaves directories named tests and docs out of the bundle
cd "$bundle"
iris job run --no-wait --job-name "$name" --target-cluster cw-rno2a \
  --enable-extra-resources --cpu 8 --memory 32GB --disk 40GB --priority scavenger --timeout 3600 \
  --no-sync -- bash -ec '
    export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1
    mv suite_ tests; mv docsdir_ docs
    uv sync --locked --extra dev --extra speedrun --extra publish $( [ -f src/chronicle/build/server.py ] && echo --extra server )
    uv run --locked --offline python -m pytest -q -p no:cacheprovider tests "$@" 2>&1 | tail -80
    exit ${PIPESTATUS[0]}
  ' pytest "$@"
rm -rf "$bundle"
