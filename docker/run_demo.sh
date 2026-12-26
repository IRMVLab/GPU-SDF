#!/usr/bin/env bash
# 1. imports, CUDA hash encoder, one forward pass of the untrained model
# 2. released Replica meshes scored with the repository's evals/replica_eval
# The result is PASS only if both parts are. No training.
set -u
REPO="$(cd "$(dirname "$0")/.." && pwd)"
DATA="${DATA:-/data}"
OUT="${OUT:-$(mktemp -d)}"
if ! python -c "import sys, torch; sys.exit(not torch.cuda.is_available())"; then
    echo "[demo] no CUDA GPU found: start the container with --gpus all"
    exit 2
fi
status=0
python "$REPO/docker/model_check.py" --repo "$REPO" --data "$DATA/Replica" || status=1
python "$REPO/docker/score_meshes.py" --repo "$REPO" --data "$DATA" --out "$OUT" || status=1
if [ "$status" -eq 0 ]; then
    echo "[demo] RESULT: PASS"
else
    echo "[demo] RESULT: FAIL"
fi
exit "$status"
