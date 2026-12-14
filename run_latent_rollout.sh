#!/bin/bash
set -e

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$DIR"

PY="$DIR/.venv/bin/python"
if [ ! -f "$PY" ]; then
    PY="python3"
fi

echo "======================================================================"
echo " Running Closed-Loop Latent Autoregressive Rollout"
echo " Python: $PY"
echo "======================================================================"

$PY latent_rollout.py \
    --frames 10 \
    --steps 20 \
    --mode autoregressive \
    --dump runs/rollouts_latent \
    --out runs/rollouts_latent.json \
    "$@"
