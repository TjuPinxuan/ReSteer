#!/usr/bin/env bash
# Wait for the requested GPU without modifying processes already using it.
set -euo pipefail
cd "$(dirname "$0")/../.."
gpu=${RESTEER_GPU:-1}
lab=${RESTEER_LAB_DIR:-/mnt/nas-public-bing/pinxuanli11/acl2027}
model=${RESTEER_MODEL:-"$lab/models/Meta-Llama-3.1-8B"}
python=${RESTEER_PYTHON:-python}
out=experiments/vector_reliability
work=${RESTEER_FIGC_ROUNDS_WORK:-results/vector_reliability/resteer-rounds}
export CUDA_VISIBLE_DEVICES="$gpu" PYTHONPATH=src HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2
export PYTORCH_ALLOC_CONF=expandable_segments:True

mkdir -p "$work"
exec 9>"$work/queue.lock"
flock -n 9 || { echo "A queue is already running for $work" >&2; exit 1; }

echo "$(date -Is) waiting for GPU $gpu with at least 20500 MiB free"
while :; do
    free=$(nvidia-smi --id="$gpu" --query-gpu=memory.free --format=csv,noheader,nounits)
    if [[ "$free" =~ ^[0-9]+$ ]] && (( free >= 20500 )); then
        break
    fi
    sleep 60
done

echo "$(date -Is) running matched ReSteer rounds on GPU $gpu"
"$python" -u "$out/resteer_rounds.py" \
    --model "$model" --data "$lab/odesteer-run/data/truthfulqa" \
    --t5-checkpoints "$lab/resteer-iteration-ablation-seed42/T5" --work-dir "$work"
"$python" -W error "$out/plot.py"
