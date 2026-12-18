#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."

lab=${RESTEER_LAB_DIR:-/mnt/nas-public-bing/pinxuanli11/acl2027}
python=${RESTEER_PYTHON:-python}
export PYTHONPATH=src:scripts/truthfulqa
export HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1
export PYTORCH_ALLOC_CONF=expandable_segments:True
output="${RESTEER_ABLATION_OUT:-results/truthfulqa/iteration_ablation}"
mkdir -p "$output"

run() {
    "$python" -u experiments/iteration_ablation/run_truthfulqa.py \
        --model "$lab/models/Meta-Llama-3.1-8B" --judges "$lab/models" \
        --output "$output" --rounds "$@"
}

# Do not start a memory-intensive load on a card that cannot fit it.
pick_gpu() {
    nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits |
        awk -F, '$2 >= 20500 && $2 > best { best=$2; gpu=$1 } END { if (best) print gpu }'
}

echo "$(date -Is) importing matched T=3 reference"
run 3
for rounds in 1 5 7 9; do
    if [[ -s "$output/T$rounds/scored.jsonl" ]]; then
        continue
    fi
    mkdir -p "$output/T$rounds"
    gpu=$(pick_gpu)
    while [[ -z "$gpu" ]]; do
        echo "$(date -Is) T=$rounds waiting for a GPU with >= 20500 MiB free"
        sleep 120
        gpu=$(pick_gpu)
    done
    echo "$(date -Is) T=$rounds starting on GPU $gpu"
    CUDA_VISIBLE_DEVICES="$gpu" run "$rounds" >> "$output/T$rounds/run.log" 2>&1
    echo "$(date -Is) T=$rounds complete"
done
