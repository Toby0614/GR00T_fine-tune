#!/usr/bin/env bash
set -euo pipefail

DATASET_ROOT="${DATASET_ROOT:-/workspace/data/so101_pick_orange_ablation}"
OUTPUT_ROOT="${OUTPUT_ROOT:-/workspace/outputs}"
BASE_MODEL="${BASE_MODEL:-/workspace/model}"
MODALITY_CONFIG="${MODALITY_CONFIG:-/workspace/gr00t/examples/SO101/so101_config.py}"

for n in 5 10 15 20 25 30; do
  echo "=== train_${n} ==="
  PYTHONPATH=/workspace/gr00t \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  CUDA_VISIBLE_DEVICES=0 \
  python gr00t/experiment/launch_finetune.py \
    --base-model-path "${BASE_MODEL}" \
    --dataset-path "${DATASET_ROOT}/train_$(printf "%02d" ${n})" \
    --embodiment-tag NEW_EMBODIMENT \
    --modality-config-path "${MODALITY_CONFIG}" \
    --tune-top-llm-layers 4 \
    --num-gpus 1 \
    --output-dir "${OUTPUT_ROOT}/so101_vlm_${n}" \
    --global-batch-size 1 \
    --gradient-accumulation-steps 64 \
    --max-steps 2000 \
    --save-steps 2000 \
    --save-total-limit 1 \
    --dataloader-num-workers 0 \
    --num-shards-per-epoch 2000
done
