#!/bin/bash
# Generic train_classifier runner for one (task, data_name) combo -- cycles
# through all run-ids (no_hint_reference_rl models), training a LoRA depth-accuracy
# classifier on top of each one. Output path is explicitly suffixed with
# "_b" (run_id itself is left as-is, since it's also used to resolve the
# default dataset/base-model paths) so this doesn't overwrite the earlier
# models/.../no_hint_reference_classifier/<run_id>/model runs.
#
# Usage: bash run_jobs_temp.sh <task> <data_name>

set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/lib/method_paths.sh"

TASK="$1"
DATA_NAME="$2"

RUN_IDS=(qwen2.5-1.5b qwen2.5-3b qwen3-4b qwen3-8b)

for RUN_ID in "${RUN_IDS[@]}"; do
  python -m pipeline train_classifier \
    --task "${TASK}" --method no_hint_reference --run-id "${RUN_ID}" \
    --base-model "$(method_model_path "${DATA_NAME}" no_hint_reference rl "${RUN_ID}")" \
    --data-name "${DATA_NAME}" \
    --output "models/${DATA_NAME}/no_hint_reference_classifier/${RUN_ID}_b/model" \
    --balance-train \
    --use-lora \
    --epochs 3 \
    --max-length 8096 \
    --depth-eval-max-new-tokens 1 
done

RUN_IDS=(qwen2.5-1.5b qwen2.5-3b qwen3-8b)

for RUN_ID in "${RUN_IDS[@]}"; do
  python -m pipeline train_classifier \
    --task "${TASK}" --method no_hint_reference --run-id "${RUN_ID}" \
    --base-model "$(method_model_path "${DATA_NAME}" no_hint_reference rl qwen3-4b)" \
    --data-name "${DATA_NAME}" \
    --output "models/${DATA_NAME}/no_hint_reference_classifier/${RUN_ID}_qwen3-4b_b/model" \
    --balance-train \
    --use-lora \
    --epochs 3 \
    --max-length 8096 \
    --depth-eval-max-new-tokens 1 
done
