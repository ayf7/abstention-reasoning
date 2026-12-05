#!/bin/bash
# Generic train_sft + train_rl runner for one (task, model) combo, using the
# no_hint_reference method and the math_o1 data/models namespace.
#
# Usage: bash run_train.sh <task> <model_short_name> <hf_base_model> <data_name>
#   e.g. bash run_train.sh math qwen2.5-1.5b Qwen/Qwen2.5-1.5B sql_conceptual
# Launcher's arguments 5..9 (backbone, K, alpha, base, SFT suffix) are unused.

set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/lib/method_paths.sh"

TASK="$1"
MODEL="$2"
HF_MODEL="$3"
DATA_NAME="$4"
RUN_ID="${MODEL}"

# Qwen3 ships <think>/</think> as atomic special tokens (151667/151668) that a
# base model has no pretrained prior for, so it rarely emits </think> and RL
# burns its reward budget recovering format instead of learning to reason.
# Stripping the added-token entries makes Qwen3 tokenize the tags as ordinary
# text (as Qwen2.5 already does); the stripped tokenizer is saved with the SFT
# model and inherited by the downstream RL run. Qwen2.5 needs no such flag.
STRIP_THINK=""
if [[ "${MODEL,,}" == *qwen3* ]]; then
  STRIP_THINK="--strip-think-tokens"
fi

# The no_hint_reference_rl model used to seed train_sft lives under a fixed
# data/model namespace per task family, regardless of which DATA_NAME
# variant is being trained on: math_o2 reuses math_o1's model,
# and all sql_* tasks reuse sql_conceptual's model.
if [[ "${TASK}" == "math" ]]; then
  BASE_MODEL_DATA_NAME="math_o3"
elif [[ "${TASK}" == "sql" ]]; then
  BASE_MODEL_DATA_NAME="sql_2"
else
  BASE_MODEL_DATA_NAME="${DATA_NAME}"
fi

# python -m pipeline train_sft \
#   --task "${TASK}" \
#   --method hint_reference \
#   --run-id "${RUN_ID}" \
#   --base-model "$(method_model_path "${BASE_MODEL_DATA_NAME}" no_hint_reference rl "${RUN_ID}")" \
#   --data-name "${DATA_NAME}" \
#   ${STRIP_THINK}

python -m pipeline train_rl \
  --task "${TASK}" \
  --method hint_reference \
  --run-id "${RUN_ID}" \
  --sft-model "$(method_model_path "${DATA_NAME}" hint_reference sft "${RUN_ID}")" \
  --data-name "${DATA_NAME}" \
  --overwrite  \
  --override actor_rollout_ref.rollout.val_kwargs.do_sample=True \
             actor_rollout_ref.rollout.val_kwargs.temperature=1 \
             actor_rollout_ref.rollout.val_kwargs.n=1 \
             data.filter_overlong_prompts=True \
             data.filter_overlong_prompts_workers=8
             # add actor_rollout_ref.actor.loss_agg_mode=seq-mean-token-mean above to change loss aggregation


