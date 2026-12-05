#!/bin/bash
# system_2_rollback (formerly abstain_grpo) pipeline: fixed-reward GRPO with mid-thought abstention.
#   create_prompts -> sft_generate -> train_sft -> train_rl -> evaluate
# RL objective (pipeline/configs/methods/<task>/system_2_rollback.yaml):
# correct = 1, abstain = abstain_score, incorrect or malformed = 0 (no format/forced penalties).
# create_prompts, sft_generate and train_sft run run_pipeline_b_abs.sh: system_2_rollback
# shares method_b_abs's template and abstention position, so it trains from
# method_b_abs's prompts, teacher-labelled SFT data and no_hint_reference_rl-seeded SFT
# checkpoint (pipeline/core/method_names.py resolves those to system_2_rollback).
#
# Usage: bash run_pipeline_system_2_rollback.sh <task> <model_short_name> <hf_base_model> <data_name> [key=value ...]
# Launcher's positional arguments 5..9 are unused.
#
# key=value options:
#   pipeline=STEP[,STEP...]  steps to run, in pipeline order (default: train_rl)
#   abstain_score=N         fixed reward (lambda) for abstaining (default: 0.5)
#   gen_model=HF_ID         SFT teacher (default: Qwen/Qwen3-14B; sql: Qwen/Qwen3-32B)
#   gpus=N                  data-parallel size for generation/evaluation (default: 1)
#   num_hints=N             hint levels above the no-hint level (default: 5)
#   sft_base_data=NAME       no_hint_reference RL namespace (math: math_o3; sql: sql_2;
#                            otherwise <data_name>)
#   run_id=ID               SFT/input run ID (default: <model_short_name>).
#                            For evaluate-only, the exact existing RL folder name.
# RL outputs: models/<data_name>/system_2_rollback_rl/MM_DD-system_2_rollback-<run_id>_r<score>/
# Runs from before the rename (MM_DD-abstain_grpo-*) are under method_b_abs_rl/ and are
# found there by evaluate.

set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/lib/method_paths.sh"

PIPELINE="train_rl"
ABSTAIN_SCORE=0.5
GPUS=1
RUN_ID_OVERRIDE=""
PREP_OPTIONS=()
POSITIONAL=()
for arg in "$@"; do
  case "${arg}" in
    pipeline=*) PIPELINE="${arg#*=}" ;;
    abstain_score=*) ABSTAIN_SCORE="${arg#*=}" ;;
    gpus=*) GPUS="${arg#*=}"; PREP_OPTIONS+=("${arg}") ;;
    run_id=*) RUN_ID_OVERRIDE="${arg#*=}"; PREP_OPTIONS+=("${arg}") ;;
    gen_model=*|num_hints=*|sft_base_data=*) PREP_OPTIONS+=("${arg}") ;;
    *=*) echo "Unknown option: ${arg}" >&2; exit 1 ;;
    *) POSITIONAL+=("${arg}") ;;
  esac
done
set -- "${POSITIONAL[@]+"${POSITIONAL[@]}"}"
if [[ $# -lt 4 ]]; then
  sed -n '2,27p' "$0" >&2
  exit 1
fi

TASK="$1"
MODEL="$2"
HF_MODEL="$3"
DATA_NAME="$4"
METHOD="system_2_rollback"
SFT_METHOD="method_b_abs"
RUN_ID="${RUN_ID_OVERRIDE:-${MODEL}}"
RL_INPUT_RUN_ID="${RUN_ID}_r${ABSTAIN_SCORE}"
RL_RUN_ID="${RUN_ID_OVERRIDE:-${RL_INPUT_RUN_ID}}"

STEPS=(create_prompts sft_generate train_sft train_rl evaluate)
IFS=',' read -ra REQUESTED <<< "${PIPELINE}"
for step in "${REQUESTED[@]}"; do
  if [[ " ${STEPS[*]} " != *" ${step} "* ]]; then
    echo "Unknown pipeline step: ${step} (expected: ${STEPS[*]})" >&2
    exit 1
  fi
done
wants() { [[ ",${PIPELINE}," == *",$1,"* ]]; }

echo "=== ${METHOD} pipeline: ${PIPELINE} | task=${TASK} data=${DATA_NAME} model=${MODEL} (${HF_MODEL}) abstain_score=${ABSTAIN_SCORE}"

PREP_PIPELINE=""
for step in create_prompts sft_generate train_sft; do
  if wants "${step}"; then
    PREP_PIPELINE+="${PREP_PIPELINE:+,}${step}"
  fi
done
if [[ -n "${PREP_PIPELINE}" ]]; then
  bash "$(dirname "${BASH_SOURCE[0]}")/run_pipeline_b_abs.sh" \
    "${POSITIONAL[@]}" "${PREP_OPTIONS[@]+"${PREP_OPTIONS[@]}"}" "pipeline=${PREP_PIPELINE}"
fi

if wants train_rl; then
  RL_RUN_ID="$(date +%m_%d)-${METHOD}-${RL_INPUT_RUN_ID}"
  python -m pipeline train_rl \
    --task "${TASK}" --method "${METHOD}" \
    --run-id "${RL_INPUT_RUN_ID}" --experiment-name "${RL_RUN_ID}" \
    --sft-model "$(method_model_path "${DATA_NAME}" "${SFT_METHOD}" sft "${RUN_ID}")" \
    --data-name "${DATA_NAME}" --overwrite \
    --reward-kwargs abstain_score="${ABSTAIN_SCORE}" \
    --override actor_rollout_ref.rollout.val_kwargs.do_sample=True \
               actor_rollout_ref.rollout.val_kwargs.temperature=1 \
               actor_rollout_ref.rollout.val_kwargs.n=1
fi

if wants evaluate; then
  python -m pipeline evaluate \
    --task "${TASK}" --method "${METHOD}" --run-id "${RL_RUN_ID}" \
    --data-name "${DATA_NAME}" --model rl \
    --data-parallel-size "${GPUS}" --async --num-samples 10
fi
