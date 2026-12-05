#!/bin/bash
# Fixed-reward GRPO with mid-thought abstention:
#   create_prompts -> sft_generate -> train_sft -> train_rl -> evaluate
# Reuses run_pipeline_b_abs.sh's prompts, teacher-labelled SFT data, and
# baseline_rl-seeded SFT checkpoint. Only the RL objective differs:
# correct = 1, abstain = abstain_score, incorrect = 0 (no format/forced penalties).
#
# Usage: bash run_pipeline_abstain_grpo.sh <task> <model_short_name> <hf_base_model> <data_name> [key=value ...]
# Launcher's positional arguments 5..9 are unused.
#
# key=value options:
#   pipeline=STEP[,STEP...]  steps to run, in pipeline order (default: train_rl)
#   abstain_score=N         fixed reward for abstaining (default: 0.5)
#   gen_model=HF_ID         SFT teacher (default: Qwen/Qwen3-14B; sql: Qwen/Qwen3-32B)
#   gpus=N                  data-parallel size for generation/evaluation (default: 1)
#   num_hints=N             hint levels above the no-hint level (default: 5)
#   sft_base_data=NAME       baseline RL namespace (math: math_o3; sql: sql_2;
#                            otherwise <data_name>)
#   run_id=ID               SFT/input run ID (default: <model_short_name>).
#                            For evaluate-only, the exact existing RL folder name.
# RL outputs: models/<data_name>/method_b_abs_rl/MM_DD-abstain_grpo-<run_id>_r<score>/

set -euo pipefail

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
  sed -n '2,21p' "$0" >&2
  exit 1
fi

TASK="$1"
MODEL="$2"
HF_MODEL="$3"
DATA_NAME="$4"
METHOD="method_b_abs"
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

echo "=== abstain_grpo pipeline: ${PIPELINE} | task=${TASK} data=${DATA_NAME} model=${MODEL} (${HF_MODEL}) abstain_score=${ABSTAIN_SCORE}"

PREP_PIPELINE=""
for step in create_prompts sft_generate train_sft; do
  if wants "${step}"; then
    PREP_PIPELINE+="${PREP_PIPELINE:+,}${step}"
  fi
done
if [[ -n "${PREP_PIPELINE}" ]]; then
  bash "$(dirname "${BASH_SOURCE[0]}")/run_pipeline_b_abs.sh" \
    "${POSITIONAL[@]}" "${PREP_OPTIONS[@]}" "pipeline=${PREP_PIPELINE}"
fi

if wants train_rl; then
  RL_RUN_ID="$(date +%m_%d)-abstain_grpo-${RL_INPUT_RUN_ID}"
  python -m pipeline train_rl \
    --task "${TASK}" --method "${METHOD}" --rl-method abstain_grpo \
    --run-id "${RL_INPUT_RUN_ID}" --experiment-name "${RL_RUN_ID}" \
    --sft-model "models/${DATA_NAME}/${METHOD}_sft/${RUN_ID}/model" \
    --data-name "${DATA_NAME}" --overwrite \
    --override +method.params.abstain_position_allowed=mid_think \
               +method.params.abstain_score="${ABSTAIN_SCORE}" \
               +method.params.format_score=0.0 \
               +method.params.forced_penalty=0.0 \
               actor_rollout_ref.rollout.val_kwargs.do_sample=True \
               actor_rollout_ref.rollout.val_kwargs.temperature=1 \
               actor_rollout_ref.rollout.val_kwargs.n=1
fi

if wants evaluate; then
  python -m pipeline evaluate \
    --task "${TASK}" --method "${METHOD}" --run-id "${RL_RUN_ID}" \
    --data-name "${DATA_NAME}" --model rl \
    --data-parallel-size "${GPUS}" --async --num-samples 10
fi
