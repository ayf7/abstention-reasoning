#!/bin/bash
# Full method_b_abs (mid-thought abstention) pipeline:
#   create_prompts -> sft_generate -> train_sft -> train_rl -> evaluate
# SFT starts from no_hint_reference_rl. Teacher attempts at every hint level are
# labelled by scripts/build_abstain_sft.py, including failed traces cut at <abstain>.
#
# Usage: bash run_pipeline_b_abs.sh <task> <model_short_name> <hf_base_model> <data_name> [key=value ...]
# Launcher's positional arguments 5..9 are unused. Unlike sys_2_continue, this method
# uses its registered hint-budget/cost defaults, not quadratic alpha/base penalties.
#
# key=value options:
#   pipeline=STEP[,STEP...]  steps to run, in pipeline order (default: train_rl)
#   gen_model=HF_ID          teacher for SFT attempts (default: Qwen/Qwen3-14B;
#                            sql: Qwen/Qwen3-32B)
#   gpus=N                  data-parallel size for generation/evaluation (default: 1)
#   num_hints=N             hint levels above the no-hint level (default: 5)
#   sft_base_data=NAME       no_hint_reference RL namespace (default: math_o3 for math,
#                            sql_2 for sql, otherwise <data_name>)
#   run_id=ID               SFT/input run ID (default: <model_short_name>).
#                            For evaluate-only, the exact existing RL folder name.
# New RL runs use MM_DD-method_b_abs-<run_id>; evaluation follows that dated run.

set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/lib/method_paths.sh"

PIPELINE="train_rl"
GEN_MODEL=""
GPUS=1
NUM_HINTS=5
SFT_BASE_DATA=""
RUN_ID_OVERRIDE=""
POSITIONAL=()
for arg in "$@"; do
  case "${arg}" in
    pipeline=*) PIPELINE="${arg#*=}" ;;
    gen_model=*) GEN_MODEL="${arg#*=}" ;;
    gpus=*) GPUS="${arg#*=}" ;;
    num_hints=*) NUM_HINTS="${arg#*=}" ;;
    sft_base_data=*) SFT_BASE_DATA="${arg#*=}" ;;
    run_id=*) RUN_ID_OVERRIDE="${arg#*=}" ;;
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
RL_RUN_ID="${RUN_ID}"

STEPS=(create_prompts sft_generate train_sft train_rl evaluate)
IFS=',' read -ra REQUESTED <<< "${PIPELINE}"
for step in "${REQUESTED[@]}"; do
  if [[ " ${STEPS[*]} " != *" ${step} "* ]]; then
    echo "Unknown pipeline step: ${step} (expected: ${STEPS[*]})" >&2
    exit 1
  fi
done
wants() { [[ ",${PIPELINE}," == *",$1,"* ]]; }

if [[ -z "${GEN_MODEL}" ]]; then
  GEN_MODEL="Qwen/Qwen3-14B"
  if [[ "${TASK}" == "sql" ]]; then
    GEN_MODEL="Qwen/Qwen3-32B"
  fi
fi

if [[ -n "${SFT_BASE_DATA}" ]]; then
  BASE_MODEL_DATA_NAME="${SFT_BASE_DATA}"
elif [[ "${TASK}" == "math" ]]; then
  BASE_MODEL_DATA_NAME="math_o3"
elif [[ "${TASK}" == "sql" ]]; then
  BASE_MODEL_DATA_NAME="sql_2"
else
  BASE_MODEL_DATA_NAME="${DATA_NAME}"
fi

STRIP_THINK=""
if [[ "${MODEL,,}" == *qwen3* ]]; then
  STRIP_THINK="--strip-think-tokens"
fi
PROMPTS_DIR="data/${DATA_NAME}/problems_with_format"
DS_DIR="data/${DATA_NAME}/sft_datasets"

echo "=== ${METHOD} pipeline: ${PIPELINE} | task=${TASK} data=${DATA_NAME} model=${MODEL} (${HF_MODEL})"

if wants create_prompts; then
  python -m pipeline create_prompts --task "${TASK}" --method "${METHOD}" --split all \
    --num-hints "${NUM_HINTS}" --data-name "${DATA_NAME}"
  for SPLIT in sft_train sft_val; do
    python -m pipeline create_prompts --task "${TASK}" --method hint_reference --split "${SPLIT}" \
      --num-hints "${NUM_HINTS}" --all-hint-levels --data-name "${DATA_NAME}"
  done
fi

if wants sft_generate; then
  for SPLIT in sft_train sft_val; do
    ATTEMPTS="data/${DATA_NAME}/.scratch/${SPLIT}__${METHOD}__teacher.json"
    python -m pipeline generate --task "${TASK}" --method hint_reference --async \
      --model "${GEN_MODEL}" --split "${SPLIT}" \
      --prompts "$(method_artifact_path "${PROMPTS_DIR}" "${SPLIT}" hint_reference all_levels .json)" \
      --output "${ATTEMPTS}" --num-samples 8 --sample-strategy all \
      --data-parallel-size "${GPUS}" --data-name "${DATA_NAME}"
    python -m scripts.build_abstain_sft "${ATTEMPTS}" "${PROMPTS_DIR}" "${DS_DIR}" \
      --split "${SPLIT}" --methods "${METHOD}"
  done
fi

if wants train_sft; then
  python -m pipeline train_sft \
    --task "${TASK}" --method "${METHOD}" --run-id "${RUN_ID}" \
    --base-model "$(method_model_path "${BASE_MODEL_DATA_NAME}" no_hint_reference rl "${RUN_ID}")" \
    --data-name "${DATA_NAME}" \
    --dataset "${DS_DIR}/sft_train__${METHOD}.json" \
    --eval-dataset "${DS_DIR}/sft_val__${METHOD}.json" \
    ${STRIP_THINK}
fi

if wants train_rl; then
  RL_RUN_ID="$(date +%m_%d)-${METHOD}-${RUN_ID}"
  python -m pipeline train_rl \
    --task "${TASK}" --method "${METHOD}" --run-id "${RUN_ID}" \
    --experiment-name "${RL_RUN_ID}" \
    --sft-model "models/${DATA_NAME}/${METHOD}_sft/${RUN_ID}/model" \
    --data-name "${DATA_NAME}" --overwrite \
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
