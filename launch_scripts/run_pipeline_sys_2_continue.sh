#!/bin/bash
# Full sys_2_continue (formerly method_b) pipeline for one (task, model) combo:
#   create_prompts -> sft_generate -> train_sft -> train_rl -> evaluate
# train_sft starts from the no_hint_reference RL model, so run
# run_pipeline_no_hint_reference.sh (through train_rl) first.
#
# Usage: bash run_pipeline_sys_2_continue.sh <task> <model_short_name> <hf_base_model> <data_name> [backbone] [compose_k] [alpha] [base] [sft_data_desc] [key=value ...]
#   e.g. bash run_pipeline_sys_2_continue.sh countdown qwen2.5-3b Qwen/Qwen2.5-3B countdown true 2 0.5 0.1 "" pipeline=create_prompts,sft_generate,train_sft,train_rl
# Arguments 5, 6 and 9 are unused.
# alpha (default 0.5) is hint_penalty_alpha for the quadratic hint penalty and
# base (default 0.1) is hint_penalty_base, a fixed cost once any hint is used.
# Both are embedded in the RL run id as _quad-a<alpha>_b<base>.
#
# key=value options (any position):
#   pipeline=STEP[,STEP...]  steps to run (default: train_rl). They always run in pipeline
#                            order: create_prompts, sft_generate, train_sft, train_rl, evaluate.
#   gen_model=HF_ID          model that writes the SFT data (default: Qwen/Qwen3-14B; sql: Qwen/Qwen3-32B)
#   gpus=N                   data-parallel size for sft_generate and evaluate (default: 1)
#   sft_base_data=NAME       data namespace of the no_hint_reference RL model train_sft starts from
#                            (default: math_o1 for math, sql_conceptual for sql, else <data_name>)
#   run_id=ID               SFT/input run ID (default: <model_short_name>).
#                            For evaluate-only, the exact existing RL folder name.
# New RL runs use MM_DD-sys_2_continue-<run_id>_quad-a<alpha>_b<base>;
# evaluation in the same pipeline follows that dated run.
# Runs and SFT data from before the rename are read under their method_b names.
# Environment (as in run_sft_data.sh MODE=hints): HINT_MIX (default 0:0.4,1:0.3,2:0.3),
# MAX_HINTS (default 2, must match HINT_MIX's keys), SUFFIX (default hintmix).

set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/lib/method_paths.sh"

PIPELINE="train_rl"
GEN_MODEL=""
GPUS=1
SFT_BASE_DATA=""
RUN_ID_OVERRIDE=""
POSITIONAL=()
for arg in "$@"; do
  case "${arg}" in
    pipeline=*) PIPELINE="${arg#*=}" ;;
    gen_model=*) GEN_MODEL="${arg#*=}" ;;
    gpus=*) GPUS="${arg#*=}" ;;
    sft_base_data=*) SFT_BASE_DATA="${arg#*=}" ;;
    run_id=*) RUN_ID_OVERRIDE="${arg#*=}" ;;
    *=*) echo "Unknown option: ${arg}" >&2; exit 1 ;;
    *) POSITIONAL+=("${arg}") ;;
  esac
done
set -- "${POSITIONAL[@]+"${POSITIONAL[@]}"}"
if [[ $# -lt 4 ]]; then
  sed -n '2,26p' "$0" >&2
  exit 1
fi

TASK="$1"
MODEL="$2"
HF_MODEL="$3"
DATA_NAME="$4"
ALPHA="${7:-0.5}"
BASE="${8:-0.1}"
RUN_ID="${RUN_ID_OVERRIDE:-${MODEL}}"
METHOD="sys_2_continue"
RL_INPUT_RUN_ID="${RUN_ID}_quad-a${ALPHA}_b${BASE}"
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

if [[ -z "${GEN_MODEL}" ]]; then
  GEN_MODEL="Qwen/Qwen3-14B"
  if [[ "${TASK}" == "sql" ]]; then
    GEN_MODEL="Qwen/Qwen3-32B"
  fi
fi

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

# The no_hint_reference RL model used to seed train_sft lives under a fixed
# data/model namespace per task family, regardless of which DATA_NAME
# variant is being trained on: math_o2 reuses math_o1's model,
# and all sql_* tasks reuse sql_conceptual's model.
if [[ -n "${SFT_BASE_DATA}" ]]; then
  BASE_MODEL_DATA_NAME="${SFT_BASE_DATA}"
elif [[ "${TASK}" == "math" ]]; then
  BASE_MODEL_DATA_NAME="math_o1"
elif [[ "${TASK}" == "sql" ]]; then
  BASE_MODEL_DATA_NAME="sql_conceptual"
else
  BASE_MODEL_DATA_NAME="${DATA_NAME}"
fi

# sft_generate writes sft_{train,val}__sys_2_continue__<SUFFIX>.json; the default
# lookup expects no suffix, so point train_sft at the suffixed files.
HINT_MIX="${HINT_MIX:-0:0.4,1:0.3,2:0.3}"
MAX_HINTS="${MAX_HINTS:-2}"
SUFFIX="${SUFFIX:-hintmix}"
DS_DIR="data/${DATA_NAME}/sft_datasets"
TRAIN_SUFFIX="${SUFFIX}"
if [[ "${DATA_NAME}" == "sql_2" ]]; then
  TRAIN_SUFFIX="${SUFFIX}_upsampled"
fi

echo "=== ${METHOD} pipeline: ${PIPELINE} | task=${TASK} data=${DATA_NAME} model=${MODEL} (${HF_MODEL})"

if wants create_prompts; then
  # The no_hint_reference prompts feed sft_generate's no-hint probe.
  for PROMPT_METHOD in no_hint_reference "${METHOD}"; do
    python -m pipeline create_prompts --task "${TASK}" --method "${PROMPT_METHOD}" --split all \
      --data-name "${DATA_NAME}"
  done
fi

if wants sft_generate; then
  for SPLIT in sft_train sft_val; do
    PROBE="data/${DATA_NAME}/.scratch/${SPLIT}__no_hint_reference__probe.json"
    # generate resumes from existing outputs, so remove them to regenerate from scratch
    rm -f "${PROBE}" "${DS_DIR}/${SPLIT}__${METHOD}__${SUFFIX}.json"

    python -m pipeline generate --task "${TASK}" --method no_hint_reference --async \
      --model "${GEN_MODEL}" --split "${SPLIT}" --no-hints --num-samples 8 \
      --data-parallel-size "${GPUS}" \
      --data-name "${DATA_NAME}" \
      --output "${PROBE}"

    # Schedule hints from that probe -- harder problems get more -- and oversample
    # until the worst hint bucket is half correct.
    python -m pipeline generate --task "${TASK}" --method "${METHOD}" --async \
      --model "${GEN_MODEL}" --split "${SPLIT}" --max-hints "${MAX_HINTS}" \
      --hint-schedule "${PROBE}" \
      --hint-mix "${HINT_MIX}" --target-correct-rate 0.5 \
      --data-parallel-size "${GPUS}" \
      --output "${DS_DIR}/${SPLIT}__${METHOD}__${SUFFIX}.json" \
      --data-name "${DATA_NAME}"
  done
fi

if wants train_sft; then
  python -m pipeline train_sft \
    --task "${TASK}" \
    --method "${METHOD}" \
    --run-id "${RUN_ID}" \
    --base-model "$(method_model_path "${BASE_MODEL_DATA_NAME}" no_hint_reference rl "${RUN_ID}")" \
    --data-name "${DATA_NAME}" \
    --dataset "$(method_artifact_path "${DS_DIR}" sft_train "${METHOD}" "${TRAIN_SUFFIX}" .json)" \
    --eval-dataset "$(method_artifact_path "${DS_DIR}" sft_val "${METHOD}" "${SUFFIX}" .json)" \
    ${STRIP_THINK}
fi

if wants train_rl; then
  RL_RUN_ID="$(date +%m_%d)-${METHOD}-${RL_INPUT_RUN_ID}"
  python -m pipeline train_rl \
    --task "${TASK}" \
    --method "${METHOD}" \
    --run-id "${RL_INPUT_RUN_ID}" \
    --experiment-name "${RL_RUN_ID}" \
    --sft-model "$(method_model_path "${DATA_NAME}" "${METHOD}" sft "${RUN_ID}")" \
    --data-name "${DATA_NAME}" \
    --overwrite \
    --test-freq 25 \
    --save-hint-bests \
    --keep-checkpoints \
    --reward-kwargs hint_penalty=0.1 hint_penalty_shape=quadratic hint_penalty_alpha=${ALPHA} hint_penalty_base=${BASE} \
    --override algorithm.norm_adv_by_std_in_grpo=False \
    --override actor_rollout_ref.rollout.val_kwargs.do_sample=True \
               actor_rollout_ref.rollout.val_kwargs.temperature=1 \
               actor_rollout_ref.rollout.val_kwargs.n=1
               # add actor_rollout_ref.actor.loss_agg_mode=seq-mean-token-mean above to change loss aggregation
fi

if wants evaluate; then
  python -m pipeline evaluate \
    --task "${TASK}" \
    --method "${METHOD}" \
    --run-id "${RL_RUN_ID}" \
    --data-name "${DATA_NAME}" \
    --model rl \
    --data-parallel-size "${GPUS}" \
    --async \
    --num-samples 10
fi
