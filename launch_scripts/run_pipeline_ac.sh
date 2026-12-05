#!/bin/bash
# Full method_ac pipeline for one (task, model) combo:
#   create_prompts -> sft_generate -> train_sft -> train_rl -> evaluate
# By default train_sft starts from the baseline RL model, so run run_pipeline_baseline.sh
# (through train_rl) first; pass sft_from=base to start from the HF base model instead.
#
# Usage: bash run_pipeline_ac.sh <task> <model_short_name> <hf_base_model> <data_name> [backbone] [compose_k] [alpha] [base] [sft_data_desc] [key=value ...]
#   e.g. bash run_pipeline_ac.sh countdown qwen2.5-3b Qwen/Qwen2.5-3B countdown pipeline=create_prompts,sft_generate,train_sft,train_rl
# Positional arguments 5..9 are the launcher's (launch_train_jobs.sh) and are unused here.
#
# key=value options (any position):
#   pipeline=STEP[,STEP...]  steps to run (default: train_rl). They always run in pipeline
#                            order: create_prompts, sft_generate, train_sft, train_rl, evaluate.
#   gen_model=HF_ID          model that writes the SFT data (default: Qwen/Qwen3-14B; sql: Qwen/Qwen3-32B)
#   gpus=N                   data-parallel size for sft_generate and evaluate (default: 1)
#   num_hints=N              hint levels in the method_ac prompts (default: 5)
#   sft_from=baseline_rl|base  model train_sft starts from (default: baseline_rl;
#                            base = <hf_base_model>, i.e. method_ac from scratch; its
#                            run id becomes <model_short_name>_from_base so it does not
#                            overwrite baseline_rl-seeded runs)
#   sft_base_data=NAME       data namespace of the baseline RL model train_sft starts from
#                            (default: math_o3 for math, sql_2 for sql, else <data_name>)
#   run_id=ID               SFT/input run ID (default: <model_short_name>[_from_base]).
#                            For evaluate-only, the exact existing RL folder name.
# New RL runs use MM_DD-method_ac-<run_id>; evaluation in the same pipeline follows it.

set -euo pipefail

PIPELINE="train_rl"
GEN_MODEL=""
GPUS=1
NUM_HINTS=5
SFT_BASE_DATA=""
SFT_FROM="baseline_rl"
RUN_ID_OVERRIDE=""
POSITIONAL=()
for arg in "$@"; do
  case "${arg}" in
    pipeline=*) PIPELINE="${arg#*=}" ;;
    gen_model=*) GEN_MODEL="${arg#*=}" ;;
    gpus=*) GPUS="${arg#*=}" ;;
    num_hints=*) NUM_HINTS="${arg#*=}" ;;
    sft_base_data=*) SFT_BASE_DATA="${arg#*=}" ;;
    sft_from=*) SFT_FROM="${arg#*=}" ;;
    run_id=*) RUN_ID_OVERRIDE="${arg#*=}" ;;
    *=*) echo "Unknown option: ${arg}" >&2; exit 1 ;;
    *) POSITIONAL+=("${arg}") ;;
  esac
done
set -- "${POSITIONAL[@]+"${POSITIONAL[@]}"}"
if [[ $# -lt 4 ]]; then
  sed -n '2,24p' "$0" >&2
  exit 1
fi

TASK="$1"
MODEL="$2"
HF_MODEL="$3"
DATA_NAME="$4"
RUN_ID="${MODEL}"
METHOD="method_ac"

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

# The baseline_rl model used to seed train_sft lives under a fixed
# data/model namespace per task family, regardless of which DATA_NAME
# variant is being trained on: math_* reuses math_o3's baseline_rl model,
# and all sql_* tasks reuse sql_2's baseline_rl model.
if [[ -n "${SFT_BASE_DATA}" ]]; then
  BASE_MODEL_DATA_NAME="${SFT_BASE_DATA}"
elif [[ "${TASK}" == "math" ]]; then
  BASE_MODEL_DATA_NAME="math_o3"
elif [[ "${TASK}" == "sql" ]]; then
  BASE_MODEL_DATA_NAME="sql_2"
else
  BASE_MODEL_DATA_NAME="${DATA_NAME}"
fi
case "${SFT_FROM}" in
  baseline_rl) SFT_BASE_MODEL="models/${BASE_MODEL_DATA_NAME}/baseline_rl/${RUN_ID}/model" ;;
  base) SFT_BASE_MODEL="${HF_MODEL}"; RUN_ID="${MODEL}_from_base" ;;
  *) echo "Unknown sft_from: ${SFT_FROM} (expected: baseline_rl, base)" >&2; exit 1 ;;
esac

if [[ -n "${RUN_ID_OVERRIDE}" ]]; then
  RUN_ID="${RUN_ID_OVERRIDE}"
fi
RL_RUN_ID="${RUN_ID}"

echo "=== ${METHOD} pipeline: ${PIPELINE} | task=${TASK} data=${DATA_NAME} model=${MODEL} (${HF_MODEL})"

if wants create_prompts; then
  # Covers the rl_gen_train/rl_gen_val splits that method_ac's RL run trains on.
  python -m pipeline create_prompts --task "${TASK}" --method "${METHOD}" --split all \
    --num-hints "${NUM_HINTS}" --data-name "${DATA_NAME}"
fi

if wants sft_generate; then
  # Writes data/${DATA_NAME}/sft_datasets/{sft_train,sft_val}__method_ac.json, which
  # train_sft finds by default. generate resumes from an existing output.
  for SPLIT in sft_train sft_val; do
    python -m pipeline generate --task "${TASK}" --method "${METHOD}" --async \
      --model "${GEN_MODEL}" --split "${SPLIT}" \
      --num-samples 8 --sample-strategy random_correct \
      --data-parallel-size "${GPUS}" \
      --data-name "${DATA_NAME}"
  done
fi

if wants train_sft; then
  python -m pipeline train_sft \
    --task "${TASK}" \
    --method "${METHOD}" \
    --run-id "${RUN_ID}" \
    --base-model "${SFT_BASE_MODEL}" \
    --data-name "${DATA_NAME}" \
    ${STRIP_THINK}
fi

if wants train_rl; then
  RL_RUN_ID="$(date +%m_%d)-${METHOD}-${RUN_ID}"
  python -m pipeline train_rl \
    --task "${TASK}" \
    --method "${METHOD}" \
    --run-id "${RUN_ID}" \
    --experiment-name "${RL_RUN_ID}" \
    --sft-model "models/${DATA_NAME}/method_ac_sft/${RUN_ID}/model" \
    --data-name "${DATA_NAME}" \
    --overwrite  \
    --override actor_rollout_ref.rollout.val_kwargs.do_sample=True \
               actor_rollout_ref.rollout.val_kwargs.temperature=1 \
               actor_rollout_ref.rollout.val_kwargs.n=1 \
               data.filter_overlong_prompts=True \
               data.filter_overlong_prompts_workers=8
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
