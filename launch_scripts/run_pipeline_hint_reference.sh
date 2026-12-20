#!/bin/bash
# Full hint_reference (formerly method_ac) pipeline for one (task, model) combo:
#   create_prompts -> sft_generate -> train_sft -> train_rl -> evaluate
# train_sft starts from the HF base model.
#
# Usage: bash run_pipeline_hint_reference.sh KEY=VALUE ...
#   e.g. bash run_pipeline_hint_reference.sh TASK=countdown MODEL=qwen2.5-3b \
#          HF_MODEL=Qwen/Qwen2.5-3B DATA_NAME=countdown PIPELINE=create_prompts,sft_generate,train_sft,train_rl
# All arguments are named; keys are case-insensitive. Required:
#   TASK=NAME                task (math, countdown, sql, leetcode, ...)
#   MODEL=SHORT_NAME         model short name used in run IDs (e.g. qwen3-4b)
#   HF_MODEL=HF_ID           Hugging Face base model train_sft starts from
#   DATA_NAME=NAME           data/models namespace (e.g. math_o3)
# Optional:
#   PIPELINE=STEP[,STEP...]  steps to run (default: train_rl). They always run in pipeline
#                            order: create_prompts, sft_generate, train_sft, train_rl, evaluate.
#   GEN_MODEL=HF_ID          model that writes the SFT data (default: Qwen/Qwen3-14B; sql: Qwen/Qwen3-32B).
#                            The SFT data is named by it:
#                            data/<DATA_NAME>/sft_datasets/{sft_train,sft_val}__hint_reference__<gen>.json,
#                            <gen> = lowercased GEN_MODEL short name (e.g. qwen3-14b).
#   GPUS=N                   data-parallel size for sft_generate and evaluate (default: 1)
#   EVAL_SPLIT=NAME          prompts split evaluate runs on (default: rl_val for leetcode_o3, else eval)
#   NUM_HINTS=N              hint levels in the hint_reference prompts (default: 5)
#   RUN_ID_SFT=ID            SFT run folder and wandb name that train_sft writes and train_rl
#                            starts from (default: MM_DD-hint_reference-<MODEL>, today's date).
#   RUN_ID_RL=ID             RL run folder and wandb name that train_rl writes and evaluate
#                            reads (default: MM_DD-hint_reference-<MODEL>, today's date,
#                            independent of RUN_ID_SFT).
# For train_rl alone, pass RUN_ID_SFT unless the SFT run is from today; for evaluate
# alone, pass RUN_ID_RL with the existing RL folder name.

set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/lib/method_paths.sh"

usage() { sed -n '2,30p' "$0" >&2; exit 1; }

TASK=""
MODEL=""
HF_MODEL=""
DATA_NAME=""
PIPELINE="train_rl"
GEN_MODEL=""
GPUS=1
EVAL_SPLIT=""
NUM_HINTS=5
RUN_ID_SFT=""
RUN_ID_RL=""
for arg in "$@"; do
  if [[ "${arg}" != *=* ]]; then
    echo "Expected KEY=VALUE, got: ${arg}" >&2
    usage
  fi
  key="${arg%%=*}"
  value="${arg#*=}"
  case "${key^^}" in
    TASK) TASK="${value}" ;;
    MODEL) MODEL="${value}" ;;
    HF_MODEL) HF_MODEL="${value}" ;;
    DATA_NAME) DATA_NAME="${value}" ;;
    PIPELINE) PIPELINE="${value}" ;;
    GEN_MODEL) GEN_MODEL="${value}" ;;
    GPUS) GPUS="${value}" ;;
    EVAL_SPLIT) EVAL_SPLIT="${value}" ;;
    NUM_HINTS) NUM_HINTS="${value}" ;;
    RUN_ID_SFT) RUN_ID_SFT="${value}" ;;
    RUN_ID_RL) RUN_ID_RL="${value}" ;;
    *) echo "Unknown option: ${arg}" >&2; usage ;;
  esac
done
for required in TASK MODEL HF_MODEL DATA_NAME; do
  if [[ -z "${!required}" ]]; then
    echo "Missing required ${required}=..." >&2
    usage
  fi
done

METHOD="hint_reference"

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

TODAY="$(date +%m_%d)"
RUN_ID_SFT="${RUN_ID_SFT:-${TODAY}-${METHOD}-${MODEL}}"
RUN_ID_RL="${RUN_ID_RL:-${TODAY}-${METHOD}-${MODEL}}"
# leetcode_o3's eval split is much harder than its training data, so evaluate on held-out rl_val.
if [[ -z "${EVAL_SPLIT}" ]]; then
  if [[ "${DATA_NAME}" == leetcode_o3 ]]; then EVAL_SPLIT=rl_val; else EVAL_SPLIT=eval; fi
fi

DS_DIR="data/${DATA_NAME}/sft_datasets"
SFT_SUFFIX="$(gen_model_short "${GEN_MODEL}")"

echo "=== ${METHOD} pipeline: ${PIPELINE} | task=${TASK} data=${DATA_NAME} model=${MODEL} (${HF_MODEL})"
echo "=== SFT data: ${DS_DIR}/{sft_train,sft_val}__${METHOD}__${SFT_SUFFIX}.json (GEN_MODEL=${GEN_MODEL})"

if wants create_prompts; then
  python -m pipeline create_prompts --task "${TASK}" --method "${METHOD}" --split all \
    --num-hints "${NUM_HINTS}" --data-name "${DATA_NAME}"
fi

if wants sft_generate; then
  # generate resumes from an existing output.
  for SPLIT in sft_train sft_val; do
    python -m pipeline generate --task "${TASK}" --method "${METHOD}" --async \
      --model "${GEN_MODEL}" --split "${SPLIT}" \
      --num-samples 8 --sample-strategy random_correct \
      --data-parallel-size "${GPUS}" \
      --data-name "${DATA_NAME}" \
      --output "$(method_artifact_path "${DS_DIR}" "${SPLIT}" "${METHOD}" "${SFT_SUFFIX}" .json)"
  done
fi

if wants train_sft; then
  python -m pipeline train_sft \
    --task "${TASK}" \
    --method "${METHOD}" \
    --run-id "${RUN_ID_SFT}" \
    --experiment-name "${RUN_ID_SFT}" \
    --base-model "${HF_MODEL}" \
    --data-name "${DATA_NAME}" \
    --dataset "$(method_artifact_path "${DS_DIR}" sft_train "${METHOD}" "${SFT_SUFFIX}" .json)" \
    --eval-dataset "$(method_artifact_path "${DS_DIR}" sft_val "${METHOD}" "${SFT_SUFFIX}" .json)" \
    ${STRIP_THINK}
fi

if wants train_rl; then
  python -m pipeline train_rl \
    --task "${TASK}" \
    --method "${METHOD}" \
    --run-id "${RUN_ID_SFT}" \
    --experiment-name "${RUN_ID_RL}" \
    --sft-model "$(method_model_path "${DATA_NAME}" "${METHOD}" sft "${RUN_ID_SFT}")" \
    --data-name "${DATA_NAME}" \
    --overwrite  \
    --override trainer.val_before_train=True \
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
    --run-id "${RUN_ID_RL}" \
    --data-name "${DATA_NAME}" \
    --model rl \
    --data-parallel-size "${GPUS}" \
    --async \
    --num-samples 10 \
    --split "${EVAL_SPLIT}"
fi
