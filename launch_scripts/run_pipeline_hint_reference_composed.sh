#!/bin/bash
# Full hint_reference_composed (formerly method_ac_composed) pipeline: K problems per
# datapoint, each prompt a fixed subset of subparts given with their full solution
# (all 2^K subsets), answered in <answer_i> tags (math, countdown and leetcode).
#   create_prompts -> sft_generate -> train_sft -> train_rl -> evaluate
# train_sft starts from a trained no_hint_reference RL model (INIT_RUN_ID), which by
# default also writes the single-problem traces that get stitched into SFT data.
#
# Usage: bash run_pipeline_hint_reference_composed.sh KEY=VALUE ...
#   e.g. bash run_pipeline_hint_reference_composed.sh TASK=countdown MODEL=qwen2.5-3b \
#          HF_MODEL=Qwen/Qwen2.5-3B DATA_NAME=countdown \
#          INIT_RUN_ID=12_04-no_hint_reference-qwen2.5-3b PIPELINE=create_prompts,sft_generate,train_sft,train_rl
# All arguments are named; keys are case-insensitive. Required:
#   TASK=NAME                math, countdown or leetcode
#   MODEL=SHORT_NAME         model short name used in run IDs (e.g. qwen3-4b)
#   HF_MODEL=HF_ID           Hugging Face base model (recorded in the banner only)
#   DATA_NAME=NAME           data/models namespace (e.g. math_o3)
# Required with train_sft, and with sft_generate unless GEN_MODEL is given:
#   INIT_RUN_ID=ID           no_hint_reference RL run folder train_sft starts from, i.e.
#                            models/<DATA_NAME>/no_hint_reference_rl/<INIT_RUN_ID>/model
# Optional:
#   PIPELINE=STEP[,STEP...]  steps to run (default: train_rl). They always run in pipeline
#                            order: create_prompts, sft_generate, train_sft, train_rl, evaluate.
#   COMPOSE_K=K              problems per datapoint (default: 2)
#   GEN_MODEL=HF_ID|PATH     model that wrote (or writes) the single-problem no_hint_reference
#                            SFT traces that get stitched (default: the INIT_RUN_ID model)
#   STITCH_ROUNDS=N          disjoint groupings of the solved SFT problems (default: 1)
#   GPUS=N                   data-parallel size for sft_generate and evaluate (default: 1)
#   COMPOSE_AGGREGATE=AGG    RL reward over subparts: mean (partial credit) or min (all K
#                            correct) (default: mean)
#   TOTAL_STEPS=N            train_rl steps (default: 400)
#   EVAL_SPLIT=NAME          prompts split evaluate runs on (default: rl_val for leetcode_o3, else eval)
#   RUN_ID_SFT=ID            SFT run folder and wandb name that train_sft writes and train_rl
#                            starts from (default: MM_DD-hint_reference_composed-<MODEL>-k<K>-stitched,
#                            today's date).
#   RUN_ID_RL=ID             RL run folder and wandb name that train_rl writes and evaluate
#                            reads (default: MM_DD-hint_reference_composed-<MODEL>-k<K>-stitched-<COMPOSE_AGGREGATE>,
#                            today's date, independent of RUN_ID_SFT).
# sft_generate stitches the single-problem no_hint_reference SFT traces of GEN_MODEL,
# data/<DATA_NAME>/sft_datasets/{sft_train,sft_val}__no_hint_reference__<gen>.json
# (<gen> = lowercased GEN_MODEL short name, as run_pipeline_no_hint_reference.sh names them;
# <INIT_RUN_ID> for the default GEN_MODEL),
# into K-problem groups formed from the problems that have a correct trace, writing
# {sft_train,sft_val}__hint_reference_composed__k<K>__stitched-<gen>.json
# (with a -r<STITCH_ROUNDS> suffix when STITCH_ROUNDS > 1).
# A trace file that does not exist yet is generated first, exactly as
# run_pipeline_no_hint_reference.sh sft_generate would.
# For train_rl alone, pass RUN_ID_SFT unless the SFT run is from today; for evaluate
# alone, pass RUN_ID_RL with the existing RL folder name. COMPOSE_K must match the runs.

set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/lib/method_paths.sh"

usage() { sed -n '2,49p' "$0" >&2; exit 1; }

TASK=""
MODEL=""
HF_MODEL=""
DATA_NAME=""
INIT_RUN_ID=""
PIPELINE="train_rl"
COMPOSE_K=2
GEN_MODEL=""
EVAL_SPLIT=""
STITCH_ROUNDS=1
GPUS=1
COMPOSE_AGGREGATE="mean"
TOTAL_STEPS=400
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
    INIT_RUN_ID) INIT_RUN_ID="${value}" ;;
    PIPELINE) PIPELINE="${value}" ;;
    COMPOSE_K) COMPOSE_K="${value}" ;;
    GEN_MODEL) GEN_MODEL="${value}" ;;
    STITCH_ROUNDS) STITCH_ROUNDS="${value}" ;;
    GPUS) GPUS="${value}" ;;
    COMPOSE_AGGREGATE) COMPOSE_AGGREGATE="${value}" ;;
    TOTAL_STEPS) TOTAL_STEPS="${value}" ;;
    EVAL_SPLIT) EVAL_SPLIT="${value}" ;;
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

METHOD="hint_reference_composed"
case "${TASK}" in
  math|countdown|leetcode) ;;
  *) echo "${METHOD} supports only math, countdown and leetcode (got: ${TASK})" >&2; exit 1 ;;
esac
case "${COMPOSE_AGGREGATE}" in
  mean|min) ;;
  *) echo "Unknown COMPOSE_AGGREGATE: ${COMPOSE_AGGREGATE} (expected mean or min)" >&2; exit 1 ;;
esac

# leetcode_o3's eval split is much harder than its training data, so evaluate on held-out rl_val.
if [[ -z "${EVAL_SPLIT}" ]]; then
  if [[ "${DATA_NAME}" == leetcode_o3 ]]; then EVAL_SPLIT=rl_val; else EVAL_SPLIT=eval; fi
fi

STEPS=(create_prompts sft_generate train_sft train_rl evaluate)
IFS=',' read -ra REQUESTED <<< "${PIPELINE}"
for step in "${REQUESTED[@]}"; do
  if [[ " ${STEPS[*]} " != *" ${step} "* ]]; then
    echo "Unknown pipeline step: ${step} (expected: ${STEPS[*]})" >&2
    exit 1
  fi
done
wants() { [[ ",${PIPELINE}," == *",$1,"* ]]; }

# no_hint_reference uses 2048 response tokens; one composed response answers all K subparts.
MAX_RESPONSE_LENGTH=$((2048 * COMPOSE_K))
# no_hint_reference prompts get 2048 tokens; a composed prompt holds K problems.
MAX_PROMPT_LENGTH=$((2048 * COMPOSE_K))
# SFT sequences hold the prompt plus the response.
SFT_MAX_LENGTH=$((MAX_PROMPT_LENGTH + MAX_RESPONSE_LENGTH))

# See run_pipeline_no_hint_reference.sh: Qwen3 needs its <think> special tokens stripped.
STRIP_THINK=""
if [[ "${MODEL,,}" == *qwen3* ]]; then
  STRIP_THINK="--strip-think-tokens"
fi

# Pinned once so a midnight rollover cannot split train_rl's output from evaluate's input.
TODAY="$(date +%m_%d)"
RUN_ID_SFT="${RUN_ID_SFT:-${TODAY}-${METHOD}-${MODEL}-k${COMPOSE_K}-stitched}"
RUN_ID_RL="${RUN_ID_RL:-${TODAY}-${METHOD}-${MODEL}-k${COMPOSE_K}-stitched-${COMPOSE_AGGREGATE}}"

DS_DIR="data/${DATA_NAME}/sft_datasets"
echo "=== ${METHOD} pipeline: ${PIPELINE} | task=${TASK} data=${DATA_NAME} model=${MODEL} (${HF_MODEL}) k=${COMPOSE_K}"

INIT_MODEL=""
if wants train_sft || { wants sft_generate && [[ -z "${GEN_MODEL}" ]]; }; then
  if [[ -z "${INIT_RUN_ID}" ]]; then
    echo "train_sft, and sft_generate without GEN_MODEL, need" \
      "INIT_RUN_ID=<no_hint_reference RL run folder> under models/${DATA_NAME}/" >&2
    exit 1
  fi
  INIT_MODEL="$(method_model_path "${DATA_NAME}" no_hint_reference rl "${INIT_RUN_ID}")"
  if [[ ! -e "${INIT_MODEL}" ]]; then
    echo "no_hint_reference RL model not found: ${INIT_MODEL}" >&2
    exit 1
  fi
  if wants train_sft; then
    echo "=== train_sft starts from ${INIT_MODEL}"
  fi
fi

GEN_MODEL="${GEN_MODEL:-${INIT_MODEL}}"
GEN=""
SFT_DESC=""
if [[ -n "${GEN_MODEL}" ]]; then
  GEN="$(gen_model_short "${GEN_MODEL}")"
  SFT_DESC="k${COMPOSE_K}__stitched-${GEN}"
  if (( STITCH_ROUNDS > 1 )); then
    SFT_DESC+="-r${STITCH_ROUNDS}"
  fi
  echo "=== SFT data: ${DS_DIR}/{sft_train,sft_val}__${METHOD}__${SFT_DESC}.json," \
    "stitched from ${DS_DIR}/{sft_train,sft_val}__no_hint_reference__${GEN}.json (GEN_MODEL=${GEN_MODEL})"
fi

if wants create_prompts; then
  # Same disjoint groups as no_hint_reference_composed, each emitted with all 2^K hint subsets.
  python -m pipeline create_prompts --task "${TASK}" --method "${METHOD}" \
    --compose-k "${COMPOSE_K}" --split all --data-name "${DATA_NAME}"
fi

if wants sft_generate; then
  for SPLIT in sft_train sft_val; do
    SOURCE="$(method_artifact_path "${DS_DIR}" "${SPLIT}" no_hint_reference "${GEN}" .json)"
    if [[ ! -f "${SOURCE}" ]] && ! compgen -G "${SOURCE%.json}.shard*.json" > /dev/null; then
      echo "=== ${SOURCE} not found; generating it as run_pipeline_no_hint_reference.sh sft_generate does"
      PROMPT_STEM="data/${DATA_NAME}/problems_with_format/${SPLIT}__no_hint_reference"
      if [[ ! -f "${PROMPT_STEM}.json" ]] && ! compgen -G "${PROMPT_STEM}.shard*.json" > /dev/null; then
        python -m pipeline create_prompts --task "${TASK}" --method no_hint_reference --split "${SPLIT}" \
          --data-name "${DATA_NAME}"
      fi
      python -m pipeline generate --task "${TASK}" --method no_hint_reference --async \
        --model "${GEN_MODEL}" --split "${SPLIT}" \
        --num-samples 8 --sample-strategy random_correct \
        --data-parallel-size "${GPUS}" \
        --data-name "${DATA_NAME}" \
        --output "${SOURCE}"
    fi
    # SFT groups are formed from solved problems only, independently of create_prompts.
    python -m pipeline stitch_composed_sft --task "${TASK}" --method "${METHOD}" \
      --compose-k "${COMPOSE_K}" --split "${SPLIT}" --source "${SOURCE}" --rounds "${STITCH_ROUNDS}" \
      --data-name "${DATA_NAME}" \
      --output "$(method_artifact_path "${DS_DIR}" "${SPLIT}" "${METHOD}" "${SFT_DESC}" .json)"
  done
fi

if wants train_sft; then
  python -m pipeline train_sft \
    --task "${TASK}" \
    --method "${METHOD}" \
    --compose-k "${COMPOSE_K}" \
    --run-id "${RUN_ID_SFT}" \
    --experiment-name "${RUN_ID_SFT}" \
    --base-model "${INIT_MODEL}" \
    --data-name "${DATA_NAME}" \
    --max-length "${SFT_MAX_LENGTH}" \
    --dataset "$(method_artifact_path "${DS_DIR}" sft_train "${METHOD}" "${SFT_DESC}" .json)" \
    --eval-dataset "$(method_artifact_path "${DS_DIR}" sft_val "${METHOD}" "${SFT_DESC}" .json)" \
    ${STRIP_THINK}
fi

if wants train_rl; then
  python -m pipeline train_rl \
    --task "${TASK}" \
    --method "${METHOD}" \
    --compose-k "${COMPOSE_K}" \
    --run-id "${RUN_ID_SFT}" \
    --experiment-name "${RUN_ID_RL}" \
    --sft-model "$(method_model_path "${DATA_NAME}" "${METHOD}" sft "${RUN_ID_SFT}")" \
    --data-name "${DATA_NAME}" \
    --total-steps "${TOTAL_STEPS}" \
    --max-prompt-length "${MAX_PROMPT_LENGTH}" \
    --max-response-length "${MAX_RESPONSE_LENGTH}" \
    --overwrite \
    --reward-kwargs compose_aggregate="${COMPOSE_AGGREGATE}" \
    --override actor_rollout_ref.rollout.val_kwargs.do_sample=True \
               actor_rollout_ref.rollout.val_kwargs.temperature=1 \
               actor_rollout_ref.rollout.val_kwargs.n=1 \
               data.filter_overlong_prompts=True \
               data.filter_overlong_prompts_workers=8
fi

if wants evaluate; then
  python -m pipeline evaluate \
    --task "${TASK}" \
    --method "${METHOD}" \
    --compose-k "${COMPOSE_K}" \
    --run-id "${RUN_ID_RL}" \
    --data-name "${DATA_NAME}" \
    --model rl \
    --data-parallel-size "${GPUS}" \
    --async \
    --num-samples 10 \
    --split "${EVAL_SPLIT}"
fi
