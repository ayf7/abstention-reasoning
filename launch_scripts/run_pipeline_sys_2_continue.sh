#!/bin/bash
# Full sys_2_continue (formerly method_b) pipeline for one (task, model) combo:
#   create_prompts -> sft_generate -> train_sft -> train_rl -> evaluate
# train_sft starts from a trained no_hint_reference RL model, so run
# run_pipeline_no_hint_reference.sh (through train_rl) first.
#
# Usage: bash run_pipeline_sys_2_continue.sh KEY=VALUE ...
#   e.g. bash run_pipeline_sys_2_continue.sh TASK=countdown MODEL=qwen2.5-3b \
#          HF_MODEL=Qwen/Qwen2.5-3B DATA_NAME=countdown \
#          INIT_RUN_ID=12_04-no_hint_reference-qwen2.5-3b PIPELINE=create_prompts,sft_generate,train_sft,train_rl
# All arguments are named; keys are case-insensitive. Required:
#   TASK=NAME                task (math, countdown, sql, leetcode, ...)
#   MODEL=SHORT_NAME         model short name used in run IDs (e.g. qwen3-4b)
#   HF_MODEL=HF_ID           Hugging Face base model of the no_hint_reference run (e.g. Qwen/Qwen3-4B-Base)
#   DATA_NAME=NAME           data/models namespace (e.g. math_o3)
# Required with train_sft:
#   INIT_RUN_ID=ID           no_hint_reference RL run folder train_sft starts from, i.e.
#                            models/<INIT_DATA_NAME>/no_hint_reference_rl/<INIT_RUN_ID>/model
# Optional:
#   PIPELINE=STEP[,STEP...]  steps to run (default: train_rl). They always run in pipeline
#                            order: create_prompts, sft_generate, train_sft, train_rl, evaluate.
#   INIT_DATA_NAME=NAME      namespace of the INIT_RUN_ID model (default: DATA_NAME)
#   GEN_MODEL=HF_ID          model that writes the SFT data (default: Qwen/Qwen3-14B; sql: Qwen/Qwen3-32B)
#   GPUS=N                   data-parallel size for sft_generate and evaluate (default: 1)
#   EVAL_SPLIT=NAME          prompts split evaluate runs on (default: rl_val for leetcode_o3, else eval)
#   ALPHA=X                  hint_penalty_alpha of the quadratic hint penalty (default: 1.5)
#   BASE=X                   hint_penalty_base, a fixed cost once any hint is used (default: 0.05)
#   HINT_MIX=SPEC            sft_generate hint mix (default: math_o2 0:0.4,1:0.3,2:0.3;
#                            otherwise 0:0.3,1:0.2,2:0.2,3:0.2,4:0.15,5:0.15)
#   MAX_HINTS=N              sft_generate max hints, must match HINT_MIX's keys
#                            (default: the largest HINT_MIX key)
#   SFT_DATA_SUFFIX=NAME     SFT data file suffix; the GEN_MODEL short name is appended,
#                            e.g. hintmix-qwen3-14b (default: hintmix)
#   THINK_BUDGET=N           train_rl think_budget; evaluation reads the saved training config
#                            (default: unset, the method's 2048)
#   MAX_NEW_TOKENS=N         sft_generate budget of GEN_MODEL's own tokens (hints excluded)
#                            (default: 2048); other values add -t<N> to SFT data/probe names
#   SFT_MAX_LENGTH=N         train_sft --max-length, prompt + response with hint text
#                            (default: 4096)
#   RUN_ID_SFT=ID            SFT run folder and wandb name that train_sft writes and train_rl
#                            starts from (default: MM_DD-sys_2_continue-<MODEL>, today's date).
#   RUN_ID_RL=ID             RL run folder and wandb name that train_rl writes and evaluate
#                            reads (default: <today MM_DD>-sys_2_continue-<MODEL>_quad-a<ALPHA>_b<BASE>,
#                            independent of RUN_ID_SFT, so an older SFT start gets a new RL name).
#   HINT_REF_RUN_ID=ID       opt-in: before train_rl, annotate rl_val with hint targets from this
#                            hint_reference RL run under models/<DATA_NAME>/ (default: unset, no annotation)
#                            and validate on it with 4 samples, keeping the accuracy vs. hint-distance
#                            Pareto front as hint_pareto/ and best_hint_acc/ beside best/
#   HINT_REF_TOKENS=N        response budget of that eval: 2048 reads evals/rl_val_10s.json, others
#                            evals/rl_val_10s_t<N>.json (default: 2048)
#   HINT_REF_THRESHOLD=X     optimal hint level = smallest k with reference P(correct) > X (default: 0.5)
#   EVAL_ALL_CKPTS=0|1       evaluate also runs on every other stored checkpoint (best_hint_0, best_combined,
#                            hint_pareto/global_step_N, best_hint_acc, last) into evals/<EVAL_SPLIT>_10s__<label>.json (default: 0)
# For train_rl alone, pass RUN_ID_SFT unless the SFT run is from today; for evaluate
# alone, pass RUN_ID_RL with the existing RL folder name.

set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/lib/method_paths.sh"
source "$(dirname "${BASH_SOURCE[0]}")/lib/hint_target.sh"

usage() { sed -n '2,54p' "$0" >&2; exit 1; }

TASK=""
MODEL=""
HF_MODEL=""
DATA_NAME=""
INIT_RUN_ID=""
INIT_DATA_NAME=""
PIPELINE="train_rl"
GEN_MODEL=""
GPUS=1
EVAL_SPLIT=""
ALPHA=1.5
BASE=0.05
HINT_MIX=""
MAX_HINTS=""
SFT_DATA_SUFFIX="hintmix"
THINK_BUDGET=""
MAX_NEW_TOKENS=2048
SFT_MAX_LENGTH=4096
RUN_ID_SFT=""
RUN_ID_RL=""
HINT_REF_RUN_ID=""
HINT_REF_TOKENS=2048
HINT_REF_THRESHOLD=0.5
EVAL_ALL_CKPTS=0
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
    INIT_DATA_NAME) INIT_DATA_NAME="${value}" ;;
    PIPELINE) PIPELINE="${value}" ;;
    GEN_MODEL) GEN_MODEL="${value}" ;;
    GPUS) GPUS="${value}" ;;
    EVAL_SPLIT) EVAL_SPLIT="${value}" ;;
    ALPHA) ALPHA="${value}" ;;
    BASE) BASE="${value}" ;;
    HINT_MIX) HINT_MIX="${value}" ;;
    MAX_HINTS) MAX_HINTS="${value}" ;;
    SFT_DATA_SUFFIX) SFT_DATA_SUFFIX="${value}" ;;
    THINK_BUDGET) THINK_BUDGET="${value}" ;;
    MAX_NEW_TOKENS) MAX_NEW_TOKENS="${value}" ;;
    SFT_MAX_LENGTH) SFT_MAX_LENGTH="${value}" ;;
    RUN_ID_SFT) RUN_ID_SFT="${value}" ;;
    RUN_ID_RL) RUN_ID_RL="${value}" ;;
    HINT_REF_RUN_ID) HINT_REF_RUN_ID="${value}" ;;
    HINT_REF_TOKENS) HINT_REF_TOKENS="${value}" ;;
    HINT_REF_THRESHOLD) HINT_REF_THRESHOLD="${value}" ;;
    EVAL_ALL_CKPTS) EVAL_ALL_CKPTS="${value}" ;;
    *) echo "Unknown option: ${arg}" >&2; usage ;;
  esac
done
for required in TASK MODEL HF_MODEL DATA_NAME; do
  if [[ -z "${!required}" ]]; then
    echo "Missing required ${required}=..." >&2
    usage
  fi
done

METHOD="sys_2_continue"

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

INIT_DATA_NAME="${INIT_DATA_NAME:-${DATA_NAME}}"

# math_o2 problems carry 2 hints; the other datasets carry up to 5 or 6.
if [[ -z "${HINT_MIX}" ]]; then
  if [[ "${DATA_NAME}" == "math_o2" ]]; then
    HINT_MIX="0:0.4,1:0.3,2:0.3"
  else
    HINT_MIX="0:0.3,1:0.2,2:0.2,3:0.2,4:0.15,5:0.15"
  fi
fi
if [[ -z "${MAX_HINTS}" ]]; then
  MAX_HINTS="$(tr ',' '\n' <<< "${HINT_MIX}" | cut -d: -f1 | sort -n | tail -1)"
fi

# Pinned once so a midnight rollover cannot split train_rl's output from evaluate's input.
TODAY="$(date +%m_%d)"
RUN_ID_SFT="${RUN_ID_SFT:-${TODAY}-${METHOD}-${MODEL}}"
RUN_ID_RL="${RUN_ID_RL:-${TODAY}-${METHOD}-${MODEL}_quad-a${ALPHA}_b${BASE}}"
# leetcode_o3's eval split is much harder than its training data, so evaluate on held-out rl_val.
if [[ -z "${EVAL_SPLIT}" ]]; then
  if [[ "${DATA_NAME}" == leetcode_o3 ]]; then EVAL_SPLIT=rl_val; else EVAL_SPLIT=eval; fi
fi

if wants train_rl && [[ -n "${HINT_REF_RUN_ID}" ]]; then
  hint_ref_require "${TASK}" "${DATA_NAME}" "${HINT_REF_RUN_ID}" "${HINT_REF_TOKENS}"
  echo "=== hint targets: $(hint_ref_eval_path "${DATA_NAME}" "${HINT_REF_RUN_ID}" "${HINT_REF_TOKENS}") (threshold ${HINT_REF_THRESHOLD})"
fi

# Unset THINK_BUDGET preserves the training method's default.
RL_THINK_ARGS=()
if [[ -n "${THINK_BUDGET}" ]]; then
  RL_THINK_ARGS=(--override "+method.params.think_budget=${THINK_BUDGET}")
fi

# The SFT data (probe buckets and hinted traces) comes from GEN_MODEL, so its name carries
# GEN_MODEL's short name: sft_{train,val}__sys_2_continue__<SFT_DATA_SUFFIX>-<gen>.json.
# The default lookup expects no suffix, so point train_sft at the suffixed files.
LEN_TAG=""
if [[ "${MAX_NEW_TOKENS}" != 2048 ]]; then
  LEN_TAG="-t${MAX_NEW_TOKENS}"
fi
GEN_MODEL_SHORT="${GEN_MODEL##*/}"
SUFFIX="${SFT_DATA_SUFFIX}-${GEN_MODEL_SHORT,,}${LEN_TAG}"
DS_DIR="data/${DATA_NAME}/sft_datasets"

echo "=== ${METHOD} pipeline: ${PIPELINE} | task=${TASK} data=${DATA_NAME} model=${MODEL} (${HF_MODEL})"
echo "=== SFT data: ${DS_DIR}/{sft_train,sft_val}__${METHOD}__${SUFFIX}.json (GEN_MODEL=${GEN_MODEL})"

if wants train_sft; then
  if [[ -z "${INIT_RUN_ID}" ]]; then
    echo "train_sft needs INIT_RUN_ID=<no_hint_reference RL run folder> under models/${INIT_DATA_NAME}/" >&2
    exit 1
  fi
  INIT_MODEL="$(method_model_path "${INIT_DATA_NAME}" no_hint_reference rl "${INIT_RUN_ID}")"
  if [[ ! -e "${INIT_MODEL}" ]]; then
    echo "No no_hint_reference RL model at ${INIT_MODEL}; run run_pipeline_no_hint_reference.sh through train_rl first" >&2
    exit 1
  fi
  echo "=== train_sft starts from ${INIT_MODEL}"
fi

if wants create_prompts; then
  # The no_hint_reference prompts feed sft_generate's no-hint probe.
  for PROMPT_METHOD in no_hint_reference "${METHOD}"; do
    python -m pipeline create_prompts --task "${TASK}" --method "${PROMPT_METHOD}" --split all \
      --data-name "${DATA_NAME}"
  done
fi

if wants sft_generate; then
  for SPLIT in sft_train sft_val; do
    PROBE="data/${DATA_NAME}/.scratch/${SPLIT}__no_hint_reference__probe${LEN_TAG}.json"
    # generate resumes from existing outputs, so remove them to regenerate from scratch
    rm -f "${PROBE}" "${DS_DIR}/${SPLIT}__${METHOD}__${SUFFIX}.json"

    python -m pipeline generate --task "${TASK}" --method no_hint_reference --async \
      --model "${GEN_MODEL}" --split "${SPLIT}" --no-hints --num-samples 8 \
      --max-new-tokens "${MAX_NEW_TOKENS}" \
      --data-parallel-size "${GPUS}" \
      --data-name "${DATA_NAME}" \
      --output "${PROBE}"

    # Schedule hints from that probe -- harder problems get more -- and oversample
    # until the worst hint bucket is half correct.
    python -m pipeline generate --task "${TASK}" --method "${METHOD}" --async \
      --model "${GEN_MODEL}" --split "${SPLIT}" --max-hints "${MAX_HINTS}" \
      --hint-schedule "${PROBE}" \
      --hint-mix "${HINT_MIX}" --target-correct-rate 0.5 \
      --max-new-tokens "${MAX_NEW_TOKENS}" \
      --data-parallel-size "${GPUS}" \
      --output "${DS_DIR}/${SPLIT}__${METHOD}__${SUFFIX}.json" \
      --data-name "${DATA_NAME}"
  done
fi

if wants train_sft; then
  python -m pipeline train_sft \
    --task "${TASK}" \
    --method "${METHOD}" \
    --run-id "${RUN_ID_SFT}" \
    --experiment-name "${RUN_ID_SFT}" \
    --base-model "${INIT_MODEL}" \
    --data-name "${DATA_NAME}" \
    --dataset "$(method_artifact_path "${DS_DIR}" sft_train "${METHOD}" "${SUFFIX}" .json)" \
    --eval-dataset "$(method_artifact_path "${DS_DIR}" sft_val "${METHOD}" "${SUFFIX}" .json)" \
    --max-length "${SFT_MAX_LENGTH}" \
    ${STRIP_THINK}
fi

if wants train_rl; then
  if [[ -n "${HINT_REF_RUN_ID}" ]]; then
    hint_ref_train_args "${TASK}" "${METHOD}" "${DATA_NAME}" "${HINT_REF_RUN_ID}" "${HINT_REF_TOKENS}" "${HINT_REF_THRESHOLD}"
  fi
  python -m pipeline train_rl \
    --task "${TASK}" \
    --method "${METHOD}" \
    --run-id "${RUN_ID_SFT}" \
    --experiment-name "${RUN_ID_RL}" \
    --sft-model "$(method_model_path "${DATA_NAME}" "${METHOD}" sft "${RUN_ID_SFT}")" \
    --data-name "${DATA_NAME}" \
    --overwrite \
    --test-freq 25 \
    --save-hint-bests \
    --keep-checkpoints \
    --reward-kwargs hint_penalty=0.1 hint_penalty_shape=quadratic hint_penalty_alpha=${ALPHA} hint_penalty_base=${BASE} \
    --override algorithm.norm_adv_by_std_in_grpo=False \
    --override trainer.val_before_train=True \
    --override actor_rollout_ref.rollout.val_kwargs.do_sample=True \
               actor_rollout_ref.rollout.val_kwargs.temperature=1 \
               actor_rollout_ref.rollout.val_kwargs.n="${HINT_REF_VAL_N}" \
    "${RL_THINK_ARGS[@]}" \
    "${HINT_REF_TRAIN_ARGS[@]}"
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
  if [[ "${EVAL_ALL_CKPTS}" == 1 ]]; then
    EVAL_MODEL="$(method_model_path "${DATA_NAME}" "${METHOD}" rl "${RUN_ID_RL}")"
    eval_extra_checkpoints "${EVAL_MODEL%/model}" "${EVAL_SPLIT}_10s" \
      --task "${TASK}" --method "${METHOD}" --run-id "${RUN_ID_RL}" --data-name "${DATA_NAME}" \
      --data-parallel-size "${GPUS}" --async --num-samples 10 --split "${EVAL_SPLIT}"
  fi
fi
