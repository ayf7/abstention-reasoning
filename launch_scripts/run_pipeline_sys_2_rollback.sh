#!/bin/bash
# sys_2_rollback (formerly abstain_grpo) pipeline: fixed-reward GRPO with mid-thought abstention.
#   create_prompts -> sft_generate -> train_sft -> train_rl -> evaluate
# RL objective (pipeline/configs/methods/<task>/sys_2_rollback.yaml):
# correct = 1, abstain = abstain_score, well-formed wrong = 0.1 (format_score), malformed = 0 (no forced penalty).
# The model abstains mid-thought by writing <request></request> (no hint is ever served).
# create_prompts: sys_2_rollback prompts (every hint level 0..k of each problem, like
#   hint_reference), plus hint_reference prompts of sft_{train,val} under .scratch for the probe.
# sft_generate: GEN_MODEL samples 8 attempts per sft row (the probe); the hardest hint_mix[1]
#   share of rows abstain (a failed attempt cut after a line break + <request></request>),
#   the rest answer (a correct attempt); answer rows with no correct attempt are resampled up
#   to resample_rounds times (scripts/build_sys_2_rollback_sft.py). LeetCode probes are
#   canonicalized first (pipeline.tasks.leetcode.canonicalize: fenced code after </think> is
#   moved into <answer> tags and re-verified). Output:
#   data/<data_name>/sft_datasets/sft_{train,val}__sys_2_rollback__abstainmix-<gen>[-t<N>].json
# train_sft starts from a trained hint_reference RL model and trains on the data above.
#
# Usage: bash run_pipeline_sys_2_rollback.sh KEY=VALUE ...
# All arguments are named; keys are case-insensitive. Required:
#   TASK=NAME              task (math, countdown, leetcode)
#   MODEL=SHORT_NAME       model short name used in run IDs
#   HF_MODEL=HF_ID         Hugging Face base model of the hint_reference run
#   DATA_NAME=NAME         data/models namespace
# Required with train_sft:
#   INIT_RUN_ID=ID         hint_reference RL run folder to initialize SFT from
# Optional:
#   INIT_DATA_NAME=NAME    initialization namespace (default: DATA_NAME)
#   PIPELINE=STEP[,STEP...] steps to run, in pipeline order (default: train_rl)
#                          optional chain follows evaluate
#   ABSTAIN_SCORE=N        fixed reward (lambda) for abstaining (default: 0.5)
#   GEN_MODEL=HF_ID|PATH   SFT teacher (default: Qwen/Qwen3-14B); a local .../<run_id>/model
#                          checkpoint names the SFT data after <run_id>
#   GPUS=N                 data-parallel size for generation/evaluation (default: 1)
#   EVAL_SPLIT=NAME        prompts split evaluate runs on (default: rl_val for leetcode_o3, else eval)
#   NUM_HINTS=N            hint levels above the no-hint level (default: 5)
#   HINT_MIX=SPEC          answering (0) and abstaining (1) shares (default: 0:0.7,1:0.3)
#   RESAMPLE_ROUNDS=N      SFT resampling rounds for answer rows (default: 3)
#   MAX_NEW_TOKENS=N       teacher generation response budget (default: 2048);
#                          other values add -t<N> to SFT data/probe names
#   SFT_MAX_LENGTH=N       train_sft --max-length, prompt + response (default: 4096)
#   RUN_ID_SFT=ID          SFT folder to write/read (default: MM_DD-sys_2_rollback-<MODEL>)
#   RUN_ID_RL=ID           RL folder to write/evaluate (default: MM_DD-sys_2_rollback-<MODEL>_r<score>)
#   CALIBRATE=0|1          annotate rl_val with reference hint targets before train_rl (default: 1)
#                          and validate on it with 4 samples, keeping the accuracy vs. hint-distance
#                          Pareto front as hint_pareto/ and best_hint_acc/ beside best/
#   HINT_REF_RUN_ID=ID     hint_reference RL run under models/<DATA_NAME>/ whose rl_val eval sets the
#                          targets (default: INIT_RUN_ID when INIT_DATA_NAME is DATA_NAME)
#   HINT_REF_TOKENS=N      response budget of that eval: 2048 reads evals/rl_val_10s.json, others
#                          evals/rl_val_10s_t<N>.json (default: 2048)
#   HINT_REF_THRESHOLD=X   optimal hint level = smallest k with reference P(correct) > X (default: 0.5)
#   EVAL_ALL_CKPTS=0|1     evaluate (and chain) also run on every other stored checkpoint
#                          (hint_pareto/global_step_N, best_hint_acc, last) into
#                          evals/<EVAL_SPLIT>_10s__<label>.json (default: 0)
# Both run IDs default independently to today's date, pinned once at startup.
# For train_rl alone, pass RUN_ID_SFT unless the SFT run is from today.
# For evaluate alone, pass RUN_ID_RL with the existing RL folder name.
# Evaluation reads its response budget from the selected RL run's training config.
#
# Checkpoints: models/<data_name>/sys_2_rollback_{sft,rl}/<run_id>/model.
# Only canonical artifact paths are used; legacy model folders are not searched.

set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/lib/method_paths.sh"
source "$(dirname "${BASH_SOURCE[0]}")/lib/hint_target.sh"

usage() { sed -n '2,/^$/p' "$0" >&2; exit 1; }

TASK=""
MODEL=""
HF_MODEL=""
DATA_NAME=""
INIT_RUN_ID=""
INIT_DATA_NAME=""
PIPELINE="train_rl"
ABSTAIN_SCORE=0.5
GPUS=1
EVAL_SPLIT=""
GEN_MODEL=""
CALIBRATE=1
HINT_REF_RUN_ID=""
HINT_REF_TOKENS=2048
HINT_REF_THRESHOLD=0.5
EVAL_ALL_CKPTS=0
NUM_HINTS=5
HINT_MIX="0:0.7,1:0.3"
RESAMPLE_ROUNDS=3
MAX_NEW_TOKENS=2048
SFT_MAX_LENGTH=4096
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
    INIT_DATA_NAME) INIT_DATA_NAME="${value}" ;;
    PIPELINE) PIPELINE="${value}" ;;
    ABSTAIN_SCORE) ABSTAIN_SCORE="${value}" ;;
    GPUS) GPUS="${value}" ;;
    EVAL_SPLIT) EVAL_SPLIT="${value}" ;;
    GEN_MODEL) GEN_MODEL="${value}" ;;
    CALIBRATE) CALIBRATE="${value}" ;;
    HINT_REF_RUN_ID) HINT_REF_RUN_ID="${value}" ;;
    HINT_REF_TOKENS) HINT_REF_TOKENS="${value}" ;;
    HINT_REF_THRESHOLD) HINT_REF_THRESHOLD="${value}" ;;
    EVAL_ALL_CKPTS) EVAL_ALL_CKPTS="${value}" ;;
    NUM_HINTS) NUM_HINTS="${value}" ;;
    HINT_MIX) HINT_MIX="${value}" ;;
    RESAMPLE_ROUNDS) RESAMPLE_ROUNDS="${value}" ;;
    MAX_NEW_TOKENS) MAX_NEW_TOKENS="${value}" ;;
    SFT_MAX_LENGTH) SFT_MAX_LENGTH="${value}" ;;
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

METHOD="sys_2_rollback"
INIT_DATA_NAME="${INIT_DATA_NAME:-${DATA_NAME}}"
TODAY="$(date +%m_%d)"
RUN_ID_SFT="${RUN_ID_SFT:-${TODAY}-${METHOD}-${MODEL}}"
RUN_ID_RL="${RUN_ID_RL:-${TODAY}-${METHOD}-${MODEL}_r${ABSTAIN_SCORE}}"
# leetcode_o3's eval split is much harder than its training data, so evaluate on held-out rl_val.
if [[ -z "${EVAL_SPLIT}" ]]; then
  if [[ "${DATA_NAME}" == leetcode_o3 ]]; then EVAL_SPLIT=rl_val; else EVAL_SPLIT=eval; fi
fi

STEPS=(create_prompts sft_generate train_sft train_rl evaluate chain)
IFS=',' read -ra REQUESTED <<< "${PIPELINE}"
for step in "${REQUESTED[@]}"; do
  if [[ " ${STEPS[*]} " != *" ${step} "* ]]; then
    echo "Unknown pipeline step: ${step} (expected: ${STEPS[*]})" >&2
    exit 1
  fi
done
wants() { [[ ",${PIPELINE}," == *",$1,"* ]]; }

echo "=== ${METHOD} pipeline: ${PIPELINE} | task=${TASK} data=${DATA_NAME} model=${MODEL} (${HF_MODEL}) abstain_score=${ABSTAIN_SCORE}"

if [[ -z "${GEN_MODEL}" ]]; then
  GEN_MODEL="Qwen/Qwen3-14B"
  if [[ "${TASK}" == "sql" ]]; then
    GEN_MODEL="Qwen/Qwen3-32B"
  fi
fi
PROMPTS_DIR="data/${DATA_NAME}/problems_with_format"
DS_DIR="data/${DATA_NAME}/sft_datasets"
# The probe's hint_reference prompts live under .scratch, so hint_reference's own files stay untouched.
LEN_TAG=""
if [[ "${MAX_NEW_TOKENS}" != 2048 ]]; then
  LEN_TAG="-t${MAX_NEW_TOKENS}"
fi
PROBE_DIR="data/${DATA_NAME}/.scratch/${METHOD}_probe${LEN_TAG}"
GEN_MODEL_SHORT="${GEN_MODEL%/}"
# A local checkpoint (models/<data>/<method>_<stage>/<run_id>/model) is named by its run folder.
if [[ "${GEN_MODEL_SHORT##*/}" == model ]]; then
  GEN_MODEL_SHORT="${GEN_MODEL_SHORT%/model}"
fi
GEN_MODEL_SHORT="${GEN_MODEL_SHORT##*/}"
SFT_SUFFIX="abstainmix-${GEN_MODEL_SHORT,,}${LEN_TAG}"

# generate resumes from an existing output (single file or shards) and its .partial checkpoint.
remove_json() {
  local f
  for f in "$@"; do
    rm -rf "${f}" "${f%.json}".shard*.json "$(dirname "${f}")/.$(basename "${f}").partial"
  done
}
# The generation the SFT builder reads: LeetCode answers are canonicalized and re-verified.
scored() {
  if [[ "${TASK}" == "leetcode" ]]; then
    python -m pipeline.tasks.leetcode.canonicalize "$1" "${1%.json}__canonical.json" >&2
    echo "${1%.json}__canonical.json"
  else
    echo "$1"
  fi
}

STRIP_THINK=""
if [[ "${MODEL,,}" == *qwen3* ]]; then
  STRIP_THINK="--strip-think-tokens"
fi

echo "=== SFT data: ${DS_DIR}/{sft_train,sft_val}__${METHOD}__${SFT_SUFFIX}.json (GEN_MODEL=${GEN_MODEL})"
if wants train_sft; then
  if [[ -z "${INIT_RUN_ID}" ]]; then
    echo "train_sft needs INIT_RUN_ID=<hint_reference RL run folder> under models/${INIT_DATA_NAME}/" >&2
    exit 1
  fi
  INIT_MODEL="$(method_model_path "${INIT_DATA_NAME}" hint_reference rl "${INIT_RUN_ID}")"
  if [[ ! -e "${INIT_MODEL}" ]]; then
    echo "No hint_reference RL model at ${INIT_MODEL}; run run_pipeline_hint_reference.sh through train_rl first" >&2
    exit 1
  fi
  echo "=== train_sft starts from ${INIT_MODEL}"
fi
# The hint_reference model SFT starts from also sets the validation hint targets.
if [[ -z "${HINT_REF_RUN_ID}" && "${INIT_DATA_NAME}" == "${DATA_NAME}" ]]; then
  HINT_REF_RUN_ID="${INIT_RUN_ID}"
fi
if [[ "${CALIBRATE}" != 0 && "${CALIBRATE}" != 1 ]]; then
  echo "CALIBRATE must be 0 or 1, got ${CALIBRATE}" >&2
  exit 1
fi
if wants train_rl && [[ "${CALIBRATE}" == 1 ]]; then
  if [[ -z "${HINT_REF_RUN_ID}" ]]; then
    echo "train_rl needs a hint reference: INIT_RUN_ID or HINT_REF_RUN_ID=<hint_reference RL run" \
         "folder under models/${DATA_NAME}/>, or CALIBRATE=0" >&2
    exit 1
  fi
  hint_ref_require "${TASK}" "${DATA_NAME}" "${HINT_REF_RUN_ID}" "${HINT_REF_TOKENS}"
  echo "=== hint targets: $(hint_ref_eval_path "${DATA_NAME}" "${HINT_REF_RUN_ID}" "${HINT_REF_TOKENS}") (threshold ${HINT_REF_THRESHOLD})"
fi

if wants create_prompts; then
  python -m pipeline create_prompts --task "${TASK}" --method "${METHOD}" --split all \
    --num-hints "${NUM_HINTS}" --data-name "${DATA_NAME}"
  for SPLIT in sft_train sft_val; do
    python -m pipeline create_prompts --task "${TASK}" --method hint_reference --split "${SPLIT}" \
      --num-hints "${NUM_HINTS}" --data-name "${DATA_NAME}" --output "${PROBE_DIR}"
  done
fi

if wants sft_generate; then
  for SPLIT in sft_train sft_val; do
    PROBE_PROMPTS="${PROBE_DIR}/${SPLIT}__hint_reference.json"
    PROBE="${PROBE_DIR}/${SPLIT}__probe.json"
    OUT="${DS_DIR}/${SPLIT}__${METHOD}__${SFT_SUFFIX}.json"
    # generate resumes from existing outputs, so remove them to regenerate from scratch
    remove_json "${PROBE}" "${PROBE%.json}__canonical.json" "${OUT}"
    for f in "${PROBE_DIR}/${SPLIT}__resample_"[0-9]*.json; do remove_json "${f}"; done
    python -m pipeline generate --task "${TASK}" --method hint_reference --async \
      --model "${GEN_MODEL}" --split "${SPLIT}" --prompts "${PROBE_PROMPTS}" \
      --output "${PROBE}" --num-samples 8 --sample-strategy all --max-new-tokens "${MAX_NEW_TOKENS}" \
      --data-parallel-size "${GPUS}" --data-name "${DATA_NAME}"
    SCORED_PROBE="$(scored "${PROBE}")"
    EXTRA=()
    for ((ROUND = 0; ; ROUND++)); do
      RESAMPLE_PROMPTS="${PROBE_DIR}/${SPLIT}__resample_prompts_${ROUND}.json"
      python -m scripts.build_sys_2_rollback_sft "${SCORED_PROBE}" "${PROMPTS_DIR}/${SPLIT}__${METHOD}.json" "${OUT}" \
        --task "${TASK}" --hint-mix "${HINT_MIX}" ${EXTRA[@]+--extra "${EXTRA[@]}"} \
        --resample-out "${RESAMPLE_PROMPTS}" --probe-prompts "${PROBE_PROMPTS}"
      if (( ROUND >= RESAMPLE_ROUNDS )) || [[ "$(python -c 'import json, sys; print(len(json.load(open(sys.argv[1]))))' "${RESAMPLE_PROMPTS}")" == 0 ]]; then
        break
      fi
      RESAMPLE="${PROBE_DIR}/${SPLIT}__resample_${ROUND}.json"
      python -m pipeline generate --task "${TASK}" --method hint_reference --async \
        --model "${GEN_MODEL}" --split "${SPLIT}" --prompts "${RESAMPLE_PROMPTS}" \
        --output "${RESAMPLE}" --num-samples 8 --sample-strategy all --seed $((ROUND + 1)) \
        --max-new-tokens "${MAX_NEW_TOKENS}" --data-parallel-size "${GPUS}" --data-name "${DATA_NAME}"
      EXTRA+=("$(scored "${RESAMPLE}")")
    done
  done
fi

if wants train_sft; then
  python -m pipeline train_sft \
    --task "${TASK}" --method "${METHOD}" \
    --run-id "${RUN_ID_SFT}" --experiment-name "${RUN_ID_SFT}" \
    --base-model "${INIT_MODEL}" --data-name "${DATA_NAME}" \
    --dataset "$(method_artifact_path "${DS_DIR}" sft_train "${METHOD}" "${SFT_SUFFIX}" .json)" \
    --eval-dataset "$(method_artifact_path "${DS_DIR}" sft_val "${METHOD}" "${SFT_SUFFIX}" .json)" \
    --max-length "${SFT_MAX_LENGTH}" ${STRIP_THINK}
fi

if wants train_rl; then
  if [[ "${CALIBRATE}" == 1 ]]; then
    hint_ref_train_args "${TASK}" "${METHOD}" "${DATA_NAME}" "${HINT_REF_RUN_ID}" "${HINT_REF_TOKENS}" "${HINT_REF_THRESHOLD}"
  fi
  python -m pipeline train_rl \
    --task "${TASK}" --method "${METHOD}" \
    --run-id "${RUN_ID_SFT}" --experiment-name "${RUN_ID_RL}" \
    --sft-model "$(method_model_path "${DATA_NAME}" "${METHOD}" sft "${RUN_ID_SFT}")" \
    --data-name "${DATA_NAME}" --overwrite \
    "${HINT_REF_TRAIN_ARGS[@]}" \
    --reward-kwargs abstain_score="${ABSTAIN_SCORE}" \
    --override trainer.val_before_train=True \
    --override actor_rollout_ref.rollout.val_kwargs.do_sample=True \
               actor_rollout_ref.rollout.val_kwargs.temperature=1 \
               actor_rollout_ref.rollout.val_kwargs.n="${HINT_REF_VAL_N}"
fi

if wants evaluate; then
  python -m pipeline evaluate \
    --task "${TASK}" --method "${METHOD}" --run-id "${RUN_ID_RL}" \
    --data-name "${DATA_NAME}" --model rl \
    --data-parallel-size "${GPUS}" --async --num-samples 10 --split "${EVAL_SPLIT}"
  if [[ "${EVAL_ALL_CKPTS}" == 1 ]]; then
    EVAL_MODEL="$(method_model_path "${DATA_NAME}" "${METHOD}" rl "${RUN_ID_RL}")"
    eval_extra_checkpoints "${EVAL_MODEL%/model}" "${EVAL_SPLIT}_10s" \
      --task "${TASK}" --method "${METHOD}" --run-id "${RUN_ID_RL}" --data-name "${DATA_NAME}" \
      --data-parallel-size "${GPUS}" --async --num-samples 10 --split "${EVAL_SPLIT}"
  fi
fi

if wants chain; then
  EVAL_MODEL="$(method_model_path "${DATA_NAME}" "${METHOD}" rl "${RUN_ID_RL}")"
  python -m pipeline chain --task "${TASK}" --method "${METHOD}" \
    --results "${EVAL_MODEL%/model}/evals/${EVAL_SPLIT}_10s.json" --max-hints "${NUM_HINTS}"
  if [[ "${EVAL_ALL_CKPTS}" == 1 ]]; then
    for results in "${EVAL_MODEL%/model}"/evals/${EVAL_SPLIT}_10s__*.json; do
      if [[ -e "${results}" && "${results}" != *_chained.json ]]; then
        python -m pipeline chain --task "${TASK}" --method "${METHOD}" \
          --results "${results}" --max-hints "${NUM_HINTS}"
      fi
    done
  fi
fi
