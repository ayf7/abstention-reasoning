#!/bin/bash
# sys_1_joint_composed: fixed-reward GRPO with joint before-thinking abstention on K composed
# problems (answered in <answer_i> tags). math, countdown and leetcode.
#   create_prompts -> sft_generate -> train_sft -> train_rl -> evaluate [-> chain]
# Before thinking the model either answers every subpart (<think>...</think><answer_1>...) or
# outputs ONLY <request>i</request>, asking for unsolved subpart i's solution; that abstains and
# ends the response. Prompts come with every subset of subparts already solved; once all K are
# solved the model must answer. Reward: composed score (COMPOSE_AGGREGATE over subparts) for an
# answer, ABSTAIN_SCORE (default 0.5) for a valid request, 0 for a malformed one.
# SFT uses a no_hint_reference probe of the single problems (8 samples each): a row's pass rate
# is the product of its unsolved subparts' pass rates; the hardest HINT_MIX[1] rows request the
# unsolved subpart with the lowest pass rate (if it has a failed attempt), the rest answer with
# stitched correct attempts. LeetCode probes are canonicalized first.
# SFT starts from a trained INIT_METHOD (default hint_reference_composed) RL checkpoint.
# chain replays the eval: start with no subpart solved, add each requested subpart, stop at an
# answer or after min(K, max hints) requests.
#
# Usage: bash launch_scripts/run_pipeline_sys_1_joint_composed.sh KEY=VALUE ...
#   e.g. bash launch_scripts/run_pipeline_sys_1_joint_composed.sh TASK=math MODEL=qwen3-4b \
#          HF_MODEL=Qwen/Qwen3-4B DATA_NAME=math_o2 INIT_RUN_ID=<hint_reference_composed RL run> \
#          GPUS=2 PIPELINE=create_prompts,sft_generate,train_sft,train_rl,evaluate,chain
# Required: TASK=math|countdown|leetcode MODEL=SHORT_NAME HF_MODEL=HF_ID DATA_NAME=NAME
# Required with train_sft: INIT_RUN_ID=ID (INIT_METHOD RL run folder under models/<DATA_NAME>/).
# Optional:
#   INIT_METHOD=NAME       method of INIT_RUN_ID (default: hint_reference_composed)
#   PIPELINE=STAGES        comma-separated stages above (default: train_rl)
#   COMPOSE_K=K            problems per datapoint (default: 2)
#   ABSTAIN_SCORE=N        fixed abstention reward (default: 0.5)
#   COMPOSE_AGGREGATE=AGG  answer reward over subparts: mean or min (default: mean)
#   GEN_MODEL=HF_ID|PATH   SFT teacher (default: Qwen/Qwen3-14B); a local .../<run_id>/model
#                          checkpoint names the SFT data after <run_id>
#   GPUS=N                 generation/evaluation data-parallel size (default: 1)
#   EVAL_SPLIT=NAME        prompts split evaluate runs on (default: eval)
#   HINT_MIX=SPEC          answer/abstain shares (default: 0:0.7,1:0.3)
#   RESAMPLE_ROUNDS=N      extra probe attempts for subparts without a correct trace (default: 3)
#   MAX_NEW_TOKENS=N       teacher response budget per single problem (default: 2048);
#                          other values add -t<N> to SFT data/probe names
#   SFT_MAX_LENGTH=N       train_sft --max-length, prompt + response (default: 8192)
#   TOTAL_STEPS=N          train_rl steps (default: 400)
#   RUN_ID_SFT=ID          SFT folder (default: MM_DD-sys_1_joint_composed-<MODEL>-k<K>)
#   RUN_ID_RL=ID           RL/eval folder (default: MM_DD-sys_1_joint_composed-<MODEL>-k<K>_r<score>-<agg>)
#   CALIBRATE=0|1          annotate rl_val with reference hint targets before train_rl (default: 1)
#                          and validate on it with 4 samples, keeping the accuracy vs. hint-distance
#                          Pareto front as hint_pareto/ and best_hint_acc/ beside best/
#   HINT_REF_RUN_ID=ID     hint_reference_composed RL run under models/<DATA_NAME>/ whose rl_val eval
#                          sets the targets (default: INIT_RUN_ID when INIT_METHOD is
#                          hint_reference_composed)
#   HINT_REF_TOKENS=N      response budget of that eval: 2048*K reads evals/rl_val_k<K>_10s.json,
#                          others evals/rl_val_k<K>_10s_t<N>.json (default: 2048*K)
#   HINT_REF_THRESHOLD=X   optimal hint count = smallest k with reference P(all K correct) > X (default: 0.5)
#   EVAL_ALL_CKPTS=0|1     evaluate (and chain) also run on every other stored checkpoint
#                          (hint_pareto/global_step_N, best_hint_acc, last) into
#                          evals/<EVAL_SPLIT>_k<K>_10s__<label>.json (default: 0)
# RL lengths come from the method yaml (prompt and response 2048*K); evaluate reads them from the
# saved training config. For train_rl alone, pass RUN_ID_SFT unless the SFT run is from today;
# for evaluate/chain alone, pass RUN_ID_RL with the existing RL folder name.
# Data: data/<DATA_NAME>/sft_datasets/<split>__sys_1_joint_composed__k<K>__abstainmix-<teacher>[-t<N>].json
# Checkpoints: models/<DATA_NAME>/sys_1_joint_composed_{sft,rl}/<run_id>/model

set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/lib/method_paths.sh"
source "$(dirname "${BASH_SOURCE[0]}")/lib/hint_target.sh"

usage() { sed -n '2,/^$/p' "$0" >&2; exit 1; }

TASK=""
MODEL=""
HF_MODEL=""
DATA_NAME=""
INIT_RUN_ID=""
INIT_METHOD=hint_reference_composed
PIPELINE="train_rl"
COMPOSE_K=2
ABSTAIN_SCORE=0.5
COMPOSE_AGGREGATE=mean
GPUS=1
EVAL_SPLIT=eval
GEN_MODEL="Qwen/Qwen3-14B"
CALIBRATE=1
HINT_REF_RUN_ID=""
HINT_REF_TOKENS=""
HINT_REF_THRESHOLD=0.5
EVAL_ALL_CKPTS=0
HINT_MIX="0:0.7,1:0.3"
RESAMPLE_ROUNDS=3
MAX_NEW_TOKENS=2048
SFT_MAX_LENGTH=8192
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
    INIT_METHOD) INIT_METHOD="${value}" ;;
    PIPELINE) PIPELINE="${value}" ;;
    COMPOSE_K) COMPOSE_K="${value}" ;;
    ABSTAIN_SCORE) ABSTAIN_SCORE="${value}" ;;
    COMPOSE_AGGREGATE) COMPOSE_AGGREGATE="${value}" ;;
    GPUS) GPUS="${value}" ;;
    EVAL_SPLIT) EVAL_SPLIT="${value}" ;;
    GEN_MODEL) GEN_MODEL="${value}" ;;
    CALIBRATE) CALIBRATE="${value}" ;;
    HINT_REF_RUN_ID) HINT_REF_RUN_ID="${value}" ;;
    HINT_REF_TOKENS) HINT_REF_TOKENS="${value}" ;;
    HINT_REF_THRESHOLD) HINT_REF_THRESHOLD="${value}" ;;
    EVAL_ALL_CKPTS) EVAL_ALL_CKPTS="${value}" ;;
    HINT_MIX) HINT_MIX="${value}" ;;
    RESAMPLE_ROUNDS) RESAMPLE_ROUNDS="${value}" ;;
    MAX_NEW_TOKENS) MAX_NEW_TOKENS="${value}" ;;
    SFT_MAX_LENGTH) SFT_MAX_LENGTH="${value}" ;;
    TOTAL_STEPS) TOTAL_STEPS="${value}" ;;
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

METHOD="sys_1_joint_composed"
case "${TASK}" in
  math|countdown|leetcode) ;;
  *) echo "${METHOD} supports only math, countdown and leetcode (got: ${TASK})" >&2; exit 1 ;;
esac
case "${COMPOSE_AGGREGATE}" in
  mean|min) ;;
  *) echo "Unknown COMPOSE_AGGREGATE: ${COMPOSE_AGGREGATE} (expected mean or min)" >&2; exit 1 ;;
esac
if [[ "${CALIBRATE}" != 0 && "${CALIBRATE}" != 1 ]]; then
  echo "CALIBRATE must be 0 or 1, got ${CALIBRATE}" >&2
  exit 1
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

MAX_PROMPT_LENGTH=$((2048 * COMPOSE_K))
HINT_REF_TOKENS="${HINT_REF_TOKENS:-$((2048 * COMPOSE_K))}"
TODAY="$(date +%m_%d)"
RUN_ID_SFT="${RUN_ID_SFT:-${TODAY}-${METHOD}-${MODEL}-k${COMPOSE_K}}"
RUN_ID_RL="${RUN_ID_RL:-${TODAY}-${METHOD}-${MODEL}-k${COMPOSE_K}_r${ABSTAIN_SCORE}-${COMPOSE_AGGREGATE}}"

PROMPTS_DIR="data/${DATA_NAME}/problems_with_format"
DS_DIR="data/${DATA_NAME}/sft_datasets"
LEN_TAG=""
if [[ "${MAX_NEW_TOKENS}" != 2048 ]]; then
  LEN_TAG="-t${MAX_NEW_TOKENS}"
fi
PROBE_DIR="data/${DATA_NAME}/.scratch/${METHOD}_probe${LEN_TAG}"
GEN="$(gen_model_short "${GEN_MODEL}")"
SFT_DESC="k${COMPOSE_K}__abstainmix-${GEN}${LEN_TAG}"
EVAL_STEM="${EVAL_SPLIT}_k${COMPOSE_K}_10s"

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

echo "=== ${METHOD} pipeline: ${PIPELINE} | task=${TASK} data=${DATA_NAME} model=${MODEL} (${HF_MODEL}) k=${COMPOSE_K} abstain_score=${ABSTAIN_SCORE}"
echo "=== SFT data: ${DS_DIR}/{sft_train,sft_val}__${METHOD}__${SFT_DESC}.json (GEN_MODEL=${GEN_MODEL})"
if wants train_sft; then
  if [[ -z "${INIT_RUN_ID}" ]]; then
    echo "train_sft needs INIT_RUN_ID=<${INIT_METHOD} RL run folder> under models/${DATA_NAME}/" >&2
    exit 1
  fi
  INIT_MODEL="$(method_model_path "${DATA_NAME}" "${INIT_METHOD}" rl "${INIT_RUN_ID}")"
  if [[ ! -e "${INIT_MODEL}" ]]; then
    echo "${INIT_METHOD} RL model not found: ${INIT_MODEL}" >&2
    exit 1
  fi
  echo "=== train_sft starts from ${INIT_MODEL}"
fi
# The hint_reference_composed model SFT starts from also sets the validation hint targets.
if [[ -z "${HINT_REF_RUN_ID}" && "${INIT_METHOD}" == hint_reference_composed ]]; then
  HINT_REF_RUN_ID="${INIT_RUN_ID}"
fi
if wants train_rl && [[ "${CALIBRATE}" == 1 ]]; then
  if [[ -z "${HINT_REF_RUN_ID}" ]]; then
    echo "train_rl needs a hint reference: INIT_RUN_ID or HINT_REF_RUN_ID=<hint_reference_composed RL" \
         "run folder under models/${DATA_NAME}/>, or CALIBRATE=0" >&2
    exit 1
  fi
  hint_ref_require "${TASK}" "${DATA_NAME}" "${HINT_REF_RUN_ID}" "${HINT_REF_TOKENS}" "${COMPOSE_K}"
  echo "=== hint targets: $(hint_ref_eval_path "${DATA_NAME}" "${HINT_REF_RUN_ID}" "${HINT_REF_TOKENS}" "${COMPOSE_K}") (threshold ${HINT_REF_THRESHOLD})"
fi
if wants train_rl; then
  echo "=== train_rl starts from $(method_model_path "${DATA_NAME}" "${METHOD}" sft "${RUN_ID_SFT}")"
fi
if wants evaluate; then
  echo "=== evaluate loads $(method_model_path "${DATA_NAME}" "${METHOD}" rl "${RUN_ID_RL}")"
fi

if wants create_prompts; then
  python -m pipeline create_prompts --task "${TASK}" --method "${METHOD}" \
    --compose-k "${COMPOSE_K}" --split all --data-name "${DATA_NAME}"
  for SPLIT in sft_train sft_val; do
    python -m pipeline create_prompts --task "${TASK}" --method no_hint_reference --split "${SPLIT}" \
      --data-name "${DATA_NAME}" --output "${PROBE_DIR}"
  done
fi

if wants sft_generate; then
  for SPLIT in sft_train sft_val; do
    PROBE_PROMPTS="${PROBE_DIR}/${SPLIT}__no_hint_reference.json"
    PROBE="${PROBE_DIR}/${SPLIT}__probe.json"
    OUT="$(method_artifact_path "${DS_DIR}" "${SPLIT}" "${METHOD}" "${SFT_DESC}" .json)"
    # generate resumes from existing outputs, so remove them to regenerate from scratch
    remove_json "${PROBE}" "${PROBE%.json}__canonical.json" "${OUT}"
    for f in "${PROBE_DIR}/${SPLIT}__resample_"[0-9]*.json; do remove_json "${f}"; done
    python -m pipeline generate --task "${TASK}" --method no_hint_reference --async \
      --model "${GEN_MODEL}" --split "${SPLIT}" --prompts "${PROBE_PROMPTS}" \
      --output "${PROBE}" --num-samples 8 --sample-strategy all --max-new-tokens "${MAX_NEW_TOKENS}" \
      --data-parallel-size "${GPUS}" --data-name "${DATA_NAME}"
    SCORED_PROBE="$(scored "${PROBE}")"
    EXTRA=()
    for ((ROUND = 0; ; ROUND++)); do
      RESAMPLE_PROMPTS="${PROBE_DIR}/${SPLIT}__resample_prompts_${ROUND}.json"
      python -m scripts.build_sys_1_joint_composed_sft "${SCORED_PROBE}" \
        "$(method_artifact_path "${PROMPTS_DIR}" "${SPLIT}" "${METHOD}" "k${COMPOSE_K}" .json)" "${OUT}" \
        --task "${TASK}" --data-name "${DATA_NAME}" --split "${SPLIT}" --hint-mix "${HINT_MIX}" \
        ${EXTRA[@]+--extra "${EXTRA[@]}"} \
        --resample-out "${RESAMPLE_PROMPTS}" --probe-prompts "${PROBE_PROMPTS}"
      if (( ROUND >= RESAMPLE_ROUNDS )) || [[ "$(python -c 'import json, sys; print(len(json.load(open(sys.argv[1]))))' "${RESAMPLE_PROMPTS}")" == 0 ]]; then
        break
      fi
      RESAMPLE="${PROBE_DIR}/${SPLIT}__resample_${ROUND}.json"
      python -m pipeline generate --task "${TASK}" --method no_hint_reference --async \
        --model "${GEN_MODEL}" --split "${SPLIT}" --prompts "${RESAMPLE_PROMPTS}" \
        --output "${RESAMPLE}" --num-samples 8 --sample-strategy all --seed $((ROUND + 1)) \
        --max-new-tokens "${MAX_NEW_TOKENS}" --data-parallel-size "${GPUS}" --data-name "${DATA_NAME}"
      EXTRA+=("$(scored "${RESAMPLE}")")
    done
  done
fi

if wants train_sft; then
  python -m pipeline train_sft --task "${TASK}" --method "${METHOD}" --compose-k "${COMPOSE_K}" \
    --run-id "${RUN_ID_SFT}" --experiment-name "${RUN_ID_SFT}" \
    --base-model "${INIT_MODEL}" --data-name "${DATA_NAME}" \
    --dataset "$(method_artifact_path "${DS_DIR}" sft_train "${METHOD}" "${SFT_DESC}" .json)" \
    --eval-dataset "$(method_artifact_path "${DS_DIR}" sft_val "${METHOD}" "${SFT_DESC}" .json)" \
    --max-length "${SFT_MAX_LENGTH}" ${STRIP_THINK}
fi

if wants train_rl; then
  if [[ "${CALIBRATE}" == 1 ]]; then
    hint_ref_train_args "${TASK}" "${METHOD}" "${DATA_NAME}" "${HINT_REF_RUN_ID}" "${HINT_REF_TOKENS}" \
      "${HINT_REF_THRESHOLD}" "${COMPOSE_K}"
  fi
  python -m pipeline train_rl --task "${TASK}" --method "${METHOD}" --compose-k "${COMPOSE_K}" \
    --run-id "${RUN_ID_SFT}" --experiment-name "${RUN_ID_RL}" \
    --sft-model "$(method_model_path "${DATA_NAME}" "${METHOD}" sft "${RUN_ID_SFT}")" \
    --data-name "${DATA_NAME}" --total-steps "${TOTAL_STEPS}" \
    --max-prompt-length "${MAX_PROMPT_LENGTH}" --overwrite \
    "${HINT_REF_TRAIN_ARGS[@]}" \
    --reward-kwargs compose_aggregate="${COMPOSE_AGGREGATE}" abstain_score="${ABSTAIN_SCORE}" \
    --override trainer.val_before_train=True \
    --override actor_rollout_ref.rollout.val_kwargs.do_sample=True \
               actor_rollout_ref.rollout.val_kwargs.temperature=1 \
               actor_rollout_ref.rollout.val_kwargs.n="${HINT_REF_VAL_N}" \
               data.filter_overlong_prompts=True \
               data.filter_overlong_prompts_workers=8
fi

if wants evaluate; then
  python -m pipeline evaluate --task "${TASK}" --method "${METHOD}" --compose-k "${COMPOSE_K}" \
    --run-id "${RUN_ID_RL}" --data-name "${DATA_NAME}" --model rl \
    --data-parallel-size "${GPUS}" --async --num-samples 10 --split "${EVAL_SPLIT}"
  if [[ "${EVAL_ALL_CKPTS}" == 1 ]]; then
    EVAL_MODEL="$(method_model_path "${DATA_NAME}" "${METHOD}" rl "${RUN_ID_RL}")"
    eval_extra_checkpoints "${EVAL_MODEL%/model}" "${EVAL_STEM}" \
      --task "${TASK}" --method "${METHOD}" --compose-k "${COMPOSE_K}" --run-id "${RUN_ID_RL}" \
      --data-name "${DATA_NAME}" --data-parallel-size "${GPUS}" --async --num-samples 10 --split "${EVAL_SPLIT}"
  fi
fi

if wants chain; then
  EVAL_MODEL="$(method_model_path "${DATA_NAME}" "${METHOD}" rl "${RUN_ID_RL}")"
  python -m pipeline chain --task "${TASK}" --method "${METHOD}" \
    --results "${EVAL_MODEL%/model}/evals/${EVAL_STEM}.json" --max-hints "${COMPOSE_K}"
  if [[ "${EVAL_ALL_CKPTS}" == 1 ]]; then
    for results in "${EVAL_MODEL%/model}"/evals/${EVAL_STEM}__*.json; do
      if [[ -e "${results}" && "${results}" != *_chained.json ]]; then
        python -m pipeline chain --task "${TASK}" --method "${METHOD}" \
          --results "${results}" --max-hints "${COMPOSE_K}"
      fi
    done
  fi
fi
