#!/bin/bash
# Local Math Method A data generation + full-model SFT, two GPUs per model.
# Usage: bash launch_scripts/run_train_a_local.sh

set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-${HOME}/miniconda3/envs/abEnv/bin/python}"
TASK=math
DATA_NAME=math_o3
MODELS=(qwen2.5-3b qwen3-4b)
GPUS=("0,1" "2,3")
# Existing hint_reference runs, named before the method rename.
AC_RUN_PREFIX=11_10-method_ac-

if [[ ! -x "${PYTHON_BIN}" ]]; then
  echo "Training Python not found: ${PYTHON_BIN}" >&2
  exit 1
fi

export PATH="$(dirname "${PYTHON_BIN}"):${PATH}"
export PYTHONPATH="${REPO}/verl:${REPO}${PYTHONPATH:+:${PYTHONPATH}}"
export WANDB_MODE="${WANDB_MODE:-offline}"
export SFT_MODEL_DTYPE=bfloat16
export SFT_BATCH_SIZE=1
export SFT_GRADIENT_ACCUMULATION_STEPS=8
export SFT_NPROC_PER_NODE=2
export SOLVER_TENSOR_PARALLEL_SIZE=2
cd "${REPO}"

# Prepare shared prompts before launching concurrent generation jobs.
PROMPTS_DIR="data/${DATA_NAME}/problems_with_format"
for SPLIT in rl_ver_train rl_ver_val; do
  # Prompts from before the rename are under __method_ac (pipeline/core/method_names.py).
  if [[ ! -f "${PROMPTS_DIR}/${SPLIT}__hint_reference.parquet" && ! -f "${PROMPTS_DIR}/${SPLIT}__method_ac.parquet" ]] &&
     ! compgen -G "${PROMPTS_DIR}/${SPLIT}__hint_reference.shard*.parquet" > /dev/null &&
     ! compgen -G "${PROMPTS_DIR}/${SPLIT}__method_ac.shard*.parquet" > /dev/null; then
    python -m pipeline create_prompts --task "${TASK}" --method hint_reference \
      --data-name "${DATA_NAME}" --split "${SPLIT}" --num-hints 5
  fi
done

PIDS=()
for I in "${!MODELS[@]}"; do
  MODEL="${MODELS[$I]}"
  AC_RUN_ID="${AC_RUN_PREFIX}${MODEL}"
  RUN_DIR="models/${DATA_NAME}/method_a_sft/${AC_RUN_ID}"
  mkdir -p "${RUN_DIR}"
  LOG="${RUN_DIR}/local_$(date +%Y%m%d_%H%M%S).log"
  echo "${MODEL}: GPU ${GPUS[$I]}, log ${REPO}/${LOG}"
  CUDA_VISIBLE_DEVICES="${GPUS[$I]}" AC_RUN_ID="${AC_RUN_ID}" \
    bash launch_scripts/run_train_a.sh "${TASK}" "${MODEL}" unused "${DATA_NAME}" \
    > "${LOG}" 2>&1 &
  PIDS+=("$!")
done

STATUS=0
for PID in "${PIDS[@]}"; do
  wait "${PID}" || STATUS=1
done
exit "${STATUS}"
