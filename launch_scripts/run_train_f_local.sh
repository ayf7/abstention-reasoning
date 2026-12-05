#!/bin/bash
# Local Countdown Qwen2.5-3B classifier training on all four GPUs.
# Usage: bash launch_scripts/run_train_f_local.sh [train_rl options...]

set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-${HOME}/miniconda3/envs/abEnv/bin/python}"
if [[ ! -x "${PYTHON_BIN}" ]]; then
  echo "Training Python not found: ${PYTHON_BIN}; set PYTHON_BIN to the abEnv interpreter." >&2
  exit 1
fi

export PATH="$(dirname "${PYTHON_BIN}"):${PATH}"
export PYTHONPATH="${REPO}/verl:${REPO}${PYTHONPATH:+:${PYTHONPATH}}"
export CUDA_VISIBLE_DEVICES=0,1,2,3
cd "${REPO}"

exec bash launch_scripts/run_train_f.sh \
  countdown \
  qwen2.5-3b-local-4gpu \
  models/countdown/method_ac_rl/qwen2.5-3b/model \
  countdown \
  --n-gpus-per-node 4 \
  --tensor-parallel-size 1 \
  --total-steps 100 \
  --test-freq 20 \
  "$@"
