#!/bin/bash
# Usage: bash launch_scripts/run_train_f.sh <task> <run_id> <trained_ac_model_path> <data_name> [train_rl options...]
# Also accepts launcher's arguments 5..9 (backbone, K, alpha, base, SFT suffix),
# all unused, before any train_rl options.
# The checkpoint must be a trained Method AC RL export, not its SFT parent.

set -euo pipefail

TASK="$1"
RUN_ID="$2"
AC_MODEL="$3"
DATA_NAME="$4"
shift 4
if [[ "${1:-}" == "true" || "${1:-}" == "false" ]]; then
  shift 5
fi
NUM_HINTS="${NUM_HINTS:-5}"

if [[ ! -f "${AC_MODEL}/config.json" ]]; then
  echo "Trained Method AC model not found: ${AC_MODEL}" >&2
  exit 1
fi

PROMPTS_DIR="data/${DATA_NAME}/problems_with_format"
for SPLIT in rl_train rl_val; do
  if [[ ! -f "${PROMPTS_DIR}/${SPLIT}__method_f.parquet" ]] &&
     ! compgen -G "${PROMPTS_DIR}/${SPLIT}__method_f.shard*.parquet" > /dev/null; then
    python -m pipeline create_prompts \
      --task "${TASK}" \
      --method method_f \
      --data-name "${DATA_NAME}" \
      --split "${SPLIT}" \
      --num-hints "${NUM_HINTS}"
  fi
done

# Method F trains only the success head; the AC solver stays frozen.
# Defaults: 100 updates, validation every 20, BCE weight 1, interval 50 tokens.
python -m pipeline train_rl \
  --task "${TASK}" \
  --method method_f \
  --run-id "${RUN_ID}" \
  --base-model "${AC_MODEL}" \
  --data-name "${DATA_NAME}" \
  --override actor_rollout_ref.rollout.val_kwargs.do_sample=True \
             actor_rollout_ref.rollout.val_kwargs.temperature=1 \
             actor_rollout_ref.rollout.val_kwargs.n=1 \
             data.filter_overlong_prompts=True \
             data.filter_overlong_prompts_workers=8 \
  "$@"
