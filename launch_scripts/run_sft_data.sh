#!/bin/bash
# Usage: bash launch_scripts/run_sft_data.sh <task> [gen_model] [compose_k]
# Launched per task via submit_sft_data_template.yaml.
#
# MODE=composed (default): SFT data for baseline_composed (K problems per datapoint, math/countdown only).
# MODE=hints: sys_2_continue (hint mix) + hint_reference SFT data.
# MODE=composed_hints: method_b_composed (K subparts, <request>i</request> serves subpart i's
#   full solution). A no-hint probe ranks difficulty and per-subpart pass rates; forced requests
#   name the hardest subparts first, once the model is reasoning about that subpart.
#   Malformed generations (bad/repeated ids, exhausted pool,
#   broken grammar) are dropped. HINT_MIX keys must be 0..K.
# MODE=composed_stitched: baseline_composed SFT data stitched from correct single-problem
#   traces (no_hint_reference prompts, NUM_SAMPLES samples, 2048 tokens). Existing composed groups
#   are preserved; a group is kept only when every subpart has a usable correct trace.
#   Output: {split}__baseline_composed__k{K}__stitched.json (train with SFT_DATA_DESC=stitched).
#   DP=<n> sets --data-parallel-size for generation.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/lib/method_paths.sh"

TASK="$1"
GEN_MODEL="${2:-Qwen/Qwen3-14B}"
COMPOSE_K="${3:-${COMPOSE_K:-2}}"
MODE="${MODE:-composed}"
# Exact share of examples per hint count. Each problem is capped at its count.
HINT_MIX="${HINT_MIX:-0:0.4,1:0.3,2:0.3}"
# Suffix for the output files: <split>__sys_2_continue__<SUFFIX>.json. Train on them with --dataset.
SUFFIX="${SUFFIX:-hintmix}"
# Most hints any problem can get; must match the keys in HINT_MIX.
MAX_HINTS="${MAX_HINTS:-2}"

DATA_NAME="$TASK"
if [ "$TASK" = "sql" ]; then
  DATA_NAME="sql_2"
fi
if [ "$TASK" = "math" ]; then
  DATA_NAME="math_o3"
fi

if [ "$MODE" = "composed" ]; then
  if [ "$TASK" != "math" ] && [ "$TASK" != "countdown" ]; then
    echo "baseline_composed supports only math and countdown (got: $TASK)" >&2
    exit 1
  fi
  # Baseline uses the CLI default of 2048 (generate --max-new-tokens, train_rl --max-response-length); scale by K.
  MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-$((2048 * COMPOSE_K))}"
  NUM_SAMPLES="${NUM_SAMPLES:-8}"

  # Build prompts if missing. Partitions are untouched; groups are fixed by the seed.
  if [ ! -f "data/${DATA_NAME}/problems_with_format/sft_train__baseline_composed__k${COMPOSE_K}.json" ] || \
     [ ! -f "data/${DATA_NAME}/problems_with_format/sft_val__baseline_composed__k${COMPOSE_K}.json" ]; then
    python -m pipeline create_prompts --task "${TASK}" --method baseline_composed \
      --compose-k "${COMPOSE_K}" --split all --data-name "${DATA_NAME}"
  fi

  # Outputs: data/${DATA_NAME}/sft_datasets/{split}__baseline_composed__k${COMPOSE_K}.json
  # A sample counts as correct only if all K subparts are correct.
  for SPLIT in sft_train sft_val; do
    python -m pipeline generate --task "${TASK}" --method baseline_composed \
      --compose-k "${COMPOSE_K}" --async \
      --model "${GEN_MODEL}" --split "${SPLIT}" \
      --num-samples "${NUM_SAMPLES}" --sample-strategy random_correct \
      --max-new-tokens "${MAX_NEW_TOKENS}" \
      --data-name "${DATA_NAME}"
  done
elif [ "$MODE" = "composed_stitched" ]; then
  if [ "$TASK" != "math" ] && [ "$TASK" != "countdown" ]; then
    echo "baseline_composed supports only math and countdown (got: $TASK)" >&2
    exit 1
  fi
  NUM_SAMPLES="${NUM_SAMPLES:-8}"
  STITCH_ROUNDS="${STITCH_ROUNDS:-1}"
  if [[ "${STITCH_ROUNDS}" != "1" ]]; then
    echo "Fixed composed prompt datapoints require STITCH_ROUNDS=1." >&2
    exit 1
  fi

  for SPLIT in sft_train sft_val; do
    if [[ ! -f "data/${DATA_NAME}/problems_with_format/${SPLIT}__baseline_composed__k${COMPOSE_K}.json" ]] &&
       ! compgen -G "data/${DATA_NAME}/problems_with_format/${SPLIT}__baseline_composed__k${COMPOSE_K}.shard*.json" > /dev/null; then
      python -m pipeline create_prompts --task "${TASK}" --method baseline_composed \
        --compose-k "${COMPOSE_K}" --split "${SPLIT}" --data-name "${DATA_NAME}"
    fi
    PROMPT_STEM="data/${DATA_NAME}/problems_with_format/${SPLIT}"
    # Prompts from before the rename are under __baseline (pipeline/core/method_names.py).
    if [[ ! -f "${PROMPT_STEM}__no_hint_reference.json" && ! -f "${PROMPT_STEM}__baseline.json" ]] &&
       ! compgen -G "${PROMPT_STEM}__no_hint_reference.shard*.json" > /dev/null &&
       ! compgen -G "${PROMPT_STEM}__baseline.shard*.json" > /dev/null; then
      python -m pipeline create_prompts --task "${TASK}" --method no_hint_reference --split "${SPLIT}" \
        --data-name "${DATA_NAME}"
    fi
    # Single-problem traces at the no_hint_reference budget; problems with no correct sample are dropped.
    # generate resumes from an existing output, so a rerun only fills in missing problems.
    SOURCE="$(method_artifact_path "data/${DATA_NAME}/.scratch" "${SPLIT}" no_hint_reference "correct${NUM_SAMPLES}" .json)"
    python -m pipeline generate --task "${TASK}" --method no_hint_reference --async \
      --model "${GEN_MODEL}" --split "${SPLIT}" \
      --num-samples "${NUM_SAMPLES}" --sample-strategy random_correct \
      --max-new-tokens 2048 --data-name "${DATA_NAME}" --output "${SOURCE}" \
      ${DP:+--data-parallel-size "${DP}"}
    python -m pipeline stitch_composed_sft --task "${TASK}" --compose-k "${COMPOSE_K}" \
      --split "${SPLIT}" --source "${SOURCE}" --rounds "${STITCH_ROUNDS}" --data-name "${DATA_NAME}"
  done
elif [ "$MODE" = "composed_hints" ]; then
  if [ "$TASK" != "math" ] && [ "$TASK" != "countdown" ]; then
    echo "method_b_composed supports only math and countdown (got: $TASK)" >&2
    exit 1
  fi
  MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-$((2048 * COMPOSE_K))}"
  NUM_SAMPLES="${NUM_SAMPLES:-8}"
  COMPOSED_HINT_MIX="${HINT_MIX_COMPOSED:-0:0.4,1:0.3,2:0.3}"

  if [ ! -f "data/${DATA_NAME}/problems_with_format/sft_train__method_b_composed__k${COMPOSE_K}.json" ] || \
     [ ! -f "data/${DATA_NAME}/problems_with_format/sft_val__method_b_composed__k${COMPOSE_K}.json" ]; then
    python -m pipeline create_prompts --task "${TASK}" --method method_b_composed \
      --compose-k "${COMPOSE_K}" --split all --data-name "${DATA_NAME}"
  fi

  for SPLIT in sft_train sft_val; do
    PROBE="data/${DATA_NAME}/.scratch/${SPLIT}__method_b_composed__k${COMPOSE_K}__probe.json"
    OUT="data/${DATA_NAME}/sft_datasets/${SPLIT}__method_b_composed__k${COMPOSE_K}.json"
    rm -f "${PROBE}" "${OUT}"

    # Same prompts with requests banned: all-K pass rate + per-subpart pass rates.
    python -m pipeline generate --task "${TASK}" --method method_b_composed \
      --compose-k "${COMPOSE_K}" --async \
      --model "${GEN_MODEL}" --split "${SPLIT}" --no-hints --num-samples "${NUM_SAMPLES}" \
      --max-new-tokens "${MAX_NEW_TOKENS}" \
      --data-name "${DATA_NAME}" --output "${PROBE}"

    python -m pipeline generate --task "${TASK}" --method method_b_composed \
      --compose-k "${COMPOSE_K}" --async \
      --model "${GEN_MODEL}" --split "${SPLIT}" --max-hints "${COMPOSE_K}" \
      --hint-schedule "${PROBE}" --hint-mix "${COMPOSED_HINT_MIX}" --target-correct-rate 0.5 \
      --max-new-tokens "${MAX_NEW_TOKENS}" \
      --output "${OUT}" --data-name "${DATA_NAME}"
  done
elif [ "$MODE" = "hints" ]; then
  for SPLIT in sft_train sft_val; do
    # generate resumes from existing outputs, so remove them to regenerate from scratch
    rm -f "data/${DATA_NAME}/.scratch/${SPLIT}__no_hint_reference__probe.json" \
          "data/${DATA_NAME}/sft_datasets/${SPLIT}__sys_2_continue__${SUFFIX}.json"

    python -m pipeline generate --task "${TASK}" --method no_hint_reference --async \
      --model "${GEN_MODEL}" --split "${SPLIT}" --no-hints --num-samples 8 \
      --data-name "${DATA_NAME}" \
      --output data/${DATA_NAME}/.scratch/${SPLIT}__no_hint_reference__probe.json

    # Schedule hints from that probe -- harder problems get more -- and oversample
    # until the worst hint bucket is half correct. The profile is derived in memory; only the
    # dataset is written.
    python -m pipeline generate --task "${TASK}" --method sys_2_continue --async \
        --model "${GEN_MODEL}" --split "${SPLIT}" --max-hints "${MAX_HINTS}" \
        --hint-schedule data/${DATA_NAME}/.scratch/${SPLIT}__no_hint_reference__probe.json \
        --hint-mix "${HINT_MIX}" --target-correct-rate 0.5 \
        --output "data/${DATA_NAME}/sft_datasets/${SPLIT}__sys_2_continue__${SUFFIX}.json" \
        --data-name "${DATA_NAME}"
  done

  python -m pipeline generate --task "${TASK}" --data-name "${DATA_NAME}" --method hint_reference --model "${GEN_MODEL}" \
  --split sft_train --num-samples 8 --sample-strategy random_correct --async 

  python -m pipeline generate --task "${TASK}" --data-name "${DATA_NAME}" --method hint_reference --model "${GEN_MODEL}" \
  --split sft_val --num-samples 8 --sample-strategy random_correct --async 
else
  echo "Unknown MODE: $MODE (expected composed, composed_hints or hints)" >&2
  exit 1
fi
