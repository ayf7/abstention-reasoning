#!/bin/bash
# Usage: bash launch_scripts/run_eval_composed.sh [gpus]
# Evaluate last/best checkpoints of finished composed RL runs (10 samples each).
# Existing eval outputs are skipped; set OVERWRITE=1 to re-run them.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"
MODELS_ROOT="${MODELS_ROOT:-/data/tanyagoyal/models}"
DATA_ROOT="${DATA_ROOT:-${REPO_ROOT}/data}"
OVERWRITE="${OVERWRITE:-0}"
GPUS="${1:-1}"
SUCCEEDED=0
FAILED=0
SKIPPED=0

run_eval() {
  local data_name="$1" method="$2" run_id="$3" compose_k="$4"
  local task="${data_name}"
  local run_dir="${MODELS_ROOT}/${data_name}/${method}_rl/${run_id}"
  local prompts="${DATA_ROOT}/${data_name}/problems_with_format/eval__${method}__k${compose_k}.json"
  local max_new_tokens=$((2048 * compose_k))
  local checkpoint model output status
  if [[ "${data_name}" == math_o3 ]]; then
    task=math
  fi

  for checkpoint in last best; do
    model="${run_dir}/${checkpoint}"
    output="${run_dir}/evals/eval_k${compose_k}_${checkpoint}_10s.json"
    if [[ ! -s "${prompts}" ]]; then
      printf 'SKIP %s/%s: missing eval prompts %s\n' "${run_dir}" "${checkpoint}" "${prompts}" >&2
      SKIPPED=$((SKIPPED + 1))
      continue
    fi
    if [[ ! -s "${model}/config.json" ]]; then
      printf 'SKIP %s: missing checkpoint config\n' "${model}" >&2
      SKIPPED=$((SKIPPED + 1))
      continue
    fi
    if [[ "${OVERWRITE}" != 1 && -s "${output}" ]]; then
      printf 'SKIP %s: eval exists (OVERWRITE=1 to re-run)\n' "${output}" >&2
      SKIPPED=$((SKIPPED + 1))
      continue
    fi
    printf '\nEvaluating %s -> %s\n' "${model}" "${output}"
    if python -m pipeline evaluate \
      --task "${task}" \
      --data-name "${data_name}" \
      --method "${method}" \
      --model "${model}" \
      --prompts "${prompts}" \
      --output "${output}" \
      --num-samples 10 \
      --max-new-tokens "${max_new_tokens}" \
      --data-parallel-size "${GPUS}" \
      --async \
      --compose-k "${compose_k}"; then
      SUCCEEDED=$((SUCCEEDED + 1))
    else
      status=$?
      printf 'FAILED %s (exit %s); continuing\n' "${model}" "${status}" >&2
      FAILED=$((FAILED + 1))
    fi
  done
}

run_eval countdown baseline_composed 11_19-baseline_composed-qwen3-4b-k2 2
run_eval countdown baseline_composed 11_25-baseline_composed-qwen2.5-3b-k2-stitched 2
run_eval countdown baseline_composed 11_26-baseline_composed-qwen2.5-3b-k2-stitched 2
run_eval countdown baseline_composed 11_26-baseline_composed-qwen2.5-3b-k2-stitched-mean 2
run_eval countdown baseline_composed 11_26-baseline_composed-qwen3-4b-k2-stitched 2
run_eval countdown baseline_composed 11_26-baseline_composed-qwen3-4b-k2-stitched-mean 2

run_eval math_o3 baseline_composed 11_18-baseline_composed-qwen2.5-3b-k2 2
run_eval math_o3 baseline_composed 11_19-baseline_composed-qwen3-4b-k2 2
run_eval math_o3 method_b_composed 11_25-method_b_composed-qwen2.5-3b-k2_quad-a1.5_b0.1 2
run_eval math_o3 method_b_composed 11_25-method_b_composed-qwen3-4b-k2_quad-a1.5_b0.1 2
run_eval math_o3 method_b_composed 11_26-method_b_composed-qwen2.5-3b-k2_quad-a1_b0.1 2
run_eval math_o3 method_b_composed 11_26-method_b_composed-qwen3-4b-k2_quad-a1_b0.1 2

printf '\nFinished: %s succeeded, %s failed, %s skipped\n' "${SUCCEEDED}" "${FAILED}" "${SKIPPED}"
