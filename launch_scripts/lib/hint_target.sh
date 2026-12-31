# Reference hint targets for train_rl validation (pipeline/commands/hint_targets.py).
# The reference is a hint_reference RL run under models/<DATA_NAME>/ evaluated on rl_val
# with 10 samples per prompt; annotate_val adds its per-problem targets to a copy of the
# method's rl_val parquet (rl_val__<method>__ref-<run>[-t<tokens>][-th<threshold>].parquet).
# Composed methods pass a trailing COMPOSE_K to every helper: the reference is then a
# hint_reference_composed run with that K, evaluated into rl_val_k<K>_10s[_t<tokens>].json,
# whose default budget (no _t tag) is 2048*K.

# hint_ref_eval_path DATA_NAME REF_RUN_ID TOKENS [COMPOSE_K]
#   models/<DATA_NAME>/hint_reference_rl/<REF_RUN_ID>/evals/rl_val_10s[_t<TOKENS>].json, or
#   models/<DATA_NAME>/hint_reference_composed_rl/<REF_RUN_ID>/evals/rl_val_k<K>_10s[_t<TOKENS>].json
hint_ref_eval_path() {
  local tag="" k="${4:-}"
  if [[ -n "${k}" ]]; then
    if [[ "$3" != $((2048 * k)) ]]; then
      tag="_t$3"
    fi
    echo "models/$1/hint_reference_composed_rl/$2/evals/rl_val_k${k}_10s${tag}.json"
    return
  fi
  if [[ "$3" != 2048 ]]; then
    tag="_t$3"
  fi
  echo "models/$1/hint_reference_rl/$2/evals/rl_val_10s${tag}.json"
}

# hint_ref_require TASK DATA_NAME REF_RUN_ID TOKENS [COMPOSE_K]
#   Exit with the evaluate command that produces the reference eval if it is missing.
hint_ref_require() {
  local task="$1" data="$2" ref="$3" tokens="$4" k="${5:-}" path output="" method=hint_reference compose=""
  path="$(hint_ref_eval_path "${data}" "${ref}" "${tokens}" ${k:+"${k}"})"
  if [[ -e "${path}" ]] || compgen -G "${path%.json}.shard*.json" > /dev/null; then
    return 0
  fi
  if [[ -n "${k}" ]]; then
    method=hint_reference_composed
    compose=" --compose-k ${k}"
    if [[ "${tokens}" != $((2048 * k)) ]]; then
      output=" --output ${path}"
    fi
  elif [[ "${tokens}" != 2048 ]]; then
    output=" --output ${path}"
  fi
  echo "No hint reference eval at ${path}. Run it first (or turn calibration off: CALIBRATE=0, or for sys_2_continue no HINT_REF_RUN_ID):" >&2
  if [[ -n "${k}" ]]; then
    echo "  python -m pipeline create_prompts --task ${task} --data-name ${data} --method ${method}${compose}" \
         "--split rl_val   # if data/${data}/problems_with_format/rl_val__${method}__k${k}.parquet is missing" >&2
  fi
  echo "  python -m pipeline evaluate --task ${task} --data-name ${data} --method ${method}${compose}" \
       "--run-id ${ref} --model rl --split rl_val --num-samples 10 --temperature 1.0 --top-p 1.0" \
       "--max-new-tokens ${tokens}${output}" >&2
  exit 1
}

# hint_ref_annotate TASK METHOD DATA_NAME REF_RUN_ID TOKENS THRESHOLD [COMPOSE_K]
#   Write the method's annotated rl_val parquet (a no-op when it is already up to date).
hint_ref_annotate() {
  python -m pipeline annotate_val --task "$1" --method "$2" --data-name "$3" \
    --ref-run-id "$4" --ref-max-new-tokens "$5" --threshold "$6" ${7:+--compose-k "$7"}
}

# hint_ref_val_path TASK METHOD DATA_NAME REF_RUN_ID TOKENS THRESHOLD [COMPOSE_K]
#   Path of the annotated rl_val parquet that hint_ref_annotate writes.
hint_ref_val_path() {
  python -c 'import sys
from pipeline.commands.hint_targets import annotated_val_desc
from pipeline.core.method import Method
task, method, data, ref, tokens, threshold = sys.argv[1:7]
k = int(sys.argv[7]) if len(sys.argv) > 7 else None
m = Method.load(method, task)
m.set_compose_k(k)
print(m.formatted_path(data, "rl_val", annotated_val_desc(ref, int(tokens), float(threshold), k)))' "$@"
}

# hint_ref_train_args TASK METHOD DATA_NAME REF_RUN_ID TOKENS THRESHOLD [COMPOSE_K]
#   Annotate rl_val, then set HINT_REF_TRAIN_ARGS (train_rl flags that validate on it and keep
#   the accuracy vs. hint-distance Pareto front) and HINT_REF_VAL_N (validation samples per prompt).
HINT_REF_TRAIN_ARGS=()
HINT_REF_VAL_N=1
hint_ref_train_args() {
  hint_ref_annotate "$@"
  HINT_REF_TRAIN_ARGS=(--val-prompts "$(hint_ref_val_path "$@")" --save-hint-pareto)
  HINT_REF_VAL_N=4
}

# eval_extra_checkpoints RUN_DIR EVAL_STEM EVALUATE_ARGS...
#   Evaluate every stored checkpoint besides best (which `--model rl` writes to
#   evals/<EVAL_STEM>.json) into RUN_DIR/evals/<EVAL_STEM>__<label>.json, passing EVALUATE_ARGS
#   through to `pipeline evaluate`. Labels, in order: best_hint_0, best_combined,
#   hint_pareto-global_step_N, best_hint_acc, last. A label whose checkpoint resolves to one
#   already evaluated (e.g. last -> best_hint_0, best_hint_acc -> hint_pareto/...) gets a symlink
#   to that eval instead of a second run.
eval_extra_checkpoints() {
  local run="$1" stem="$2" path real label output
  local -A evaluated=()
  shift 2
  mkdir -p "${run}/evals"
  evaluated["$(realpath -m "${run}/best")"]="${stem}.json"
  for path in "${run}/best_hint_0" "${run}/best_combined" "${run}"/hint_pareto/global_step_* \
              "${run}/best_hint_acc" "${run}/last"; do
    if [[ ! -d "${path}" ]]; then
      continue
    fi
    real="$(realpath "${path}")"
    label="${path#"${run}/"}"
    output="${stem}__${label//\//-}.json"
    if [[ -n "${evaluated[${real}]:-}" ]]; then
      ln -sfn "${evaluated[${real}]}" "${run}/evals/${output}"
      continue
    fi
    python -m pipeline evaluate "$@" --model "${path}" --output "${run}/evals/${output}" < /dev/null
    evaluated["${real}"]="${output}"
  done
}
