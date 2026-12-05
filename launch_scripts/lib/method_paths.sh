# Artifact paths for the run_pipeline_*.sh launchers, with the method-rename fallback.
#
# Methods were renamed (pipeline/core/method_names.py); artifacts written before the
# rename keep their old names. These helpers return the canonical path unless only the
# legacy-named artifact exists, matching pipeline/core/method.py. Paths are relative
# to the working directory, which the launchers expect to be the repo root.

# Mirror of LEGACY_ARTIFACT_NAMES in pipeline/core/method_names.py
# (tests/test_pipeline_launchers.py checks that they agree).
legacy_artifact_name() {
  case "$1" in
    no_hint_reference) echo baseline ;;
    hint_reference) echo method_ac ;;
    sys_2_continue) echo method_b ;;
    system_2_rollback) echo method_b_abs ;;
  esac
}

# existing_or_canonical CANONICAL [LEGACY]: LEGACY only when it exists and CANONICAL does not.
existing_or_canonical() {
  if [[ ! -e "$1" && ! -L "$1" && -n "${2:-}" && ( -e "$2" || -L "$2" ) ]]; then
    echo "$2"
  else
    echo "$1"
  fi
}

# method_model_path MODELS_NAME METHOD STAGE RUN_ID
#   models/<MODELS_NAME>/<METHOD>_<STAGE>/<RUN_ID>/model, resolved by run directory.
method_model_path() {
  local models="$1" method="$2" stage="$3" run_id="$4" legacy run_dir
  legacy="$(legacy_artifact_name "${method}")"
  run_dir="$(existing_or_canonical "models/${models}/${method}_${stage}/${run_id}" \
    "${legacy:+models/${models}/${legacy}_${stage}/${run_id}}")"
  echo "${run_dir}/model"
}

# method_artifact_path DIR SPLIT METHOD DESC EXT
#   <DIR>/<SPLIT>__<METHOD>[__<DESC>]<EXT>, the pipeline's artifact naming (DESC may be "").
method_artifact_path() {
  local dir="$1" split="$2" method="$3" desc="$4" ext="$5" legacy
  legacy="$(legacy_artifact_name "${method}")"
  existing_or_canonical "${dir}/${split}__${method}${desc:+__${desc}}${ext}" \
    "${legacy:+${dir}/${split}__${legacy}${desc:+__${desc}}${ext}}"
}
