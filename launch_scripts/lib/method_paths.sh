# Artifact paths for the run_pipeline_*.sh launchers, matching pipeline/core/method.py.
# Paths are relative to the working directory, which the launchers expect to be the
# repo root. Only canonical method names are used; pre-rename artifacts are never read.

# method_model_path MODELS_NAME METHOD STAGE RUN_ID
#   models/<MODELS_NAME>/<METHOD>_<STAGE>/<RUN_ID>/model
method_model_path() {
  echo "models/$1/$2_$3/$4/model"
}

# method_artifact_path DIR SPLIT METHOD DESC EXT
#   <DIR>/<SPLIT>__<METHOD>[__<DESC>]<EXT>, the pipeline's artifact naming (DESC may be "").
method_artifact_path() {
  local dir="$1" split="$2" method="$3" desc="$4" ext="$5"
  echo "${dir}/${split}__${method}${desc:+__${desc}}${ext}"
}

# gen_model_short GEN_MODEL
#   Lowercased short name of the model that writes SFT data, used in SFT data file names:
#   Qwen/Qwen3-14B -> qwen3-14b; a local checkpoint .../<run_id>/model -> <run_id>.
gen_model_short() {
  local name="${1%/}"
  if [[ "${name##*/}" == model ]]; then
    name="${name%/model}"
  fi
  name="${name##*/}"
  echo "${name,,}"
}
