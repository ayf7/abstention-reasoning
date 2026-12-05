#!/bin/bash
# Submits one k8s job per (TASK, MODEL) combo, each running
# the runner selected by RUN_TRAIN_SCRIPT inside the pod. Generates the pod manifest
# in-memory (via sed substitution on submit_train_template.yaml, which uses
# __TASK__/__MODEL__/__HF_MODEL__ placeholders) and pipes it directly to
# `kubectl create -f -` -- no per-combo yaml/sh files are written to disk or
# need to be committed. The selected runner (referenced inside the pod, which
# git-clones the repo) must be pushed beforehand.
#
# Usage: bash launch_train_jobs.sh



set -euo pipefail

# TASKS=(math)
# MODELS=(qwen2.5-3b qwen3-4b-base)

# for TASK in "${TASKS[@]}"; do
#   for MODEL in "${MODELS[@]}"; do
#     sed "s|__TASK__|${TASK}|; s|__MODEL__|${MODEL}|" submit_train_template.yaml \
#       | kubectl create -f -
#   done
# done

TASKS=(countdown)
DATA_NAME=countdown
RUN_TRAIN_SCRIPT="run_train_composer_b.sh"
COMPOSE_K=2
SFT_DATA_DESC="" #stitched
SUCCESS_UPDATE_BACKBONE=true
MODELS=(qwen2.5-3b qwen3-4b) #) # 
ALPHA=1
BASE=0.1
# Steps for the run_pipeline_*.sh runners (comma-separated, run in pipeline order):
# create_prompts, sft_generate, train_sft, train_rl, evaluate. Other runners ignore it.
PIPELINE="train_rl"
# Extra key=value options for the run_pipeline_*.sh runners, space-separated
# (e.g. "GPUS=1 NUM_HINTS=5" for named-argument runners, "gpus=1" for others). Leave empty for other runners.
RUNNER_OPTS=""
# Runner arguments: task, model, HF model, data name, backbone flag, K, alpha, base, SFT suffix., pipeline=<steps>.
# Runners listed here take only named KEY=VALUE arguments instead (RUNNER_OPTS must then
# use their keys too, e.g. "GPUS=1 RUN_ID_SFT=12_05-no_hint_reference-qwen3-4b").
NAMED_ARG_RUNNERS=(run_pipeline_no_hint_reference.sh run_pipeline_hint_reference.sh)


# Short name -> HuggingFace base model id. Qwen3 models use the -Base
# (non-instruct/non-reasoning) variant for cold-start SFT/RL, matching the
# convention used elsewhere in launch_scripts (e.g. run_jobs_temp.sh).
declare -A MODEL_MAP=(
  ["qwen2.5-1.5b"]="Qwen/Qwen2.5-1.5B"
  ["qwen2.5-3b"]="Qwen/Qwen2.5-3B"
  ["qwen3-4b"]="Qwen/Qwen3-4B-Base"
  ["qwen3-8b"]="Qwen/Qwen3-8B-Base"
)

# GPUs requested per model. verl's n_gpus_per_node auto-detects via
# torch.cuda.device_count(), so bumping the k8s GPU request here is enough
# to make FSDP shard params/optimizer state across GPUs -- no extra
# --n-gpus-per-node flag needed. The 8b model's unsharded Adam optimizer
# state doesn't fit on a single GPU alongside the colocated vLLM rollout
# engine (see launch_train_jobs OOM), so it gets 2 GPUs; smaller models fit
# on 1.
declare -A GPU_MAP=(
  ["qwen2.5-1.5b"]=1
  ["qwen2.5-3b"]=1
  ["qwen3-4b"]=1
  ["qwen3-8b"]=2
)


for TASK in "${TASKS[@]}"; do
  for MODEL in "${MODELS[@]}"; do
    HF_MODEL="${MODEL_MAP[$MODEL]}"
    GPUS="${GPU_MAP[$MODEL]}"
    if [[ " ${NAMED_ARG_RUNNERS[*]} " == *" ${RUN_TRAIN_SCRIPT} "* ]]; then
      RUNNER_ARGS="\"TASK=${TASK}\" \"MODEL=${MODEL}\" \"HF_MODEL=${HF_MODEL}\" \"DATA_NAME=${DATA_NAME}\" \"PIPELINE=${PIPELINE}\" ${RUNNER_OPTS}"
    else
      RUNNER_ARGS="\"${TASK}\" \"${MODEL}\" \"${HF_MODEL}\" \"${DATA_NAME}\" \"${SUCCESS_UPDATE_BACKBONE}\" \"${COMPOSE_K}\" \"${ALPHA}\" \"${BASE}\" \"${SFT_DATA_DESC}\" \"pipeline=${PIPELINE}\" ${RUNNER_OPTS}"
    fi
    sed "s|__TASK__|${TASK}|; s|__MODEL__|${MODEL}|; s|__HF_MODEL__|${HF_MODEL}|; s|__GPUS__|${GPUS}|; s|__DATA_NAME__|${DATA_NAME}|; s|__SUCCESS_UPDATE_BACKBONE__|${SUCCESS_UPDATE_BACKBONE}|; s|__COMPOSE_K__|${COMPOSE_K}|; s|__ALPHA__|${ALPHA}|; s|__BASE__|${BASE}|; s|__SFT_DATA_DESC__|${SFT_DATA_DESC}|; s|__RUN_TRAIN_SCRIPT__|${RUN_TRAIN_SCRIPT}|; s|__PIPELINE__|${PIPELINE}|; s|__RUNNER_ARGS__|${RUNNER_ARGS}|" launch_scripts/submit_train_template.yaml \
      | kubectl create -f -
  done
done
