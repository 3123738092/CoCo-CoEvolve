#!/usr/bin/env bash
set -euo pipefail
umask 077
source "$(dirname "$0")/common.sh"
source "$root/common_f.sh"
gpu=1
lock_arm alternating
parent="$root/imports/coco_r60_f2_server27_20261202/reward_F2/checkpoint-000060"
parent_sha=47294cee8d505bf00fb3183abb1dbb8d060dee3ead245584844b9c74df602785
state_sha=5f7938553ec8b04be9360ea4279c39e757d3242552580eca648f5fe942eb0e90
[[ "$(raw_hash "$parent/adapter/adapter_model.safetensors")" == "$parent_sha" ]]
[[ "$(raw_hash "$parent/state.pt")" == "$state_sha" ]]
[[ "$(adapter_hash "$f2")" == 33fa621ed6a9385703b337f5493e42ef9407945c973d5ff17d062c0b8f4f29cc ]]
judge="$f2"
for round in 3 4 5; do
    target=$((round*20))
    folder="$arm/R$target"
    stage="F$round"
    build_train_covariates "$folder" "$parent/adapter"
    set_status "gpu=$gpu"
    fit_f "$arm/F$round" "$folder/train_covariates" "$judge" "$parent/adapter"
    source "$root/common_eval.sh"
    score_pair "$folder" "$parent/adapter" "F$round" "$arm/F$round/adapter"
    judge="$arm/F$round/adapter"
    if (( round < 5 )); then
        next=$((target+20))
        continue_r "$parent" "$next" "$parent_sha" "$state_sha" --judge "$judge" --judge-sha "$(adapter_hash "$judge")"
        printf -v checkpoint_number '%06d' "$next"
        parent="$arm/updates-$next/checkpoint-$checkpoint_number"
        parent_sha=$(raw_hash "$parent/adapter/adapter_model.safetensors")
        state_sha=$(raw_hash "$parent/state.pt")
        score_pair "$arm/R$next" "$parent/adapter" "F$round" "$judge"
    fi
done
stage=complete
