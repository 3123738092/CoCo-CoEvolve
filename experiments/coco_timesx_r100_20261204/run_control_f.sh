#!/usr/bin/env bash
set -euo pipefail
umask 077
source "$(dirname "$0")/common.sh"
source "$root/common_f.sh"
source "$root/common_eval.sh"
gpu=2
lock_arm fixed_f0
r="$arm/updates-100/checkpoint-000100/adapter"
stage=control_R100
build_train_covariates "$arm/R100" "$r"
parent=
for round in 1 2 3 4 5; do
    stage="control_F$round"
    set_status "gpu=$gpu"
    fit_f "$arm/F$round" "$arm/R100/train_covariates" "$parent" "$r"
    parent="$arm/F$round/adapter"
done
for step in 60 80 100; do
    printf -v number '%06d' "$step"
    score_pair "$arm/R$step" "$arm/updates-$step/checkpoint-$number/adapter" F0 ""
done
for round in 1 2 3 4 5; do
    score_pair "$arm/R100" "$r" "F$round" "$arm/F$round/adapter"
done
stage=complete
