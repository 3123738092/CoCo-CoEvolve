#!/usr/bin/env bash
set -euo pipefail
umask 077
work=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
source "$(dirname "$work")/coco_timesx_r100_20261204/common.sh"
source "$root/common_f.sh"
source "$root/common_eval.sh"
step=$1
gpu=$2
case "$step" in
    60) first_score=2; last_round=3 ;;
    80) first_score=3; last_round=4 ;;
    *) exit 2 ;;
esac
arm="$work/R$step"
mkdir -p "$arm"
exec 9>"$arm/job.lock"
flock -n 9
stage=preflight
trap 'set_status "exit:$?"' EXIT
set_status "gpu=$gpu"
IFS=, read -r used util < <(nvidia-smi -i "$gpu" --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits)
residents=$(nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader,nounits)
if [[ -n "$residents" ]] || (( used > 512 || util > 5 )); then
    stage=occupied_gpu
    exit 75
fi
export CUDA_VISIBLE_DEVICES="$gpu"
printf -v number '%06d' "$step"
reference="$root/fixed_f0/R$step"
r="$root/fixed_f0/updates-$step/checkpoint-$number/adapter"
python3 "$work/verify_midpoints.py" preflight
for split_panel in development historical; do
    dir="$arm/$split_panel"
    mkdir -p "$dir"
    if [[ ! -e "$dir/cache" ]]; then ln -s "$reference/$split_panel/cache" "$dir/cache"; fi
    [[ "$(readlink -f "$dir/cache")" == "$reference/$split_panel/cache" ]]
    touch "$dir/raw.complete" "$dir/native.cache_complete" "$dir/empty.cache_complete"
done
stage=prepare_train_covariates
set_status "gpu=$gpu"
if [[ ! -s "$arm/train_covariates.complete" ]]; then
    build_train_covariates "$arm" "$r"
    printf '%s\n' complete >"$arm/train_covariates.complete"
fi
previous_forecaster=
for ((round_index=1; round_index<=last_round; round_index++)); do
    stage="F$round_index"
    set_status "gpu=$gpu"
    fit_f "$arm/F$round_index" "$arm/train_covariates" "$previous_forecaster" "$r"
    previous_forecaster="$arm/F$round_index/adapter"
    if (( round_index >= first_score )); then
        score_pair "$arm" "$r" "F$round_index" "$previous_forecaster" --modes native empty --mask both
    fi
done
stage=verify_outputs
set_status "gpu=$gpu"
python3 "$work/verify_midpoints.py" "$step"
stage=complete
