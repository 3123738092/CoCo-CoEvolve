#!/usr/bin/env bash
set -euo pipefail
umask 077
source "$(dirname "$0")/common.sh"
source "$root/common_f.sh"
gpu=3
lock_arm diagnostics
cache20="$ref/r20_f1_dev_20261127/covariates/native_fit"
cache40="$runs/coco_multiround_f2_20261130/fit_cache"
cache_sha=048c658b03073758a2518fdba375264d9a9c8670f6212d4f3a3320124a81a626
stage=F2_from_F1_R20_MC
set_status "gpu=$gpu"
"$trainer" fit_round.py --prepared "$train" --cache "$cache20" --cache-input-sha "$cache_sha" --parent "$f1" --out "$arm/F2_R20"
stage=F2_from_F1_R40_MC
set_status "gpu=$gpu"
"$trainer" fit_round.py --prepared "$train" --cache "$cache40" --cache-input-sha "$cache_sha" --parent "$f1" --out "$arm/F2_R40"
parent=()
for round in 1 2; do
    stage="history_F$round"
    set_status "gpu=$gpu"
    "$trainer" fit_round.py --prepared "$train" --cache "$cache20" --cache-input-sha "$cache_sha" \
       --mode history --out "$arm/F${round}_history" "${parent[@]}"
    parent=(--parent "$arm/F${round}_history/adapter")
done
stage=counterfactual_development_scoring
set_status "gpu=$gpu"
labsha=39c9dd6df07beacc6492ae211878c9ba54df04fc3c58652e87cbab29a0809fed
for r in R20 R40; do
    if [[ "$r" == R20 ]]; then cache="$runs/coco_multiround_matched_readout_20261130/predictions/R20"
    else cache="$runs/coco_multiround_twenty_20261130/evaluation/predictions/reward_F1"; fi
    for f in F2_R20 F2_R40 F2_history F0; do
        extra=()
        masks=(both)
        if [[ "$f" != F0 ]]; then extra+=(--adapter "$arm/$f/adapter"); fi
        if [[ "$f" == F2_R40 || "$f" == F0 ]]; then masks=(both M C history); fi
        if [[ "$f" == F2_history ]]; then masks=(history); fi
        "$trainer" evaluate_cache.py --inputs "$dev/dev_inputs.jsonl" --freeze "$dev/dev_freeze.json" \
           --labels "$ref/r20_f1_dev_20261127/fit_labels.jsonl" --label-sha "$labsha" --cache "$cache" \
           --out "$arm/development/$r/$f" --split validation --mask "${masks[@]}" "${extra[@]}"
    done
done
stage=development_complete
if [[ -f "$root/run_diagnostic_followup.sh" ]]; then
    exec 9>&-
    trap - EXIT
    exec bash "$root/run_diagnostic_followup.sh"
fi
