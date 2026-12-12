#!/usr/bin/env bash
set -euo pipefail
umask 077
source "$(dirname "$0")/common.sh"
gpu=3
lock_arm confidence_probe
f="$root/diagnostics/F2_R40/adapter"
for panel in development historical; do
    stage="score_$panel"
    set_status "gpu=$gpu"
    if [[ "$panel" == development ]]; then
        x="$dev/dev_inputs.jsonl"
        freeze="$dev/dev_freeze.json"
        y="$ref/r20_f1_dev_20261127/fit_labels.jsonl"
        label="39c9dd6df07beacc6492ae211878c9ba54df04fc3c58652e87cbab29a0809fed"
        split=validation
        cache="$runs/coco_multiround_twenty_20261130/evaluation/predictions/reward_F1"
        extra=()
    else
        x="$ref/freeze_global/inputs.jsonl"
        freeze="$ref/freeze_global/freeze.json"
        y="$ref/freeze_global/labels.jsonl"
        label="05dbe37101e1725e6288dc45674b3226439e8b03c6ce184dd93c629dd0f3f0a6"
        split=test
        cache="$root/diagnostics/historical/R40/caches"
        extra=(--novel-panel "$ref/r20_f0_f1_history_test_20261127/paired_windows.json")
    fi
    "$trainer" evaluate_cache.py --inputs "$x" --freeze "$freeze" --labels "$y" --label-sha "$label" \
       --cache "$cache" --out "$arm/$panel" --split "$split" --adapter "$f" \
       --mask M both C_past C_future "${extra[@]}"
done
stage=complete
