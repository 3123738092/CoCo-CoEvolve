#!/usr/bin/env bash
set -euo pipefail
umask 077
work=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
source "$(dirname "$work")/coco_timesx_r100_20261204/common.sh"
source "$root/common_f.sh"
lane=$1
gpu=$2
case "$lane" in train|development|historical|refit_R20|refit_R40_alt) ;; *) exit 2 ;; esac
arm="$work/independent/$lane"
mkdir -p "$arm"
exec 9>"$arm/job.lock"
flock -n 9
stage=preflight
trap 'set_status "exit:$?"' EXIT
set_status "gpu=$gpu"
for attempt in 1 2; do
    IFS=, read -r name used util < <(nvidia-smi -i "$gpu" --query-gpu=name,memory.used,utilization.gpu --format=csv,noheader,nounits)
    residents=$(nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader)
    if [[ "$name" != *A800* || -n "$residents" ]] || (( used > 512 || util > 5 )); then
        stage=occupied_gpu
        exit 75
    fi
    if (( attempt == 1 )); then sleep 2; fi
done
export CUDA_VISIBLE_DEVICES="$gpu"

archive="$root/diagnostics"
source_fit="$runs/coco_multiround_f2_20261130"
shards="$source_fit/prompts/shards"
seq="$runs/coco_multiround_twenty_20261130/reward_F0/checkpoint-000040/adapter"
dev_prompts="$runs/coco_multiround_matched_readout_20261130/prompts/native.jsonl"
historical_seq="$runs/coco_timesx_r40_feedback_historical_20261208/reward_F0/cache"
fit_inputs="$ref/r20_f1_dev_20261127/fit_inputs.jsonl"
[[ -s "$work/plan.json" && -s "$shards/manifest.json" ]]
[[ "$(raw_hash "$seq/adapter_model.safetensors")" == "$(python3 -c 'import json,sys;print(json.load(open(sys.argv[1]))["seq_weights_sha256"])' "$work/plan.json")" ]]
revision=$(python3 -c 'import json,sys;print(json.load(open(sys.argv[1]))["arms"]["reward_F0"]["sha256"])' "$work/plan.json")
sampler_adapter="$work/reasoner/$revision"
[[ -L "$sampler_adapter" && "$(readlink -f -- "$sampler_adapter")" == "$(readlink -f -- "$seq")" ]]

sample() {
    local destination=$1
    shift
    env -u PYTHONPATH "$sampler" "$ref/vllm_rollouts.py" --base "$base" --adapter "$sampler_adapter" \
        --memory-utilization .40 --inputs "$@" --out "$destination"
}

score() {
    local panel=$1 training=$2 readout=$3 variant=${4:-original}
    local split inputs labels freeze label_sha cache model destination
    case "$training" in
        R20) model="$archive/F2_R20/adapter" ;;
        R40_alt) model="$archive/F2_R40/adapter" ;;
        R40_seq) model="$work/F2_R40_seq/adapter" ;;
    esac
    destination="$work/scores"
    if [[ "$variant" == paired ]]; then
        model="$work/paired_models/$training/adapter"
        destination="$work/paired_scores"
    fi
    if [[ "$panel" == development ]]; then
        split=validation
        inputs="$dev/dev_inputs.jsonl"
        freeze="$dev/dev_freeze.json"
        labels="$ref/r20_f1_dev_20261127/fit_labels.jsonl"
        label_sha=39c9dd6df07beacc6492ae211878c9ba54df04fc3c58652e87cbab29a0809fed
        case "$readout" in
            R20) cache="$runs/coco_multiround_matched_readout_20261130/predictions/R20" ;;
            R40_alt) cache="$runs/coco_multiround_twenty_20261130/evaluation/predictions/reward_F1" ;;
            R40_seq) cache="$work/covariates/development" ;;
        esac
    else
        split=test
        inputs="$ref/freeze_global/inputs.jsonl"
        freeze="$ref/freeze_global/freeze.json"
        labels="$ref/freeze_global/labels.jsonl"
        label_sha=05dbe37101e1725e6288dc45674b3226439e8b03c6ce184dd93c629dd0f3f0a6
        case "$readout" in
            R20) cache="$archive/historical/R20/caches" ;;
            R40_alt) cache="$archive/historical/R40/caches" ;;
            R40_seq) cache="$historical_seq" ;;
        esac
    fi
    local opts=()
    # The archived development sampler recorded the adapter directory name.
    # The matrix audit checks its sealed cache fingerprint against the original table.
    if [[ "$readout" == R40_seq ]]; then opts+=(--reasoner "$seq"); fi
    stage="score_${panel}_${training}_${readout}"
    set_status "gpu=$gpu"
    "$trainer" "$root/evaluate_cache.py" --inputs "$inputs" --freeze "$freeze" --labels "$labels" \
        --label-sha "$label_sha" --cache "$cache" --out "$destination/$panel/$training/$readout" \
        --split "$split" --modes native --mask both --adapter "$model" "${opts[@]}"
}

wait_for() {
    local flag=$1 producer=$2
    while [[ ! -f "$flag" ]]; do
        if [[ -s "$producer/STATUS.tsv" ]] && grep -Eq 'exit:[1-9][0-9]*$' "$producer/STATUS.tsv"; then
            printf 'Producer failed before writing %s\n' "$flag" >&2
            return 1
        fi
        sleep 10
    done
}

case "$lane" in
    development)
        stage=development_seq_rollouts
        set_status "gpu=$gpu"
        if [[ ! -f "$arm/development_raw.complete" ]]; then
            sample "$work/raw/development" "$dev_prompts"
            touch "$arm/development_raw.complete"
        fi
        if [[ ! -f "$arm/development_cache.complete" ]]; then
            "$trainer" "$ref/infer_timesx.py" --inputs "$dev/dev_inputs.jsonl" --split validation --mode native \
                --batch-size 8 --rollout-cache "$work/raw/development/native" --out "$work/covariates/development/native"
            touch "$arm/development_cache.complete"
        fi
        for row in R20 R40_alt; do score development "$row" R40_seq; done
        touch "$arm/column.complete"
        ;;
    historical)
        for row in R20 R40_alt; do score historical "$row" R40_seq; done
        touch "$arm/column.complete"
        ;;
    refit_R20|refit_R40_alt)
        row=${lane#refit_}
        if [[ "$row" == R20 ]]; then
            raw="$ref/r20_f1_dev_20261127/rollouts/native_fit"
        else
            raw="$source_fit/combined_rollouts"
        fi
        cache="$work/covariates/paired/$row"
        stage=paired_train_covariates
        set_status "gpu=$gpu"
        if [[ ! -f "$arm/train_cache.complete" ]]; then
            "$trainer" "$ref/infer_timesx.py" --inputs "$fit_inputs" --split train --mode native \
                --batch-size 32 --rollout-cache "$raw" --out "$cache"
            touch "$arm/train_cache.complete"
        fi
        stage=paired_F2_fit
        set_status "gpu=$gpu"
        mkdir -p "$work/paired_models"
        "$trainer" "$root/fit_round.py" --prepared "$train" --cache "$cache" \
            --cache-input-sha "$(raw_hash "$fit_inputs")" --out "$work/paired_models/$row" --parent "$f1"
        for panel in development historical; do
            for column in R20 R40_seq R40_alt; do score "$panel" "$row" "$column" paired; done
        done
        touch "$arm/row.complete"
        if [[ "$row" == R40_alt ]]; then
            stage=waiting_for_paired_matrix
            set_status cpu
            wait_for "$work/independent/refit_R20/row.complete" "$work/independent/refit_R20"
            wait_for "$work/matrix.json" "$work/independent/train"
            python3 "$work/matrix.py" paired
        fi
        ;;
    train)
        stage=sample_train
        set_status "gpu=$gpu"
        if [[ ! -f "$arm/raw.complete" ]]; then
            sample "$work/raw_single/train" "$shards/part_00.jsonl" "$shards/part_01.jsonl" "$shards/part_02.jsonl"
            touch "$arm/raw.complete"
        fi
        stage=train_covariates
        set_status "gpu=$gpu"
        if [[ ! -f "$arm/train_cache.complete" ]]; then
            "$trainer" "$source_fit/f2_rollout_shards.py" merge "$shards" "$work/raw_single/train" "$work/combined_train" "$seq"
            "$trainer" "$ref/infer_timesx.py" --inputs "$fit_inputs" --split train --mode native \
                --batch-size 32 --rollout-cache "$work/combined_train" --out "$work/covariates/train"
            touch "$arm/train_cache.complete"
        fi
        stage=fit_F2_R40_seq
        set_status "gpu=$gpu"
        "$trainer" "$root/fit_round.py" --prepared "$train" --cache "$work/covariates/train" \
            --cache-input-sha "$(raw_hash "$fit_inputs")" --out "$work/F2_R40_seq" --parent "$f1"
        for panel in development historical; do
            for column in R20 R40_alt; do score "$panel" R40_seq "$column"; done
        done
        stage=waiting_for_seq_development_cache
        set_status "gpu=$gpu"
        wait_for "$work/independent/development/development_cache.complete" "$work/independent/development"
        for panel in development historical; do score "$panel" R40_seq R40_seq; done
        stage=waiting_for_seq_evaluation_column
        set_status "gpu=$gpu"
        for panel in development historical; do
            wait_for "$work/independent/$panel/column.complete" "$work/independent/$panel"
        done
        stage=verify_matrix
        set_status "gpu=$gpu"
        python3 "$work/matrix.py" final
        ;;
esac
stage=complete
