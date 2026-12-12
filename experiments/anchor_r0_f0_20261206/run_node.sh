#!/usr/bin/env bash
set -euo pipefail
umask 077
work=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
parent=$(dirname "$work")/coco_timesx_r100_20261204
source "$parent/common.sh"
source "$parent/common_f.sh"
export PYTHONPATH="$work:$PYTHONPATH"
action=$1
reward=$2
gpu=$3
arm="$work/jobs/$action-$reward"
mkdir -p "$arm"
exec 9>"$arm/job.lock"
flock -n 9
stage=preflight
trap 'set_status "exit:$?"' EXIT
IFS=, read -r used util < <(nvidia-smi -i "$gpu" --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits)
if (( used > 512 || util > 5 )); then
    stage=occupied_gpu
    exit 75
fi
set_status "gpu=$gpu"
export CUDA_VISIBLE_DEVICES="$gpu"
prefix="$work/prefix/$reward"
r0="$work/start/checkpoint-000000"
case "$reward" in group_mc|single_matched) ;; *) exit 2 ;; esac
"$trainer" - "$work/start/r0_receipt.json" "$config" <<'PY'
import json
from pathlib import Path
import sys
from prepare import digest
r0, config = map(Path, sys.argv[1:])
receipt = json.loads(r0.read_text())
anchor = r0.parent / "checkpoint-000000"
assert receipt["step"] == receipt["optimizer_updates"] == receipt["label_reads"] == 0
assert receipt["config_sha256"] == digest(config)
assert receipt["r0_weights_sha256"] == digest(anchor / "adapter/adapter_model.safetensors")
assert receipt["state_sha256"] == digest(anchor / "state.pt")
PY

reasoner_checkpoint() {
    local folder=$1 step=$2 name
    printf -v name '%06d' "$step"
    printf '%s/updates-%s/checkpoint-%s\n' "$folder" "$step" "$name"
}

train_reasoner() {
    local folder=$1 start=$2 target=$3 limit=$4 judge=$5
    local opts=()
    if [[ -n "$judge" ]]; then opts+=(--judge "$judge" --judge-sha "$(adapter_hash "$judge")"); fi
    if [[ "$start" == "$r0" ]]; then opts+=(--shared-first-samples "$work/start/shared_first_samples.json"); fi
    stage="R$limit"
    set_status "gpu=$gpu"
    "$trainer" "$work/continue_r.py" --config "$config" --prepared "$train" --parent "$start" \
        --parent-sha "$(raw_hash "$start/adapter/adapter_model.safetensors")" \
        --optimizer-sha "$(raw_hash "$start/state.pt")" --target "$target" --stop-after "$limit" \
        --out "$folder/updates-$target" --sampler-gpu "$gpu" --sampler-memory .32 --sampler-python "$sampler" \
        --matched-credit "$reward" "${opts[@]}"
}

score_native() {
    local folder=$1 reasoner=$2 adapted=$3 panel=$4
    local input freeze split prompts labels label_sha readout
    if [[ "$panel" == development ]]; then
        input="$dev/dev_inputs.jsonl"
        freeze="$dev/dev_freeze.json"
        split=validation
        prompts="$runs/coco_multiround_matched_readout_20261130/prompts/native.jsonl"
        labels="$ref/r20_f1_dev_20261127/fit_labels.jsonl"
        label_sha=39c9dd6df07beacc6492ae211878c9ba54df04fc3c58652e87cbab29a0809fed
    else
        input="$ref/freeze_global/inputs.jsonl"
        freeze="$ref/freeze_global/freeze.json"
        split=test
        prompts="$parent/imports/coco_timesx_history1010_matched_20261202/prompts/native.jsonl"
        labels="$ref/freeze_global/labels.jsonl"
        label_sha=05dbe37101e1725e6288dc45674b3226439e8b03c6ce184dd93c629dd0f3f0a6
    fi
    local panel_dir="$folder/evaluation/$panel"
    mkdir -p "$panel_dir"
    stage="R100_${panel}_sampling"
    set_status "gpu=$gpu"
    if [[ ! -f "$panel_dir/raw.complete" ]]; then
        sample_set "$panel_dir/raw" "$reasoner" "$prompts"
        touch "$panel_dir/raw.complete"
    fi
    if [[ ! -f "$panel_dir/cache.complete" ]]; then
        "$trainer" "$ref/infer_timesx.py" --inputs "$input" --split "$split" --mode native \
            --batch-size 8 --rollout-cache "$panel_dir/raw/native" --out "$panel_dir/cache/native"
        touch "$panel_dir/cache.complete"
    fi
    stage="R100_${panel}_scoring"
    set_status "gpu=$gpu"
    for readout in F0 F5; do
        local opts=()
        if [[ "$readout" == F5 ]]; then opts+=(--adapter "$adapted"); fi
        "$trainer" "$parent/evaluate_cache.py" --inputs "$input" --freeze "$freeze" --labels "$labels" \
            --label-sha "$label_sha" --cache "$panel_dir/cache" --out "$panel_dir/$readout" --split "$split" \
            --reasoner "$reasoner" --modes native --mask both M "${opts[@]}"
    done
}

score_route() {
    local folder=$1 reasoner=$2 forecaster=$3 panel
    for panel in development historical; do
        score_native "$folder" "$reasoner" "$forecaster" "$panel"
    done
}

case "$action" in
    first)
        train_reasoner "$prefix" "$r0" 20 1 ""
        ;;
    prefix)
        train_reasoner "$prefix" "$r0" 20 20 ""
        ;;
    alternating|sequential)
        out="$work/$action/$reward"
        mkdir -p "$out"
        r100=$(reasoner_checkpoint "$out" 100)
        if [[ -s "$out/F5/fit_receipt.json" && -s "$r100/adapter/adapter_model.safetensors" ]]; then
            python3 "$work/audit.py" training "$action" "$reward"
            score_route "$out" "$r100/adapter" "$out/F5/adapter"
            stage=complete
            exit 0
        fi
        r=$(reasoner_checkpoint "$prefix" 20)
        head=
        for round in 1 2 3 4 5; do
            step=$((round*20))
            if (( round > 1 )); then
                judge=
                if [[ "$action" == alternating ]]; then judge="$head"; fi
                train_reasoner "$out" "$r" "$step" "$step" "$judge"
                r=$(reasoner_checkpoint "$out" "$step")
            fi
            if [[ "$action" == alternating && "$round" == 1 && -s "$out/F1/fit_receipt.json" ]]; then
                "$trainer" - "$work" "$out/F1" "$r/adapter" <<'PY'
from pathlib import Path
import sys
sys.path.insert(0, sys.argv[1])
from audit import adapter_hash, verify_f
print("Verified existing F1:", verify_f(Path(sys.argv[2]), "F0", adapter_hash(Path(sys.argv[3]))))
PY
                head="$out/F1/adapter"
                continue
            fi
            if [[ "$action" == alternating || "$round" == 5 ]]; then
                stage="prepare_M_C_R$step"
                cache_dir="$out/R$step"
                build_train_covariates "$cache_dir" "$r/adapter"
                if [[ "$action" == sequential ]]; then break; fi
                stage="F$round"
                set_status "gpu=$gpu"
                fit_f "$out/F$round" "$cache_dir/train_covariates" "$head" "$r/adapter"
                head="$out/F$round/adapter"
            fi
        done
        if [[ "$action" == sequential ]]; then
            for round in 1 2 3 4 5; do
                stage="F$round"
                set_status "gpu=$gpu"
                fit_f "$out/F$round" "$cache_dir/train_covariates" "$head" "$r/adapter"
                head="$out/F$round/adapter"
            done
        fi
        score_route "$out" "$r/adapter" "$head"
        ;;
    *) exit 2 ;;
esac
stage=complete
