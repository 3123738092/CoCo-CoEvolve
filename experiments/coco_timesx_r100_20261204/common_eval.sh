historic="$root/imports/coco_timesx_history1010_matched_20261202"
score_split() {
    local folder=$1 panel=$2 r=$3 label=$4 f=$5
    shift 5
    local inputs split prompts frozen labs lab_sha cache panel_lock
    local params=()
    if [[ "$panel" == development ]]; then
        inputs="$dev/dev_inputs.jsonl"
        split=validation
        prompts="$runs/coco_multiround_matched_readout_20261130/prompts"
        frozen="$dev/dev_freeze.json"
        labs="$ref/r20_f1_dev_20261127/fit_labels.jsonl"
        lab_sha=39c9dd6df07beacc6492ae211878c9ba54df04fc3c58652e87cbab29a0809fed
    else
        inputs="$ref/freeze_global/inputs.jsonl"
        split=test
        prompts="$historic/prompts"
        frozen="$ref/freeze_global/freeze.json"
        labs="$ref/freeze_global/labels.jsonl"
        params+=(--novel-panel "$ref/r20_f0_f1_history_test_20261127/paired_windows.json")
        lab_sha=05dbe37101e1725e6288dc45674b3226439e8b03c6ce184dd93c629dd0f3f0a6
    fi
    cache="$folder/$panel/cache"
    mkdir -p "$folder/$panel"
    exec {panel_lock}>"$folder/$panel/evaluation.lock"
    flock "$panel_lock"
    if [[ -n "$f" ]]; then params+=(--adapter "$f"); fi
    if [[ ! -f "$folder/$panel/raw.complete" ]]; then
        sample_set "$folder/$panel/raw" "$r" "$prompts/native.jsonl" "$prompts/empty.jsonl"
        touch "$folder/$panel/raw.complete"
    fi
    for mode in native empty; do
        if [[ ! -f "$folder/$panel/$mode.cache_complete" ]]; then
            "$trainer" "$ref/infer_timesx.py" --inputs "$inputs" --split "$split" --mode "$mode" --batch-size 8 \
              --rollout-cache "$folder/$panel/raw/$mode" --out "$cache/$mode"
            touch "$folder/$panel/$mode.cache_complete"
        fi
    done
    if [[ -z "$label" ]]; then
        exec {panel_lock}>&-
        return
    fi
    "$trainer" evaluate_cache.py --inputs "$inputs" --freeze "$frozen" --labels "$labs" \
      --label-sha "$lab_sha" --cache "$cache" --out "$folder/$panel/$label" --split "$split" \
      --reasoner "$r" "${params[@]}" "$@"
    exec {panel_lock}>&-
}
score_pair() {
    local folder=$1 r=$2 label=$3 f=$4
    local old=$stage
    shift 4
    for panel in development historical; do
        stage="${label}_$(basename "$folder")_$panel"
        set_status "gpu=$gpu"
        score_split "$folder" "$panel" "$r" "$label" "$f" "$@"
    done
    stage=$old
}
