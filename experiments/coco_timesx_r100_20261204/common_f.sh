train_prompts="$runs/coco_multiround_f2_20261130/prompts/native_train.jsonl"
train_cache_sha=$(raw_hash "$train/train_inputs.jsonl")
adapter_hash() {
    CUDA_VISIBLE_DEVICES= "$trainer" -c 'from grpo_online_sampler import adapter_hash; import sys; print(adapter_hash(sys.argv[1]))' "$1"
}
sample_set() {
    local out=$1 r=$2
    shift 2
    local fingerprint
    fingerprint=$(adapter_hash "$r")
    mkdir -p "$out"
    if [[ -e "$out/$fingerprint" ]]; then
        [[ "$(readlink -f "$out/$fingerprint")" == "$(readlink -f "$r")" ]]
    else
        ln -s "$r" "$out/$fingerprint"
    fi
    env -u PYTHONPATH "$sampler" "$ref/vllm_rollouts.py" --base "$base" \
      --adapter "$out/$fingerprint" --memory-utilization .55 --inputs "$@" --out "$out"
}
build_train_covariates() {
    local folder=$1 r=$2
    local stage_old=$stage
    stage=${stage_old}_train_sampling
    set_status "gpu=$gpu"
    if [[ ! -f "$folder/train_raw.complete" ]]; then
        sample_set "$folder/train_raw" "$r" "$train_prompts"
        touch "$folder/train_raw.complete"
    fi
    stage=${stage_old}_train_covariates
    set_status "gpu=$gpu"
    "$trainer" "$ref/infer_timesx.py" --inputs "$train/train_inputs.jsonl" --split train --mode native \
      --batch-size 32 --rollout-cache "$folder/train_raw/native_train" --out "$folder/train_covariates"
    stage=$stage_old
}
fit_f() {
    local dir=$1 cache=$2 parent=$3 r=$4
    local extra=()
    if [[ -n "$parent" ]]; then extra+=(--parent "$parent"); fi
    if [[ -n "$r" ]]; then extra+=(--reasoner "$r"); fi
    "$trainer" fit_round.py --prepared "$train" --cache "$cache" --cache-input-sha "$train_cache_sha" --out "$dir" "${extra[@]}"
}
