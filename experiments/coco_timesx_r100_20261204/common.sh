root=/path/to/research/kairos/runs/coco_timesx_r100_20261204
cd "$root"
runs=/path/to/research/kairos/runs
ref="$runs/coco_timesx_20261127"
train="$runs/coco_multiround_ten_20261130/prepared"
dev="$runs/coco_multiround_matched_readout_20261130/prepared"
config="$ref/grpo_online_36_20261127_095200/reasoner/config.json"
f1="$ref/r20_f1_dev_20261127/forecaster/adapter"
f2="$runs/coco_multiround_f2_20261130/fitted/adapter"
trainer=/path/to/research/venvs/paper-repro/bin/python
sampler=/path/to/research/venvs/kairos-rl/bin/python
export HF_HOME="$ref/hf" HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export PYTHONPATH="$root:$runs/coco_multiround_f2_20261130:$ref/deps313:$ref/vendor/src:$ref"
export OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false VLLM_USE_FLASHINFER_SAMPLER=0 CUDA_DEVICE_ORDER=PCI_BUS_ID
export PYTORCH_ALLOC_CONF=expandable_segments:True
base="$HF_HOME/hub/models--Qwen--Qwen3-4B-Instruct-2507/snapshots/cdbee75f17c01a7cc42f958dc650907174af0554"
raw_hash() {
    sha256sum "$1" | cut -d ' ' -f1
}
set_status() {
    printf '%s\t%s\t%s\t%s\n' "$(date -Is)" "$$" "$stage" "$1" > "$arm/STATUS.tmp"
    mv "$arm/STATUS.tmp" "$arm/STATUS.tsv"
}
lock_arm() {
    arm="$root/$1"
    mkdir -p "$arm"
    exec 9>"$arm/job.lock"
    flock -n 9
    stage=preflight
    trap 'set_status "exit:$?"' EXIT
    set_status running
    local used util idle=0
    while (( idle < 2 )); do
        IFS=, read -r used util < <(nvidia-smi -i "$gpu" --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits)
        if [[ "$used" =~ ^[[:space:]]*[0-9]+$ && "$util" =~ ^[[:space:]]*[0-9]+$ ]] && (( used <= 512 && util <= 5 )); then
            idle=$((idle+1))
            if (( idle < 2 )); then sleep 2; fi
        else
            idle=0
            stage=waiting_for_idle_gpu
            set_status "gpu=$gpu memory=$used util=$util"
            sleep 15
        fi
    done
    stage=preflight
    set_status "gpu=$gpu"
    export CUDA_VISIBLE_DEVICES="$gpu"
}
continue_r() {
    local parent=$1 target=$2 parent_sha=$3 state_sha=$4
    shift 4
    local dest="$arm/updates-$target"
    stage="R$target"
    set_status "gpu=$gpu"
    "$trainer" continue_r.py --config "$config" --prepared "$train" --parent "$parent" \
       --parent-sha "$parent_sha" --optimizer-sha "$state_sha" --target "$target" --out "$dest" \
       --sampler-gpu "$gpu" --sampler-memory .32 --sampler-python "$sampler" "$@"
}
