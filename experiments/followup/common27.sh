set -euo pipefail
umask 077
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
work=$PWD
runs=$(dirname "$work")
late=$runs/coco_timesx_switch_at_plateau_20261206
prior=$runs/coco_timesx_test_completion_20261206
previous=$runs/coco_r60_f2_server27_20261202
historic=$runs/coco_timesx_history1010_matched_20261202
nas=/path/to/shared/kairos/runs/coco_r60_f3_20261130/transfer/coco_timesx_20261127
ref=$historic/source80/coco_timesx_20261127
dev=$prior/assets/from80/coco_multiround_matched_readout_20261130
train=$late/assets/coco_multiround_ten_20261130/prepared
fit=$late/assets/coco_timesx_r100_20261204/fit_round.py
code=$prior/code
trainer=/path/to/research/venvs/kairos-sft-rollout/bin/python
sampler=/path/to/research/venvs/vllm/bin/python
export HF_HOME="$previous/hf" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONPATH="$late/code:$code:$previous:$previous/private_deps:$nas/deps313:$nas/vendor/src:$nas"
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$gpu" OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false VLLM_USE_FLASHINFER_SAMPLER=0
train_sha=11b9ad0bc5344eba700c89d69e3598eba4efbc162737b2b8fefc4515c7ea0916
digest() { sha256sum "$1" | cut -d' ' -f1; }
adapter_hash() {
 { printf adapter_config.json; cat "$1/adapter_config.json"; printf adapter_model.safetensors; cat "$1/adapter_model.safetensors"; } | sha256sum | cut -d' ' -f1
}
mkdir -p "$out"
exec 9>"$out/job.lock"
flock -n 9
stage=preflight
status() {
 printf '%s\t%s\t%s\t%s\tgpu=%s\n' "$(date -Is)" "$$" "$stage" "$1" "$gpu" > "$out/STATUS.tmp"
 mv "$out/STATUS.tmp" "$out/STATUS.tsv"
}
trap 'status "exit:$?"' EXIT
status running
[[ "$(digest "$fit")" == c71132e4db939accb0f62688b4d9a8bf10254f41e32f63c4db5ee8d8b49fa16f ]]
[[ "$(digest "$train/train_inputs.jsonl")" == "$train_sha" ]]
[[ "$(digest "$train/train_labels.jsonl")" == 3f4958293642b3643d18e716ad499855ea6bb3641945c664ef25d863bea9df34 ]]
idle() {
 local count=0 used util holders
 while ((count<2)); do
  IFS=, read -r used util < <(nvidia-smi -i "$gpu" --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits)
  holders=$(nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader)
  if [[ -z "$holders" ]] && ((used<=512 && util<=5)); then count=$((count+1)); if (( count<2 )); then sleep 2; fi
  else count=0; status waiting_for_idle_gpu; sleep 15; fi
 done
 status running
}
panel_config() {
 if [[ "$1" == development ]]; then
  split=validation; input=$dev/prepared/dev_inputs.jsonl; freeze=$dev/prepared/dev_freeze.json
  labels=$prior/assets/from80/coco_timesx_20261127/r20_f1_dev_20261127/fit_labels.jsonl
  label_sha=39c9dd6df07beacc6492ae211878c9ba54df04fc3c58652e87cbab29a0809fed
 else
  split=test; input=$ref/freeze_global/inputs.jsonl; freeze=$ref/freeze_global/freeze.json
  labels=$ref/freeze_global/labels.jsonl; label_sha=05dbe37101e1725e6288dc45674b3226439e8b03c6ce184dd93c629dd0f3f0a6
 fi
}
