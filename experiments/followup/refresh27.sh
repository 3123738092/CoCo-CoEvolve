#!/usr/bin/env bash
gpu=${1:?}
out=refresh
source "$(dirname "$0")/common27.sh"
prompts=$late/assets/coco_multiround_f2_20261130/prompts/native_train.jsonl
sample_code=$runs/coco_timesx_r160_transfer_20261205/assets/coco_timesx_20261127/vllm_rollouts.py
base=$HF_HOME/hub/models--Qwen--Qwen3-4B-Instruct-2507/snapshots/cdbee75f17c01a7cc42f958dc650907174af0554
[[ "$(digest "$prompts")" == d7d3c93fc0935095a023a38ca71adb4d1e89772c512a1be11a2afcddbaf79335 ]]
[[ "$(digest "$sample_code")" == fd5d95e59f8ea938d157ebc412330132289a61ecb10ff9888f0d16091b12371f ]]
[[ "$(digest "$code/infer_timesx.py")" == 77bf77fb91c4ade0fcd09b0cae1ed0fc4c1a109c6005437ce774c56ab5c1ac59 ]]
parent=$work/inputs/F1/adapter
[[ "$(adapter_hash "$parent")" == 2ef8c988d9d3cc72f3d32d85507fe416575f62656989363a3b5255ca5e163f37 ]]
previous_sha=913c546062b4f018977bda975913ed72fc35ca62bcd275cd94932a898bb327b4
for t in 40 60 80; do
 i=$((t/20))
 dir=$work/inputs/R$t
 printf -v step %06d "$t"
 r=$dir/checkpoint-$step/adapter
 stage=R${t}_check
 status running
 [[ -e "$dir/READY" ]]
 python3 - "$dir" "$t" "$previous_sha" <<'PY'
import json,sys,hashlib,pathlib
d=pathlib.Path(sys.argv[1]); t=int(sys.argv[2])
b=json.loads((d/'branch.json').read_text())
s=json.loads((d/f'step-{t:06d}.json').read_text())
assert b['reward']=='single_matched' and b['judge']=='F0' and b['target_step']==t and b['parent_weights_sha256']==sys.argv[3]
assert s['step']==t and s['judge']=='F0' and s['adapter_sha256']==hashlib.sha256((d/f'checkpoint-{t:06d}/adapter/adapter_model.safetensors').read_bytes()).hexdigest()
PY
 previous_sha=$(digest "$r/adapter_model.safetensors")
 fp=$(adapter_hash "$r")
 dest=$work/$out/R$t
 mkdir -p "$dest/raw"
 if [[ ! -L "$dest/raw/$fp" ]]; then ln -s "$r" "$dest/raw/$fp"; fi
 [[ "$(readlink -f "$dest/raw/$fp")" == "$r" ]]
 if [[ ! -f "$dest/raw.complete" ]]; then
  stage=R${t}_sampling
  idle
  env -u PYTHONPATH "$sampler" "$sample_code" --base "$base" --adapter "$dest/raw/$fp" --memory-utilization .75 --inputs "$prompts" --out "$dest/raw"
  python3 - "$dest/raw/native_train" "$prompts" "$fp" <<'PY'
import hashlib,sys,json,pathlib
d=pathlib.Path(sys.argv[1]); rows=[json.loads(x) for x in open(sys.argv[2])]
assert len(rows)==5110 and json.loads((d/'config.json').read_text())['adapter_revision']==sys.argv[3]
for rec in rows:
 x=json.loads((d/(hashlib.sha256(rec['id'].encode()).hexdigest()+'.json')).read_text())
 assert len(x.pop('responses'))==5 and x==rec
PY
  touch "$dest/raw.complete"
 fi
 if [[ ! -f "$dest/cache.complete" ]]; then
  stage=R${t}_covariates
  idle
  "$trainer" "$code/infer_timesx.py" --inputs "$train/train_inputs.jsonl" --split train --mode native --batch-size 32 --rollout-cache "$dest/raw/native_train" --out "$dest/cache"
  touch "$dest/cache.complete"
 fi
 stage=F$i
 idle
 "$trainer" "$fit" --prepared "$train" --cache "$dest/cache" --cache-input-sha "$train_sha" --parent "$parent" --reasoner "$r" --out "$out/F$i"
 parent=$work/$out/F$i/adapter
done
stage=F4_ready_for_shared_R100
