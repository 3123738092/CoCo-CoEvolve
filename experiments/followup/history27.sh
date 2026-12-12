#!/usr/bin/env bash
gpu=${1:?}
out=history
source "$(dirname "$0")/common27.sh"
parent=()
for i in 1 2 3 4 5; do
 stage=history_F$i
 idle
 "$trainer" "$fit" --prepared "$train" --cache "$late/fixed/training_cache" --cache-input-sha "$train_sha" --out "$out/F$i" --mode history "${parent[@]}"
 parent=(--parent "$out/F$i/adapter")
done
for panel in development historical; do
 panel_config "$panel"
 for i in 5 2 1 3 4; do
  stage=${panel}_F$i
  idle
  "$trainer" "$code/evaluate_cache.py" --inputs "$input" --freeze "$freeze" --labels "$labels" --label-sha "$label_sha" --split "$split" --cache "$late/fixed/$panel/cache" --out "$out/$panel/F$i" --adapter "$out/F$i/adapter" --modes native --mask history
 done
done
stage=complete
