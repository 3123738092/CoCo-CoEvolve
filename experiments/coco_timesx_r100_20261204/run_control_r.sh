#!/usr/bin/env bash
set -euo pipefail
umask 077
source "$(dirname "$0")/common.sh"
gpu=2
lock_arm fixed_f0
parent="$root/imports/coco_r0_r40_f0_f2_single_a40_20261202/reasoner/checkpoint-000040"
parent_sha=b81180e95545f4073cf341b63a14d9f51778ba4bbf69897ad14d7b1a8d4b2f09
state_sha=959625064427b46fca2bf18112f162555a56a09e19b546187b4f3d59d2b9731d
for target in 60 80 100; do
    continue_r "$parent" "$target" "$parent_sha" "$state_sha"
    printf -v checkpoint_number '%06d' "$target"
    parent="$arm/updates-$target/checkpoint-$checkpoint_number"
    parent_sha=$(raw_hash "$parent/adapter/adapter_model.safetensors")
    state_sha=$(raw_hash "$parent/state.pt")
done
stage=R100_complete
set_status "gpu=$gpu"
exec 9>&-
trap - EXIT
if [[ -f "$root/run_control_f.sh" ]]; then
    exec bash "$root/run_control_f.sh"
fi
