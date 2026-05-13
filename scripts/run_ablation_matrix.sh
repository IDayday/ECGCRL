#!/usr/bin/env bash
set -euo pipefail
CONFIGS=(
  configs/stage0_baseline_no_anchor.yaml
  configs/stage1_evidence_semantics.yaml
  configs/stage2_policy_split_anchor.yaml
  configs/stage3_online_calibration.yaml
  configs/stage4_safe_closure.yaml
)
SEEDS=(0 1 2 3 4)
for cfg in "${CONFIGS[@]}"; do
  name=$(basename "$cfg" .yaml)
  for seed in "${SEEDS[@]}"; do
    python -m ecgcrl.train --config "$cfg" --set train.seed="$seed" --set train.output_dir="runs/${name}/seed_${seed}"
  done
done
