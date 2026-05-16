#!/usr/bin/env bash
set -euo pipefail

OUT_ROOT="${OUT_ROOT:-runs/calibration_variants_point_smoke}"
SEEDS="${SEEDS:-0}"
TOTAL_STEPS="${TOTAL_STEPS:-6000}"
EVAL_INTERVAL="${EVAL_INTERVAL:-1000}"

mkdir -p "${OUT_ROOT}"

for seed in ${SEEDS}; do
  python -m ecgcrl.train \
    --config configs/base_point.yaml \
    --set train.seed="${seed}" \
    --set train.method_name="C0_no_calibration" \
    --set calibration.enable_online_calibration=false \
    --set train.total_env_steps="${TOTAL_STEPS}" \
    --set train.eval_interval="${EVAL_INTERVAL}" \
    --set train.output_dir="${OUT_ROOT}/c0_no_calibration/seed_${seed}"

  python -m ecgcrl.train \
    --config configs/base_point.yaml \
    --set train.seed="${seed}" \
    --set train.method_name="C1_logging_only" \
    --set calibration.enable_online_calibration=true \
    --set calibration.calibration_budget_ratio=0.02 \
    --set calibration.calibration_start_step=2000 \
    --set calibration.calibration_interval_steps=1000 \
    --set calibration.calibration_rollout_horizon=32 \
    --set calibration.calibration_loss_weight=0.0 \
    --set train.total_env_steps="${TOTAL_STEPS}" \
    --set train.eval_interval="${EVAL_INTERVAL}" \
    --set train.output_dir="${OUT_ROOT}/c1_logging_only/seed_${seed}"

  python -m ecgcrl.train \
    --config configs/base_point.yaml \
    --set train.seed="${seed}" \
    --set train.method_name="C2_two_percent_calibration" \
    --set calibration.enable_online_calibration=true \
    --set calibration.calibration_budget_ratio=0.02 \
    --set calibration.calibration_start_step=2000 \
    --set calibration.calibration_interval_steps=1000 \
    --set calibration.calibration_rollout_horizon=32 \
    --set calibration.calibration_loss_weight=1.0 \
    --set train.total_env_steps="${TOTAL_STEPS}" \
    --set train.eval_interval="${EVAL_INTERVAL}" \
    --set train.output_dir="${OUT_ROOT}/c2_two_percent_calibration/seed_${seed}"

  python -m ecgcrl.train \
    --config configs/base_point.yaml \
    --set train.seed="${seed}" \
    --set train.method_name="C3_five_percent_calibration" \
    --set calibration.enable_online_calibration=true \
    --set calibration.calibration_budget_ratio=0.05 \
    --set calibration.calibration_start_step=2000 \
    --set calibration.calibration_interval_steps=1000 \
    --set calibration.calibration_rollout_horizon=32 \
    --set calibration.calibration_loss_weight=1.0 \
    --set train.total_env_steps="${TOTAL_STEPS}" \
    --set train.eval_interval="${EVAL_INTERVAL}" \
    --set train.output_dir="${OUT_ROOT}/c3_five_percent_calibration/seed_${seed}"
done

python scripts/aggregate_results.py --root "${OUT_ROOT}"
python scripts/make_summary_tables.py --input "${OUT_ROOT}/grouped_results.csv" --output-dir "${OUT_ROOT}/tables"
