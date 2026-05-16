#!/usr/bin/env bash
set -euo pipefail

OUT_ROOT="${OUT_ROOT:-runs/evidence_variants_point_smoke}"
SEEDS="${SEEDS:-0}"
TOTAL_STEPS="${TOTAL_STEPS:-4000}"
EVAL_INTERVAL="${EVAL_INTERVAL:-1000}"

mkdir -p "${OUT_ROOT}"

for seed in ${SEEDS}; do
  python -m ecgcrl.train \
    --config configs/base_point.yaml \
    --set train.seed="${seed}" \
    --set train.method_name="E0_original_crl" \
    --set algo.evidence_lower_bound_loss=false \
    --set algo.future_positive_weighting=none \
    --set algo.weak_negative_weight=0.0 \
    --set algo.policy_uses_evidence_score=true \
    --set algo.policy_uses_policy_score=false \
    --set algo.use_policy_score_head=false \
    --set train.total_env_steps="${TOTAL_STEPS}" \
    --set train.eval_interval="${EVAL_INTERVAL}" \
    --set train.output_dir="${OUT_ROOT}/e0_original/seed_${seed}"

  python -m ecgcrl.train \
    --config configs/base_point.yaml \
    --set train.seed="${seed}" \
    --set train.method_name="E1_future_weighted" \
    --set algo.future_positive_weighting=gamma_h \
    --set train.total_env_steps="${TOTAL_STEPS}" \
    --set train.eval_interval="${EVAL_INTERVAL}" \
    --set train.output_dir="${OUT_ROOT}/e1_future_weighted/seed_${seed}"

  python -m ecgcrl.train \
    --config configs/base_point.yaml \
    --set train.seed="${seed}" \
    --set train.method_name="E2_lower_bound" \
    --set algo.evidence_lower_bound_loss=true \
    --set algo.future_positive_weighting=none \
    --set algo.weak_negative_weight=0.0 \
    --set train.total_env_steps="${TOTAL_STEPS}" \
    --set train.eval_interval="${EVAL_INTERVAL}" \
    --set train.output_dir="${OUT_ROOT}/e2_lower_bound/seed_${seed}"

  python -m ecgcrl.train \
    --config configs/base_point.yaml \
    --set train.seed="${seed}" \
    --set train.method_name="E3_weak_negatives" \
    --set algo.evidence_lower_bound_loss=false \
    --set algo.future_positive_weighting=none \
    --set algo.weak_negative_weight=0.10 \
    --set train.total_env_steps="${TOTAL_STEPS}" \
    --set train.eval_interval="${EVAL_INTERVAL}" \
    --set train.output_dir="${OUT_ROOT}/e3_weak_negatives/seed_${seed}"

  python -m ecgcrl.train \
    --config configs/base_point.yaml \
    --set train.seed="${seed}" \
    --set train.method_name="E4_lower_bound_plus_weak_negatives" \
    --set algo.evidence_lower_bound_loss=true \
    --set algo.future_positive_weighting=gamma_h \
    --set algo.weak_negative_weight=0.10 \
    --set train.total_env_steps="${TOTAL_STEPS}" \
    --set train.eval_interval="${EVAL_INTERVAL}" \
    --set train.output_dir="${OUT_ROOT}/e4_lower_bound_plus_weak_negatives/seed_${seed}"
done

python scripts/aggregate_results.py --root "${OUT_ROOT}"
python scripts/make_summary_tables.py --input "${OUT_ROOT}/grouped_results.csv" --output-dir "${OUT_ROOT}/tables"
