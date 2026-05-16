#!/usr/bin/env bash
set -euo pipefail

OUT_ROOT="${OUT_ROOT:-runs/anchor_variants_point_smoke}"
SEEDS="${SEEDS:-0}"
TOTAL_STEPS="${TOTAL_STEPS:-4000}"
EVAL_INTERVAL="${EVAL_INTERVAL:-1000}"

mkdir -p "${OUT_ROOT}"

for seed in ${SEEDS}; do
  python -m ecgcrl.train \
    --config configs/base_point.yaml \
    --set train.seed="${seed}" \
    --set train.method_name="G0_no_anchor" \
    --set algo.action_anchor_weight=0.0 \
    --set algo.action_anchor_mode=none \
    --set algo.score_gap_penalty_weight=0.0 \
    --set train.total_env_steps="${TOTAL_STEPS}" \
    --set train.eval_interval="${EVAL_INTERVAL}" \
    --set train.output_dir="${OUT_ROOT}/g0_no_anchor/seed_${seed}"

  python -m ecgcrl.train \
    --config configs/base_point.yaml \
    --set train.seed="${seed}" \
    --set train.method_name="G1_constant_anchor" \
    --set algo.action_anchor_weight=1.0 \
    --set algo.action_anchor_mode=constant \
    --set algo.score_gap_penalty_weight=0.0 \
    --set train.total_env_steps="${TOTAL_STEPS}" \
    --set train.eval_interval="${EVAL_INTERVAL}" \
    --set train.output_dir="${OUT_ROOT}/g1_constant_anchor/seed_${seed}"

  python -m ecgcrl.train \
    --config configs/base_point.yaml \
    --set train.seed="${seed}" \
    --set train.method_name="G2_evidence_weighted_anchor" \
    --set algo.action_anchor_weight=1.0 \
    --set algo.action_anchor_mode=evidence_weighted \
    --set algo.score_gap_penalty_weight=0.0 \
    --set train.total_env_steps="${TOTAL_STEPS}" \
    --set train.eval_interval="${EVAL_INTERVAL}" \
    --set train.output_dir="${OUT_ROOT}/g2_evidence_weighted_anchor/seed_${seed}"

  python -m ecgcrl.train \
    --config configs/base_point.yaml \
    --set train.seed="${seed}" \
    --set train.method_name="G3_anchor_plus_gap_penalty" \
    --set algo.action_anchor_weight=1.0 \
    --set algo.action_anchor_mode=evidence_weighted \
    --set algo.score_gap_penalty_weight=0.25 \
    --set train.total_env_steps="${TOTAL_STEPS}" \
    --set train.eval_interval="${EVAL_INTERVAL}" \
    --set train.output_dir="${OUT_ROOT}/g3_anchor_plus_gap_penalty/seed_${seed}"
done

python scripts/aggregate_results.py --root "${OUT_ROOT}"
python scripts/make_summary_tables.py --input "${OUT_ROOT}/grouped_results.csv" --output-dir "${OUT_ROOT}/tables"
