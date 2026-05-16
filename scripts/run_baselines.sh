#!/usr/bin/env bash
set -euo pipefail

OUT_ROOT="${OUT_ROOT:-runs/baselines_point_smoke}"
SEEDS="${SEEDS:-0}"
TOTAL_STEPS="${TOTAL_STEPS:-4000}"
EVAL_INTERVAL="${EVAL_INTERVAL:-1000}"

mkdir -p "${OUT_ROOT}"

for seed in ${SEEDS}; do
  python -m ecgcrl.train \
    --config configs/base_point.yaml \
    --set train.seed="${seed}" \
    --set train.method_name="CRL_default" \
    --set train.total_env_steps="${TOTAL_STEPS}" \
    --set train.eval_interval="${EVAL_INTERVAL}" \
    --set train.output_dir="${OUT_ROOT}/crl_default/seed_${seed}"

  python -m ecgcrl.train \
    --config configs/base_point.yaml \
    --set train.seed="${seed}" \
    --set train.method_name="CRL_strong" \
    --set network.hidden_dims="[1024,1024,1024,1024]" \
    --set train.total_env_steps="${TOTAL_STEPS}" \
    --set train.eval_interval="${EVAL_INTERVAL}" \
    --set train.output_dir="${OUT_ROOT}/crl_strong/seed_${seed}"
done

python scripts/aggregate_results.py --root "${OUT_ROOT}"
python scripts/make_summary_tables.py --input "${OUT_ROOT}/grouped_results.csv" --output-dir "${OUT_ROOT}/tables"

cat <<'EOF'
TODO: SAC+HER, TD3+HER, SAC, TD3, PPO, and GCSL/GCBC baselines are not implemented in this standalone PointReach package.
They should be wired through the intended JaxGCRL integration path instead of being stubbed here.
EOF
