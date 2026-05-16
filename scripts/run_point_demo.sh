#!/usr/bin/env bash
set -euo pipefail
python -m ecgcrl.train --config configs/base_point.yaml --set train.method_name=CRL_default --set train.total_env_steps=10000 --set train.eval_interval=2000 --set train.output_dir=runs/demo_point
python -m ecgcrl.evaluate --run_dir runs/demo_point --episodes 20
python scripts/aggregate_results.py --root runs/demo_point --output runs/demo_point/experiment_results.csv --grouped-output runs/demo_point/grouped_results.csv
