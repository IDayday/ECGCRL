#!/usr/bin/env bash
set -euo pipefail
python -m ecgcrl.train --config configs/base_point.yaml --set train.total_env_steps=10000 --set train.eval_interval=2000 --set train.output_dir=runs/demo_point
python -m ecgcrl.evaluate --run_dir runs/demo_point --episodes 20
