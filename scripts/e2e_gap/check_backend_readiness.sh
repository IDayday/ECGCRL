#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${ROOT_DIR}"
export PYTHONPATH="${ROOT_DIR}${PYTHONPATH:+:${PYTHONPATH}}"

export WANDB_MODE="${WANDB_MODE:-disabled}"
export WANDB_DISABLED="${WANDB_DISABLED:-true}"
export XLA_PYTHON_CLIENT_PREALLOCATE="${XLA_PYTHON_CLIENT_PREALLOCATE:-false}"

if [[ -z "${JAXGCRL_PATH:-}" && -d "/root/remote/JaxGCRL/jaxgcrl/envs" ]]; then
  export JAXGCRL_PATH="/root/remote/JaxGCRL"
fi
if [[ -z "${JAXGCRL_PATH:-}" && -d "${ROOT_DIR}/third_party/scaling_crl_ours/envs" ]]; then
  export JAXGCRL_PATH="${ROOT_DIR}/third_party/scaling_crl_ours"
fi

if [[ -z "${PYTHON_BIN:-}" && -x "/root/anaconda3/envs/scaling-crl/bin/python" ]]; then
  PYTHON_BIN="/root/anaconda3/envs/scaling-crl/bin/python"
fi
PYTHON_BIN="${PYTHON_BIN:-python}"
REPORTS_DIR="${REPORTS_DIR:-reports/e2e_gap}"
BACKEND="${BACKEND:-auto}"
EPISODE_STEPS="${EPISODE_STEPS:-16}"
BACKEND_TIMEOUT_SEC="${BACKEND_TIMEOUT_SEC:-120}"
ENVS="${ENVS:-point_reach arm_push_easy arm_push_hard ant_big_maze ant_u4_maze}"

ARGS=()
for env_name in ${ENVS}; do
  ARGS+=(--env "${env_name}")
done

"${PYTHON_BIN}" scripts/e2e_gap/check_backend_readiness.py \
  "${ARGS[@]}" \
  --backend "${BACKEND}" \
  --episode-steps "${EPISODE_STEPS}" \
  --timeout-sec "${BACKEND_TIMEOUT_SEC}" \
  --reports-dir "${REPORTS_DIR}"
