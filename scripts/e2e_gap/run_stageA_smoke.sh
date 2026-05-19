#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${ROOT_DIR}"

export WANDB_MODE="${WANDB_MODE:-disabled}"
export WANDB_DISABLED="${WANDB_DISABLED:-true}"

STAMP="${STAMP:-$(date +%Y%m%d_%H%M%S)}"
OUTPUT_ROOT="${OUTPUT_ROOT:-outputs/e2e_gap}"
STEPS="${STEPS:-100000}"
DEBUG_STEPS="${DEBUG_STEPS:-}"
if [[ -n "${DEBUG_STEPS}" ]]; then
  STEPS="${DEBUG_STEPS}"
fi
SEED="${SEED:-0}"
ENV_NAME="${ENV_NAME:-arm_push_easy}"
if [[ "${ENV_NAME}" == "ant_big_maze" ]]; then
  EPISODE_LENGTH="${EPISODE_LENGTH:-1000}"
  SUCCESS_THRESHOLD="${SUCCESS_THRESHOLD:-0.5}"
else
  EPISODE_LENGTH="${EPISODE_LENGTH:-150}"
  SUCCESS_THRESHOLD="${SUCCESS_THRESHOLD:-0.1}"
fi
METHOD_CONFIG="${METHOD_CONFIG:-configs/stage0_baseline_no_anchor.yaml}"
RUN_DISABLED_COMPARISON="${RUN_DISABLED_COMPARISON:-1}"
REQUIRE_THROUGHPUT_GATE="${REQUIRE_THROUGHPUT_GATE:-1}"
MIN_ENV_STEPS_PER_SEC_FOR_100K="${MIN_ENV_STEPS_PER_SEC_FOR_100K:-20}"
THROUGHPUT_DECISIONS="${THROUGHPUT_DECISIONS:-reports/e2e_gap/throughput_protocol_bridge_decisions.json}"

RUN_ID="${STAMP}_${ENV_NAME}_CRL_default_seed${SEED}_stageA_smoke"
RUN_DIR="${OUTPUT_ROOT}/${RUN_ID}"
mkdir -p "${RUN_DIR}"

check_throughput_gate() {
  if [[ "${REQUIRE_THROUGHPUT_GATE}" != "1" || "${STEPS}" -lt 100000 ]]; then
    return 0
  fi
  if [[ ! -f "${THROUGHPUT_DECISIONS}" ]]; then
    cat <<EOF
Stage A smoke aborted: throughput gate report is missing.
bottleneck path: standard diagnostics path unknown
run debug manually:
  DEBUG_STEPS=1000 REQUIRE_THROUGHPUT_GATE=0 bash scripts/e2e_gap/run_stageA_smoke.sh
or run throughput bridge:
  bash scripts/e2e_gap/benchmark_diagnostics_throughput.sh
EOF
    exit 2
  fi
  python - "${THROUGHPUT_DECISIONS}" "${MIN_ENV_STEPS_PER_SEC_FOR_100K}" <<'PY'
import json
import sys

path, min_speed = sys.argv[1], float(sys.argv[2])
payload = json.load(open(path, "r", encoding="utf-8"))
decision = payload.get("stageA_100k", "HOLD")
try:
    speed = float(payload.get("arm_push_diag_speed", "nan"))
except ValueError:
    speed = float("nan")
if decision != "GO" or not (speed >= min_speed):
    print("Stage A smoke aborted: throughput gate did not pass.")
    print(f"bottleneck path: arm_push_easy diagnostics speed={payload.get('arm_push_diag_speed')} env_steps/sec")
    print("why aborted: diagnostics path below minimum or gate is HOLD")
    print("run debug manually:")
    print("  DEBUG_STEPS=1000 REQUIRE_THROUGHPUT_GATE=0 bash scripts/e2e_gap/run_stageA_smoke.sh")
    raise SystemExit(2)
PY
}

env_creation_smoke() {
  local env_name="$1"
  python - "$env_name" <<'PY'
import sys
from ecgcrl.config import EnvConfig, sync_config_aliases
from ecgcrl.envs import make_env

env_name = sys.argv[1]
threshold = 0.5 if env_name.startswith("ant") else 0.1
episode_length = 1000 if env_name == "ant_big_maze" else 150
cfg = sync_config_aliases(EnvConfig(name=env_name, backend="auto", episode_length=episode_length, success_threshold=threshold))
env = make_env(cfg, seed=0)
env.reset()
print(f"env creation smoke passed: {env_name} backend={getattr(env, 'backend_name', '')}")
PY
}

check_throughput_gate
if [[ "${ENV_NAME}" == "ant_big_maze" ]]; then
  env_creation_smoke "${ENV_NAME}"
fi

COMMON_SET=(
  --config "${METHOD_CONFIG}"
  --set "env.name=${ENV_NAME}"
  --set "env.backend=auto"
  --set "env.episode_length=${EPISODE_LENGTH}"
  --set "env.max_episode_steps=${EPISODE_LENGTH}"
  --set "env.success_threshold=${SUCCESS_THRESHOLD}"
  --set "env.parallel_envs=1"
  --set "env.num_envs=1"
  --set "train.seed=${SEED}"
  --set "train.total_env_steps=${STEPS}"
  --set "train.eval_interval=20000"
  --set "train.log_interval=10000"
  --set "train.eval_episodes=8"
  --set "train.diagnostic_batch_size=256"
  --set "train.diagnostic_probe_count=0"
)

if [[ "${RUN_DISABLED_COMPARISON}" == "1" ]]; then
  python -m ecgcrl.train \
    "${COMMON_SET[@]}" \
    --set "train.output_dir=${RUN_DIR}/disabled_train"
fi

TOPOLOGY_ARGS=()
if [[ "${ENV_NAME}" == "ant_big_maze" ]]; then
  TOPOLOGY_ARGS=(--diag_topology_enable --diag_topology_candidate_count 64)
fi

python -m ecgcrl.train \
  "${COMMON_SET[@]}" \
  --set "train.output_dir=${RUN_DIR}/enabled_train" \
  --enable_e2e_diagnostics \
  --diag_interval 10000 \
  --diag_num_score_bins 10 \
  --diag_support_mode batch_knn \
  --diag_knn_k 5 \
  --diag_probe_enable \
  --diag_probe_interval 20000 \
  --diag_probe_batch_size 32 \
  --diag_probe_horizon "${EPISODE_LENGTH}" \
  --diag_probe_top_score_fraction 0.25 \
  --diag_object_metrics_enable \
  --diag_coverage_enable \
  --diag_coverage_knn_k 5 \
  --diag_coverage_eval_goal_sample_size 128 \
  --diag_coverage_replay_goal_sample_size 512 \
  "${TOPOLOGY_ARGS[@]}" \
  --diag_output_dir "${RUN_DIR}/diagnostics"

python scripts/e2e_gap/analyze_stageA.py \
  --root "${OUTPUT_ROOT}" \
  --reports-dir reports/e2e_gap \
  --smoke-run-dir "${RUN_DIR}"
