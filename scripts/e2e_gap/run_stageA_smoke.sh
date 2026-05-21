#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${ROOT_DIR}"
export PYTHONPATH="${ROOT_DIR}${PYTHONPATH:+:${PYTHONPATH}}"

export WANDB_MODE="${WANDB_MODE:-disabled}"
export WANDB_DISABLED="${WANDB_DISABLED:-true}"
export ECGCRL_ENABLE_XLA_CACHE="${ECGCRL_ENABLE_XLA_CACHE:-1}"
export JAX_COMPILATION_CACHE_DIR="${JAX_COMPILATION_CACHE_DIR:-${ROOT_DIR}/outputs/e2e_gap/jax_cache}"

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
RUN_DISABLED_COMPARISON="${RUN_DISABLED_COMPARISON:-0}"
FAST_NUM_ENVS="${FAST_NUM_ENVS:-16}"
FAST_UNROLL_LENGTH="${FAST_UNROLL_LENGTH:-32}"
FAST_REPLAY_SEQUENCE_LENGTH="${FAST_REPLAY_SEQUENCE_LENGTH:-32}"
FAST_STEPS_PER_CALL="${FAST_STEPS_PER_CALL:-8}"
FAST_NUM_EVAL_ENVS="${FAST_NUM_EVAL_ENVS:-16}"
DIAGNOSTIC_BATCH_SIZE="${DIAGNOSTIC_BATCH_SIZE:-256}"
DIAG_PROBE_BATCH_SIZE="${DIAG_PROBE_BATCH_SIZE:-32}"
DIAG_PROBE_TOP_SCORE_FRACTION="${DIAG_PROBE_TOP_SCORE_FRACTION:-0.25}"
DIAG_INTERVAL="${DIAG_INTERVAL:-10000}"
DIAG_PROBE_INTERVAL="${DIAG_PROBE_INTERVAL:-20000}"
REQUIRE_THROUGHPUT_GATE="${REQUIRE_THROUGHPUT_GATE:-1}"
MIN_ENV_STEPS_PER_SEC_FOR_100K="${MIN_ENV_STEPS_PER_SEC_FOR_100K:-20}"
THROUGHPUT_DECISIONS="${THROUGHPUT_DECISIONS:-reports/e2e_gap/throughput_protocol_bridge_decisions.json}"
BACKEND_READINESS_CSV="${BACKEND_READINESS_CSV:-reports/e2e_gap/backend_readiness_phase16.csv}"
FAST_HOOK_AUDIT_JSON="${FAST_HOOK_AUDIT_JSON:-reports/e2e_gap/fast_diagnostics_hook_audit_phase16.json}"
FAST_HOOK_AUDIT_MD="${FAST_HOOK_AUDIT_MD:-reports/e2e_gap/fast_diagnostics_hook_audit_phase16.md}"

RUN_ID="${STAMP}_${ENV_NAME}_CRL_default_seed${SEED}_stageA_smoke"
RUN_DIR="${OUTPUT_ROOT}/${RUN_ID}"
mkdir -p "${RUN_DIR}"

check_throughput_gate() {
  if [[ "${REQUIRE_THROUGHPUT_GATE}" != "1" || "${STEPS}" -lt 100000 ]]; then
    return 0
  fi
  if [[ ! -f "${BACKEND_READINESS_CSV}" ]]; then
    cat <<EOF
Stage A smoke aborted: backend readiness report is missing.
exact blocker: ${BACKEND_READINESS_CSV} not found
run next:
  bash scripts/e2e_gap/check_backend_readiness.sh
debug command only:
  DEBUG_STEPS=10000 REQUIRE_THROUGHPUT_GATE=0 bash scripts/e2e_gap/run_stageA_smoke.sh
EOF
    exit 2
  fi
  if [[ ! -f "${FAST_HOOK_AUDIT_JSON}" && ! -f "${FAST_HOOK_AUDIT_MD}" ]]; then
    cat <<EOF
Stage A smoke aborted: fast diagnostics hook audit is missing.
exact blocker: ${FAST_HOOK_AUDIT_JSON} or ${FAST_HOOK_AUDIT_MD} not found
run next:
  inspect/update reports/e2e_gap/fast_diagnostics_hook_audit_phase16.md
debug command only:
  DEBUG_STEPS=10000 REQUIRE_THROUGHPUT_GATE=0 bash scripts/e2e_gap/run_stageA_smoke.sh
EOF
    exit 2
  fi
  "${PYTHON_BIN}" - "${BACKEND_READINESS_CSV}" "${FAST_HOOK_AUDIT_JSON}" <<'PY'
import csv
import json
import sys
from pathlib import Path

backend_csv = Path(sys.argv[1])
hook_json = Path(sys.argv[2])
rows = list(csv.DictReader(open(backend_csv, newline="", encoding="utf-8")))
needed = {"arm_push_easy", "ant_big_maze"}
bad = [r for r in rows if r.get("env_name") in needed and r.get("env_creation_ok") != "true"]
if bad:
    print("Stage A smoke aborted: backend readiness gate did not pass.")
    for row in bad:
        print(f"exact blocker: {row.get('env_name')} env_creation_ok={row.get('env_creation_ok')} cause={row.get('failure_traceback_summary')}")
    print("run next:")
    print("  bash scripts/e2e_gap/check_backend_readiness.sh")
    print("debug command only:")
    print("  DEBUG_STEPS=10000 REQUIRE_THROUGHPUT_GATE=0 bash scripts/e2e_gap/run_stageA_smoke.sh")
    raise SystemExit(2)
if hook_json.exists():
    payload = json.load(open(hook_json, encoding="utf-8"))
    if not payload.get("diagnostics_hooks_present", False):
        print("Stage A smoke aborted: fast diagnostics hooks are missing.")
        print("exact blocker: diagnostics_hooks_present=false")
        print("run next:")
        print("  port diagnostics hooks to selected fast path and update fast_diagnostics_hook_audit_phase16.json")
        raise SystemExit(2)
PY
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
  "${PYTHON_BIN}" - "${THROUGHPUT_DECISIONS}" "${MIN_ENV_STEPS_PER_SEC_FOR_100K}" <<'PY'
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
  "${PYTHON_BIN}" - "$env_name" <<'PY'
import sys
from ecgcrl.config import EnvConfig
from ecgcrl.envs import make_env

env_name = sys.argv[1]
threshold = 0.5 if env_name.startswith("ant") else 0.1
episode_length = 1000 if env_name == "ant_big_maze" else 150
cfg = EnvConfig(
    name=env_name,
    backend="auto",
    episode_length=episode_length,
    max_episode_steps=episode_length,
    success_threshold=threshold,
    goal_threshold=threshold,
)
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
  --set "env.parallel_envs=${FAST_NUM_ENVS}"
  --set "env.num_envs=${FAST_NUM_ENVS}"
  --set "train.seed=${SEED}"
  --set "train.total_env_steps=${STEPS}"
  --set "train.eval_interval=20000"
  --set "train.log_interval=10000"
  --set "train.eval_episodes=8"
  --set "train.diagnostic_batch_size=${DIAGNOSTIC_BATCH_SIZE}"
  --set "train.diagnostic_probe_count=0"
  --set "train.fast_mode=true"
  --set "train.fast_unroll_length=${FAST_UNROLL_LENGTH}"
  --set "train.fast_replay_sequence_length=${FAST_REPLAY_SEQUENCE_LENGTH}"
  --set "train.fast_steps_per_call=${FAST_STEPS_PER_CALL}"
  --set "train.fast_num_eval_envs=${FAST_NUM_EVAL_ENVS}"
  --set "train.rollout_flush_interval=0"
)

if [[ "${RUN_DISABLED_COMPARISON}" == "1" ]]; then
  "${PYTHON_BIN}" -m ecgcrl.train \
    "${COMMON_SET[@]}" \
    --set "train.output_dir=${RUN_DIR}/disabled_train"
fi

TOPOLOGY_ARGS=()
if [[ "${ENV_NAME}" == "ant_big_maze" ]]; then
  TOPOLOGY_ARGS=(--diag_topology_enable --diag_topology_candidate_count 64)
fi

"${PYTHON_BIN}" -m ecgcrl.train \
  "${COMMON_SET[@]}" \
  --set "train.output_dir=${RUN_DIR}/enabled_train" \
  --enable_e2e_diagnostics \
  --diag_interval "${DIAG_INTERVAL}" \
  --diag_num_score_bins 10 \
  --diag_support_mode batch_knn \
  --diag_knn_k 5 \
  --diag_probe_enable \
  --diag_probe_interval "${DIAG_PROBE_INTERVAL}" \
  --diag_probe_batch_size "${DIAG_PROBE_BATCH_SIZE}" \
  --diag_probe_horizon "${EPISODE_LENGTH}" \
  --diag_probe_top_score_fraction "${DIAG_PROBE_TOP_SCORE_FRACTION}" \
  --diag_object_metrics_enable \
  --diag_coverage_enable \
  --diag_coverage_knn_k 5 \
  --diag_coverage_eval_goal_sample_size 128 \
  --diag_coverage_replay_goal_sample_size 512 \
  "${TOPOLOGY_ARGS[@]}" \
  --diag_output_dir "${RUN_DIR}/diagnostics"

"${PYTHON_BIN}" scripts/e2e_gap/analyze_stageA.py \
  --root "${OUTPUT_ROOT}" \
  --reports-dir reports/e2e_gap \
  --smoke-run-dir "${RUN_DIR}"
