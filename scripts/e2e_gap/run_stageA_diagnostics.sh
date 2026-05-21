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
OUTPUT_ROOT="${OUTPUT_ROOT:-outputs/e2e_gap/stageA_${STAMP}}"
METHOD_CONFIG="${METHOD_CONFIG:-configs/stage0_baseline_no_anchor.yaml}"
SEEDS="${SEEDS:-0 1 2}"
ARM_STEPS="${ARM_STEPS:-1000000}"
ANT_STEPS="${ANT_STEPS:-1000000}"
ARM_HARD_STEPS="${ARM_HARD_STEPS:-1000000}"
DEBUG_STEPS="${DEBUG_STEPS:-}"
if [[ -n "${DEBUG_STEPS}" ]]; then
  ARM_STEPS="${DEBUG_STEPS}"
  ANT_STEPS="${DEBUG_STEPS}"
  ARM_HARD_STEPS="${DEBUG_STEPS}"
fi
RUN_A3="${RUN_A3:-0}"
FAST_NUM_ENVS="${FAST_NUM_ENVS:-16}"
FAST_UNROLL_LENGTH="${FAST_UNROLL_LENGTH:-32}"
FAST_REPLAY_SEQUENCE_LENGTH="${FAST_REPLAY_SEQUENCE_LENGTH:-32}"
FAST_STEPS_PER_CALL="${FAST_STEPS_PER_CALL:-8}"
FAST_NUM_EVAL_ENVS="${FAST_NUM_EVAL_ENVS:-16}"
DIAGNOSTIC_BATCH_SIZE="${DIAGNOSTIC_BATCH_SIZE:-512}"
DIAG_PROBE_BATCH_SIZE="${DIAG_PROBE_BATCH_SIZE:-64}"
DIAG_PROBE_TOP_SCORE_FRACTION="${DIAG_PROBE_TOP_SCORE_FRACTION:-0.20}"
DIAG_INTERVAL="${DIAG_INTERVAL:-50000}"
DIAG_PROBE_INTERVAL="${DIAG_PROBE_INTERVAL:-100000}"
REQUIRE_THROUGHPUT_GATE="${REQUIRE_THROUGHPUT_GATE:-1}"
MIN_ENV_STEPS_PER_SEC_FOR_100K="${MIN_ENV_STEPS_PER_SEC_FOR_100K:-20}"
THROUGHPUT_DECISIONS="${THROUGHPUT_DECISIONS:-reports/e2e_gap/throughput_protocol_bridge_decisions.json}"
BACKEND_READINESS_CSV="${BACKEND_READINESS_CSV:-reports/e2e_gap/backend_readiness_phase16.csv}"
FAST_HOOK_AUDIT_JSON="${FAST_HOOK_AUDIT_JSON:-reports/e2e_gap/fast_diagnostics_hook_audit_phase16.json}"
FAST_HOOK_AUDIT_MD="${FAST_HOOK_AUDIT_MD:-reports/e2e_gap/fast_diagnostics_hook_audit_phase16.md}"

check_throughput_gate() {
  local max_steps="$1"
  if [[ "${REQUIRE_THROUGHPUT_GATE}" != "1" || "${max_steps}" -lt 100000 ]]; then
    return 0
  fi
  if [[ ! -f "${BACKEND_READINESS_CSV}" ]]; then
    cat <<EOF
Stage A diagnostics aborted: backend readiness report is missing.
exact blocker: ${BACKEND_READINESS_CSV} not found
run next:
  bash scripts/e2e_gap/check_backend_readiness.sh
debug command only:
  DEBUG_STEPS=10000 REQUIRE_THROUGHPUT_GATE=0 bash scripts/e2e_gap/run_stageA_diagnostics.sh
EOF
    exit 2
  fi
  if [[ ! -f "${FAST_HOOK_AUDIT_JSON}" && ! -f "${FAST_HOOK_AUDIT_MD}" ]]; then
    cat <<EOF
Stage A diagnostics aborted: fast diagnostics hook audit is missing.
exact blocker: ${FAST_HOOK_AUDIT_JSON} or ${FAST_HOOK_AUDIT_MD} not found
run next:
  inspect/update reports/e2e_gap/fast_diagnostics_hook_audit_phase16.md
debug command only:
  DEBUG_STEPS=10000 REQUIRE_THROUGHPUT_GATE=0 bash scripts/e2e_gap/run_stageA_diagnostics.sh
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
    print("Stage A diagnostics aborted: backend readiness gate did not pass.")
    for row in bad:
        print(f"exact blocker: {row.get('env_name')} env_creation_ok={row.get('env_creation_ok')} cause={row.get('failure_traceback_summary')}")
    print("run next:")
    print("  bash scripts/e2e_gap/check_backend_readiness.sh")
    print("debug command only:")
    print("  DEBUG_STEPS=10000 REQUIRE_THROUGHPUT_GATE=0 bash scripts/e2e_gap/run_stageA_diagnostics.sh")
    raise SystemExit(2)
if hook_json.exists():
    payload = json.load(open(hook_json, encoding="utf-8"))
    if not payload.get("diagnostics_hooks_present", False):
        print("Stage A diagnostics aborted: fast diagnostics hooks are missing.")
        print("exact blocker: diagnostics_hooks_present=false")
        print("run next:")
        print("  port diagnostics hooks to selected fast path and update fast_diagnostics_hook_audit_phase16.json")
        raise SystemExit(2)
PY
  if [[ ! -f "${THROUGHPUT_DECISIONS}" ]]; then
    cat <<EOF
Stage A diagnostics aborted: throughput gate report is missing.
why aborted: 100k/1M runs require throughput_protocol_bridge_decisions.json.
bottleneck path: standard diagnostics path unknown
run debug manually:
  DEBUG_STEPS=1000 REQUIRE_THROUGHPUT_GATE=0 bash scripts/e2e_gap/run_stageA_diagnostics.sh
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
    print("Stage A diagnostics aborted: throughput gate did not pass.")
    print(f"bottleneck path: arm_push_easy diagnostics speed={payload.get('arm_push_diag_speed')} env_steps/sec")
    print("why aborted: diagnostics path below minimum or gate is HOLD")
    print("run debug manually:")
    print("  DEBUG_STEPS=1000 REQUIRE_THROUGHPUT_GATE=0 bash scripts/e2e_gap/run_stageA_diagnostics.sh")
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

max_requested_steps="${ARM_STEPS}"
if [[ "${ANT_STEPS}" -gt "${max_requested_steps}" ]]; then
  max_requested_steps="${ANT_STEPS}"
fi
if [[ "${RUN_A3}" == "1" && "${ARM_HARD_STEPS}" -gt "${max_requested_steps}" ]]; then
  max_requested_steps="${ARM_HARD_STEPS}"
fi
check_throughput_gate "${max_requested_steps}"

run_one() {
  local env_name="$1"
  local steps="$2"
  local seed="$3"
  local episode_length="$4"
  local success_threshold="$5"
  local run_dir="${OUTPUT_ROOT}/${env_name}/base_diag/seed_${seed}"
  local topology_args=()
  if [[ "${env_name}" == "ant_big_maze" ]]; then
    topology_args=(--diag_topology_enable --diag_topology_candidate_count 64)
  fi
  mkdir -p "${run_dir}"
  "${PYTHON_BIN}" -m ecgcrl.train \
    --config "${METHOD_CONFIG}" \
    --set "env.name=${env_name}" \
    --set "env.backend=auto" \
    --set "env.episode_length=${episode_length}" \
    --set "env.max_episode_steps=${episode_length}" \
    --set "env.success_threshold=${success_threshold}" \
    --set "env.parallel_envs=${FAST_NUM_ENVS}" \
    --set "env.num_envs=${FAST_NUM_ENVS}" \
    --set "train.seed=${seed}" \
    --set "train.method_name=CRL_default_diag" \
    --set "train.total_env_steps=${steps}" \
    --set "train.eval_interval=100000" \
    --set "train.log_interval=50000" \
    --set "train.eval_episodes=20" \
    --set "train.diagnostic_batch_size=${DIAGNOSTIC_BATCH_SIZE}" \
    --set "train.fast_mode=true" \
    --set "train.fast_unroll_length=${FAST_UNROLL_LENGTH}" \
    --set "train.fast_replay_sequence_length=${FAST_REPLAY_SEQUENCE_LENGTH}" \
    --set "train.fast_steps_per_call=${FAST_STEPS_PER_CALL}" \
    --set "train.fast_num_eval_envs=${FAST_NUM_EVAL_ENVS}" \
    --set "train.rollout_flush_interval=0" \
    --set "train.output_dir=${run_dir}/train" \
    --enable_e2e_diagnostics \
    --diag_interval "${DIAG_INTERVAL}" \
    --diag_num_score_bins 10 \
    --diag_support_mode batch_knn \
    --diag_knn_k 5 \
    --diag_probe_enable \
    --diag_probe_interval "${DIAG_PROBE_INTERVAL}" \
    --diag_probe_batch_size "${DIAG_PROBE_BATCH_SIZE}" \
    --diag_probe_horizon "${episode_length}" \
    --diag_probe_top_score_fraction "${DIAG_PROBE_TOP_SCORE_FRACTION}" \
    --diag_object_metrics_enable \
    --diag_coverage_enable \
    --diag_coverage_knn_k 5 \
    --diag_coverage_eval_goal_sample_size 256 \
    --diag_coverage_replay_goal_sample_size 1024 \
    "${topology_args[@]}" \
    --diag_output_dir "${run_dir}/diagnostics"
}

for seed in ${SEEDS}; do
  run_one arm_push_easy "${ARM_STEPS}" "${seed}" 150 0.1
done

env_creation_smoke ant_big_maze
for seed in ${SEEDS}; do
  run_one ant_big_maze "${ANT_STEPS}" "${seed}" 1000 0.5
done

if [[ "${RUN_A3}" == "1" ]]; then
  for seed in ${SEEDS}; do
    run_one arm_push_hard "${ARM_HARD_STEPS}" "${seed}" 150 0.1
  done
fi

"${PYTHON_BIN}" scripts/e2e_gap/analyze_stageA.py \
  --root "${OUTPUT_ROOT}" \
  --reports-dir reports/e2e_gap
