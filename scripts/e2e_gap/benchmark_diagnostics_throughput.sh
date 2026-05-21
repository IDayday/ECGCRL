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

STAMP="${STAMP:-$(date +%Y%m%d_%H%M%S)}"
OUTPUT_ROOT="${OUTPUT_ROOT:-outputs/e2e_gap/throughput_${STAMP}}"
METHOD_CONFIG="${METHOD_CONFIG:-configs/stage0_baseline_no_anchor.yaml}"
BENCH_STEPS="${BENCH_STEPS:-1000}"
BENCH_NUM_ENVS="${BENCH_NUM_ENVS:-8}"
BENCH_PROBE_HORIZON="${BENCH_PROBE_HORIZON:-64}"
BENCH_TIMEOUT_SEC="${BENCH_TIMEOUT_SEC:-300}"
FAST_UNROLL_LENGTH="${FAST_UNROLL_LENGTH:-32}"
FAST_REPLAY_SEQUENCE_LENGTH="${FAST_REPLAY_SEQUENCE_LENGTH:-32}"
FAST_STEPS_PER_CALL="${FAST_STEPS_PER_CALL:-4}"
SEED="${SEED:-0}"
REPORTS_DIR="${REPORTS_DIR:-reports/e2e_gap}"

mkdir -p "${OUTPUT_ROOT}"

write_status() {
  local path="$1"
  local env_name="$2"
  local bench_path="$3"
  local diagnostics="$4"
  local num_envs="$5"
  local steps="$6"
  local status="$7"
  local notes="$8"
  "${PYTHON_BIN}" - "$path" "$env_name" "$bench_path" "$diagnostics" "$num_envs" "$steps" "$status" "$notes" <<'PY'
import json
import sys
from pathlib import Path

path, env_name, bench_path, diagnostics, num_envs, steps, status, notes = sys.argv[1:]
payload = {
    "env": env_name,
    "path": bench_path,
    "diagnostics": diagnostics.lower() == "true",
    "num_envs": int(num_envs),
    "steps": int(steps),
    "status": status,
    "notes": notes,
    "jaxgcrl_path": __import__("os").environ.get("JAXGCRL_PATH", ""),
    "jaxgcrl_path_exists": bool(__import__("os").environ.get("JAXGCRL_PATH", "")) and Path(__import__("os").environ.get("JAXGCRL_PATH", "")).expanduser().exists(),
}
Path(path).parent.mkdir(parents=True, exist_ok=True)
Path(path).write_text(json.dumps(payload, indent=2), encoding="utf-8")
PY
}

write_marker() {
  local run_dir="$1"
  local env_name="$2"
  local bench_path="$3"
  local diagnostics="$4"
  local num_envs="$5"
  local steps="$6"
  local notes="$7"
  "${PYTHON_BIN}" - "$run_dir/throughput_case.json" "$env_name" "$bench_path" "$diagnostics" "$num_envs" "$steps" "$notes" <<'PY'
import json
import sys
from pathlib import Path

path, env_name, bench_path, diagnostics, num_envs, steps, notes = sys.argv[1:]
payload = {
    "env": env_name,
    "path": bench_path,
    "diagnostics": diagnostics.lower() == "true",
    "num_envs": int(num_envs),
    "steps": int(steps),
    "notes": notes,
    "jaxgcrl_path": __import__("os").environ.get("JAXGCRL_PATH", ""),
    "jaxgcrl_path_exists": bool(__import__("os").environ.get("JAXGCRL_PATH", "")) and Path(__import__("os").environ.get("JAXGCRL_PATH", "")).expanduser().exists(),
}
Path(path).parent.mkdir(parents=True, exist_ok=True)
Path(path).write_text(json.dumps(payload, indent=2), encoding="utf-8")
PY
}

run_train_case() {
  local env_name="$1"
  local bench_path="$2"
  local diagnostics="$3"
  local num_envs="$4"
  local steps="$5"
  local episode_length="$6"
  local success_threshold="$7"
  local fast_mode="${8:-false}"
  local run_dir="${OUTPUT_ROOT}/${env_name}_${bench_path}_diag${diagnostics}_envs${num_envs}_${steps}"
  mkdir -p "${run_dir}"
  write_marker "${run_dir}" "${env_name}" "${bench_path}" "${diagnostics}" "${num_envs}" "${steps}" "benchmark"

  local cmd=(
    "${PYTHON_BIN}" -m ecgcrl.train
    --config "${METHOD_CONFIG}"
    --set "env.name=${env_name}"
    --set "env.backend=auto"
    --set "env.episode_length=${episode_length}"
    --set "env.max_episode_steps=${episode_length}"
    --set "env.success_threshold=${success_threshold}"
    --set "env.parallel_envs=${num_envs}"
    --set "env.num_envs=${num_envs}"
    --set "train.seed=${SEED}"
    --set "train.total_env_steps=${steps}"
    --set "train.eval_interval=${steps}"
    --set "train.log_interval=${steps}"
    --set "train.eval_episodes=2"
    --set "train.start_training_steps=32"
    --set "train.update_after=32"
    --set "train.min_replay_size=32"
    --set "train.batch_size=32"
    --set "train.diagnostic_batch_size=32"
    --set "train.output_dir=${run_dir}"
  )
  if [[ "${fast_mode}" == "true" ]]; then
    cmd+=(
      --set "train.fast_mode=true"
      --set "train.fast_unroll_length=${FAST_UNROLL_LENGTH}"
      --set "train.fast_replay_sequence_length=${FAST_REPLAY_SEQUENCE_LENGTH}"
      --set "train.fast_steps_per_call=${FAST_STEPS_PER_CALL}"
      --set "train.fast_num_eval_envs=4"
      --set "train.rollout_flush_interval=0"
    )
  fi
  if [[ "${diagnostics}" == "true" ]]; then
    cmd+=(
      --enable_e2e_diagnostics
      --diag_interval "${steps}"
      --diag_num_score_bins 10
      --diag_support_mode batch_knn
      --diag_knn_k 5
      --diag_probe_enable
      --diag_probe_interval "${steps}"
      --diag_probe_batch_size 16
      --diag_probe_horizon "${BENCH_PROBE_HORIZON}"
      --diag_probe_top_score_fraction 0.25
      --diag_object_metrics_enable
      --diag_coverage_enable
      --diag_output_dir "${run_dir}/diagnostics"
    )
  fi

  if timeout "${BENCH_TIMEOUT_SEC}" "${cmd[@]}" >"${run_dir}/stdout.log" 2>"${run_dir}/stderr.log"; then
    :
  else
    rc=$?
    if [[ "${rc}" == "124" ]]; then
      write_status "${run_dir}/train_status.json" "${env_name}" "${bench_path}" "${diagnostics}" "${num_envs}" "${steps}" "failed" "timeout_after_${BENCH_TIMEOUT_SEC}s; see ${run_dir}/stderr.log"
    else
      write_status "${run_dir}/train_status.json" "${env_name}" "${bench_path}" "${diagnostics}" "${num_envs}" "${steps}" "failed" "exit_${rc}; see ${run_dir}/stderr.log"
    fi
  fi
}

env_creation_smoke() {
  local env_name="$1"
  local path="${OUTPUT_ROOT}/${env_name}_env_creation_status.json"
  local stdout_path="${OUTPUT_ROOT}/${env_name}_env_creation_stdout.log"
  local stderr_path="${OUTPUT_ROOT}/${env_name}_env_creation_stderr.log"
  if "${PYTHON_BIN}" - "$env_name" >"${stdout_path}" 2>"${stderr_path}" <<'PY'
import sys
from ecgcrl.config import EnvConfig
from ecgcrl.envs import make_env

env_name = sys.argv[1]
cfg = EnvConfig(
    name=env_name,
    backend="auto",
    episode_length=32,
    max_episode_steps=32,
    success_threshold=0.5,
    goal_threshold=0.5,
)
env = make_env(cfg, seed=0)
obs, goal = env.reset()
print({"env": env_name, "obs_dim": env.obs_dim, "goal_dim": env.goal_dim, "action_dim": env.action_dim, "backend": getattr(env, "backend_name", "")})
PY
  then
    write_status "${path}" "${env_name}" "env_creation" "false" "1" "0" "ok" "env creation smoke passed"
  else
    write_status "${path}" "${env_name}" "env_creation" "false" "1" "0" "failed" "env creation smoke failed; see ${stderr_path}"
  fi
}

fast_path_audit() {
  local path="${OUTPUT_ROOT}/fast_path_audit_status.json"
  "${PYTHON_BIN}" - "${path}" <<'PY'
import json
import os
from pathlib import Path

out = Path(__import__("sys").argv[1])
repo = Path.cwd()
fast_file = repo / "ecgcrl" / "fast_jaxgcrl.py"
jaxgcrl_root = os.environ.get("JAXGCRL_PATH") or str(repo.parent / "JaxGCRL")
text = fast_file.read_text(encoding="utf-8") if fast_file.exists() else ""
payload = {
    "env": "audit",
    "path": "fast_jaxgcrl",
    "diagnostics": False,
    "num_envs": 0,
    "steps": 0,
    "status": "ok" if fast_file.exists() and "score_action_proxy_gap" in text else ("diagnostics_missing" if fast_file.exists() else "missing"),
    "notes": f"fast_file={fast_file.exists()}; diagnostics_hooks={'score_action_proxy_gap' in text}; upstream_jaxgcrl={Path(jaxgcrl_root).exists()}",
    "diagnostics_hooks_present": "score_action_proxy_gap" in text,
    "jaxgcrl_path": os.environ.get("JAXGCRL_PATH", ""),
    "jaxgcrl_path_exists": bool(os.environ.get("JAXGCRL_PATH", "")) and Path(os.environ.get("JAXGCRL_PATH", "")).expanduser().exists(),
}
out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
PY
}

upstream_jaxgcrl_audit() {
  local path="${OUTPUT_ROOT}/upstream_jaxgcrl_audit_status.json"
  "${PYTHON_BIN}" - "${path}" <<'PY'
import json
import os
from pathlib import Path
import sys

out = Path(sys.argv[1])
repo = Path.cwd()
candidates = [
    Path(os.environ["JAXGCRL_PATH"]) if os.environ.get("JAXGCRL_PATH") else None,
    repo.parent / "JaxGCRL",
    repo / "third_party" / "scaling_crl_ours",
]
candidates = [p for p in candidates if p is not None]
existing = next((p for p in candidates if p.exists()), None)
notes = "searched=" + ",".join(str(p) for p in candidates)
text = ""
if existing is not None:
    py_files = list(existing.rglob("*.py"))[:200]
    text = "\n".join(p.read_text(encoding="utf-8", errors="ignore")[:20000] for p in py_files)
    notes = f"path={existing}; diagnostics_hooks={'enable_e2e_diagnostics' in text or 'run_high_score_probe_evaluator' in text}"
payload = {
    "env": "audit",
    "path": "upstream_jaxgcrl_strong_fast",
    "diagnostics": False,
    "num_envs": 0,
    "steps": 0,
    "status": "ok" if existing is not None and ("enable_e2e_diagnostics" in text or "run_high_score_probe_evaluator" in text) else ("diagnostics_missing" if existing is not None else "missing"),
    "notes": notes,
    "diagnostics_hooks_present": bool(existing is not None and ("enable_e2e_diagnostics" in text or "run_high_score_probe_evaluator" in text)),
    "jaxgcrl_path": os.environ.get("JAXGCRL_PATH", ""),
    "jaxgcrl_path_exists": bool(os.environ.get("JAXGCRL_PATH", "")) and Path(os.environ.get("JAXGCRL_PATH", "")).expanduser().exists(),
}
out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
PY
}

run_train_case point_reach standard false 1 "${BENCH_STEPS}" 64 0.08 false
run_train_case point_reach standard true 1 "${BENCH_STEPS}" 64 0.08 false
run_train_case arm_push_easy fast_jaxgcrl false 1 "${BENCH_STEPS}" 150 0.1 true
run_train_case arm_push_easy fast_jaxgcrl true 1 "${BENCH_STEPS}" 150 0.1 true
run_train_case arm_push_easy fast_jaxgcrl_vectorized true "${BENCH_NUM_ENVS}" "${BENCH_STEPS}" 150 0.1 true
env_creation_smoke ant_big_maze
run_train_case ant_big_maze fast_jaxgcrl false 1 "${BENCH_STEPS}" 1000 0.5 true
run_train_case ant_big_maze fast_jaxgcrl true 1 "${BENCH_STEPS}" 1000 0.5 true
fast_path_audit
upstream_jaxgcrl_audit

"${PYTHON_BIN}" scripts/e2e_gap/analyze_throughput.py --root "${OUTPUT_ROOT}" --reports-dir "${REPORTS_DIR}"
