#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
JAXGCRL_DIR="${JAXGCRL_DIR:-/root/remote/JaxGCRL}"
CONDA_ENV="${CONDA_ENV:-scaling-crl}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${ROOT_DIR}/outputs/baseline_validity/jaxgcrl_strict_official_$(date +%Y%m%d_%H%M%S)}"

ENVS=(${ENVS:-arm_push_easy ant_big_maze})
SEEDS=(${SEEDS:-1 2 3})
GPUS=(${GPUS:-3 4 5})

RUN_NOW="${RUN_NOW:-1}"
DETACH="${DETACH:-1}"
ALIGN_FINAL_STEPS="${ALIGN_FINAL_STEPS:-1}"
XLA_MEM_FRACTION="${XLA_MEM_FRACTION:-.90}"
WANDB_MODE="${WANDB_MODE:-offline}"
EXP_PREFIX="${EXP_PREFIX:-strict_official_crl}"

# Ant Big Maze: default to the configuration tied to the public data-rich
# reported result rather than the lightweight repository smoke script.
ANT_PROFILE="${ANT_PROFILE:-paper_data_rich_large}"
ANT_BATCH_FALLBACKS="${ANT_BATCH_FALLBACKS:-256:128:64}"

# Manipulation tasks: official manipulation docs recommend batch 128 and high
# train_step_multiplier; only lower batch on OOM.
ARM_BATCH_FALLBACKS="${ARM_BATCH_FALLBACKS:-128:64:32}"

mkdir -p "${OUTPUT_ROOT}"
MANIFEST="${OUTPUT_ROOT}/manifest.csv"

usage() {
  cat <<EOF
Usage: $0 [launch|dry-run|status]

Environment variables:
  JAXGCRL_DIR=${JAXGCRL_DIR}
  CONDA_ENV=${CONDA_ENV}
  OUTPUT_ROOT=${OUTPUT_ROOT}
  ENVS="${ENVS[*]}"
  SEEDS="${SEEDS[*]}"
  GPUS="${GPUS[*]}"
  ANT_PROFILE=${ANT_PROFILE}
  ALIGN_FINAL_STEPS=${ALIGN_FINAL_STEPS}
  RUN_NOW=${RUN_NOW}
  DETACH=${DETACH}

Profiles:
  ant_big_maze:
    ANT_PROFILE=paper_data_rich_large   300M, 4x1024+LN, L2+InfoNCE
    ANT_PROFILE=paper_benchmark_table2  50M, 2x256, L2+Symmetric InfoNCE
  arm_push_easy:
    Official manipulation doc settings, with all other values left at CRL/run defaults.
EOF
}

csv_header() {
  if [[ ! -f "${MANIFEST}" ]]; then
    printf "run_id,env,seed,gpu,config_source,profile,target_total_env_steps,requested_total_env_steps,expected_final_env_steps,num_evals,num_envs,num_eval_envs,episode_length,unroll_length,batch_size,batch_fallbacks,min_replay_size,max_replay_size,train_step_multiplier,discounting,contrastive_loss_fn,energy_fn,policy_lr,critic_lr,h_dim,n_hidden,use_ln,reported_prefill_env_steps,actual_prefill_env_steps,epoch_train_steps,pid,status,run_dir,command_file\n" > "${MANIFEST}"
  fi
}

set_config_for_env() {
  local env="$1"
  case "${env}" in
    arm_push_easy|arm_push_hard|arm_grasp|arm_binpick_easy|arm_binpick_hard)
      CFG_SOURCE="official_manipulation_environment_descriptions_md"
      CFG_PROFILE="manipulation_doc"
      CFG_TARGET_TOTAL_ENV_STEPS="${ARM_TARGET_TOTAL_ENV_STEPS:-50000000}"
      CFG_NUM_EVALS="${ARM_NUM_EVALS:-200}"
      CFG_NUM_ENVS="${ARM_NUM_ENVS:-256}"
      CFG_NUM_EVAL_ENVS="${ARM_NUM_EVAL_ENVS:-256}"
      CFG_EPISODE_LENGTH="${ARM_EPISODE_LENGTH:-150}"
      CFG_UNROLL_LENGTH="${ARM_UNROLL_LENGTH:-${CFG_EPISODE_LENGTH}}"
      CFG_BATCH_SIZE="${ARM_BATCH_SIZE:-128}"
      CFG_BATCH_FALLBACKS="${ARM_BATCH_FALLBACKS}"
      CFG_MIN_REPLAY_SIZE="${ARM_MIN_REPLAY_SIZE:-100}"
      CFG_MAX_REPLAY_SIZE="${ARM_MAX_REPLAY_SIZE:-10000}"
      CFG_TRAIN_STEP_MULTIPLIER="${ARM_TRAIN_STEP_MULTIPLIER:-64}"
      CFG_DISCOUNTING="${ARM_DISCOUNTING:-0.99}"
      CFG_CONTRASTIVE_LOSS_FN="${ARM_CONTRASTIVE_LOSS_FN:-fwd_infonce}"
      CFG_ENERGY_FN="${ARM_ENERGY_FN:-norm}"
      CFG_POLICY_LR="${ARM_POLICY_LR:-3e-4}"
      CFG_CRITIC_LR="${ARM_CRITIC_LR:-3e-4}"
      CFG_H_DIM="${ARM_H_DIM:-256}"
      CFG_N_HIDDEN="${ARM_N_HIDDEN:-2}"
      CFG_USE_LN="${ARM_USE_LN:-1}"
      ;;
    ant_big_maze)
      CFG_SOURCE="iclr2025_paper_and_official_repo"
      CFG_NUM_EVALS="${ANT_NUM_EVALS:-50}"
      CFG_NUM_ENVS="${ANT_NUM_ENVS:-1024}"
      CFG_NUM_EVAL_ENVS="${ANT_NUM_EVAL_ENVS:-256}"
      CFG_EPISODE_LENGTH="${ANT_EPISODE_LENGTH:-1000}"
      CFG_UNROLL_LENGTH="${ANT_UNROLL_LENGTH:-62}"
      CFG_BATCH_SIZE="${ANT_BATCH_SIZE:-256}"
      CFG_BATCH_FALLBACKS="${ANT_BATCH_FALLBACKS}"
      CFG_MIN_REPLAY_SIZE="${ANT_MIN_REPLAY_SIZE:-1000}"
      CFG_MAX_REPLAY_SIZE="${ANT_MAX_REPLAY_SIZE:-10000}"
      CFG_TRAIN_STEP_MULTIPLIER="${ANT_TRAIN_STEP_MULTIPLIER:-1}"
      CFG_DISCOUNTING="${ANT_DISCOUNTING:-0.99}"
      CFG_POLICY_LR="${ANT_POLICY_LR:-6e-4}"
      CFG_CRITIC_LR="${ANT_CRITIC_LR:-3e-4}"
      if [[ "${ANT_PROFILE}" == "paper_benchmark_table2" ]]; then
        CFG_PROFILE="paper_benchmark_table2"
        CFG_TARGET_TOTAL_ENV_STEPS="${ANT_TARGET_TOTAL_ENV_STEPS:-50000000}"
        CFG_CONTRASTIVE_LOSS_FN="${ANT_CONTRASTIVE_LOSS_FN:-sym_infonce}"
        CFG_ENERGY_FN="${ANT_ENERGY_FN:-l2}"
        CFG_H_DIM="${ANT_H_DIM:-256}"
        CFG_N_HIDDEN="${ANT_N_HIDDEN:-2}"
        CFG_USE_LN="${ANT_USE_LN:-0}"
      elif [[ "${ANT_PROFILE}" == "paper_data_rich_large" ]]; then
        CFG_PROFILE="paper_data_rich_large"
        CFG_TARGET_TOTAL_ENV_STEPS="${ANT_TARGET_TOTAL_ENV_STEPS:-300000000}"
        CFG_CONTRASTIVE_LOSS_FN="${ANT_CONTRASTIVE_LOSS_FN:-fwd_infonce}"
        CFG_ENERGY_FN="${ANT_ENERGY_FN:-l2}"
        CFG_H_DIM="${ANT_H_DIM:-1024}"
        CFG_N_HIDDEN="${ANT_N_HIDDEN:-4}"
        CFG_USE_LN="${ANT_USE_LN:-1}"
      else
        echo "Unknown ANT_PROFILE=${ANT_PROFILE}" >&2
        exit 2
      fi
      ;;
    *)
      echo "No strict official profile is defined for env=${env}" >&2
      exit 2
      ;;
  esac
}

calc_step_alignment() {
  local target="$1" num_envs="$2" unroll_length="$3" min_replay_size="$4" num_evals="$5"
  local actor_step=$((num_envs * unroll_length))
  local reported_prefill=$((min_replay_size * num_envs))
  local prefill_actor_steps=$(((min_replay_size + unroll_length - 1) / unroll_length))
  local actual_prefill=$((prefill_actor_steps * actor_step))
  local epoch_stride=$((num_evals * actor_step))
  local k requested expected_final

  if [[ "${ALIGN_FINAL_STEPS}" == "1" ]]; then
    k=$(((target - actual_prefill + epoch_stride - 1) / epoch_stride))
    if ((k < 1)); then
      k=1
    fi
    requested=$((reported_prefill + k * epoch_stride))
    expected_final=$((actual_prefill + k * epoch_stride))
  else
    k=$(((target - reported_prefill) / epoch_stride))
    if ((k < 1)); then
      k=1
    fi
    requested="${target}"
    expected_final=$((actual_prefill + k * epoch_stride))
  fi

  printf "%s,%s,%s,%s,%s\n" "${requested}" "${expected_final}" "${k}" "${reported_prefill}" "${actual_prefill}"
}

official_workdir() {
  local run_dir="$1"
  mkdir -p "${run_dir}/workdir"
  ln -sfn "${JAXGCRL_DIR}/jaxgcrl/envs" "${run_dir}/workdir/envs"
}

write_command_file() {
  local run_dir="$1" env="$2" seed="$3" gpu="$4" requested_steps="$5" run_id="$6"
  local use_ln_flag=""
  if [[ "${CFG_USE_LN}" == "1" ]]; then
    use_ln_flag="--use-ln"
  fi

  cat > "${run_dir}/command.sh" <<EOF
#!/usr/bin/env bash
set -euo pipefail

RUN_DIR="${run_dir}"
JAXGCRL_DIR="${JAXGCRL_DIR}"
CONDA_ENV="${CONDA_ENV}"
STDOUT_LOG="\${RUN_DIR}/stdout.log"
STDERR_LOG="\${RUN_DIR}/stderr.log"
IFS=':' read -r -a BATCH_FALLBACKS <<< "${CFG_BATCH_FALLBACKS}"

: > "\${STDOUT_LOG}"
: > "\${STDERR_LOG}"
echo \$\$ > "\${RUN_DIR}/pid"
echo "running" > "\${RUN_DIR}/status"
date --iso-8601=seconds > "\${RUN_DIR}/started_at"

attempt=0
for batch_size in "\${BATCH_FALLBACKS[@]}"; do
  attempt=\$((attempt + 1))
  echo "\${batch_size}" > "\${RUN_DIR}/active_batch"
  attempt_stdout="\${RUN_DIR}/stdout.batch\${batch_size}.attempt\${attempt}.log"
  attempt_stderr="\${RUN_DIR}/stderr.batch\${batch_size}.attempt\${attempt}.log"
  echo "attempt=\${attempt} batch_size=\${batch_size}" | tee -a "\${STDERR_LOG}" >&2

  set +e
  (
    source /root/anaconda3/etc/profile.d/conda.sh
    conda activate "\${CONDA_ENV}"
    cd "\${RUN_DIR}/workdir"
    PYTHONPATH="\${JAXGCRL_DIR}" \\
    CUDA_VISIBLE_DEVICES="${gpu}" \\
    MUJOCO_GL=egl \\
    XLA_PYTHON_CLIENT_MEM_FRACTION="${XLA_MEM_FRACTION}" \\
    python "\${JAXGCRL_DIR}/run.py" \\
      --env "${env}" \\
      --total-env-steps "${requested_steps}" \\
      --num-evals "${CFG_NUM_EVALS}" \\
      --num-envs "${CFG_NUM_ENVS}" \\
      --num-eval-envs "${CFG_NUM_EVAL_ENVS}" \\
      --episode-length "${CFG_EPISODE_LENGTH}" \\
      --action-repeat 1 \\
      --seed "${seed}" \\
      --exp-name "${run_id}" \\
      --wandb-mode "${WANDB_MODE}" \\
      --no-log-wandb \\
      --visualization-interval 0 \\
      crl \\
      --batch-size "\${batch_size}" \\
      --policy-lr "${CFG_POLICY_LR}" \\
      --critic-lr "${CFG_CRITIC_LR}" \\
      --discounting "${CFG_DISCOUNTING}" \\
      --unroll-length "${CFG_UNROLL_LENGTH}" \\
      --min-replay-size "${CFG_MIN_REPLAY_SIZE}" \\
      --max-replay-size "${CFG_MAX_REPLAY_SIZE}" \\
      --contrastive-loss-fn "${CFG_CONTRASTIVE_LOSS_FN}" \\
      --energy-fn "${CFG_ENERGY_FN}" \\
      --train-step-multiplier "${CFG_TRAIN_STEP_MULTIPLIER}" \\
      --h-dim "${CFG_H_DIM}" \\
      --n-hidden "${CFG_N_HIDDEN}" \\
      ${use_ln_flag}
  ) > >(tee -a "\${STDOUT_LOG}" > "\${attempt_stdout}") 2> >(tee -a "\${STDERR_LOG}" > "\${attempt_stderr}" >&2)
  code=\$?
  set -e

  if ((code == 0)); then
    echo "\${batch_size}" > "\${RUN_DIR}/completed_batch"
    echo "complete" > "\${RUN_DIR}/status"
    date --iso-8601=seconds > "\${RUN_DIR}/finished_at"
    exit 0
  fi

  if grep -Eiq "RESOURCE_EXHAUSTED|out of memory|OOM|CUDNN_STATUS_ALLOC_FAILED|CUDA_ERROR_OUT_OF_MEMORY" "\${attempt_stderr}"; then
    echo "oom_retry batch_size=\${batch_size} exit_code=\${code}" | tee -a "\${STDERR_LOG}" >&2
    continue
  fi

  echo "failed exit_code=\${code}" | tee -a "\${STDERR_LOG}" >&2
  echo "failed" > "\${RUN_DIR}/status"
  date --iso-8601=seconds > "\${RUN_DIR}/finished_at"
  exit "\${code}"
done

echo "failed_oom_all_batch_fallbacks" | tee -a "\${STDERR_LOG}" >&2
echo "failed_oom_all_batch_fallbacks" > "\${RUN_DIR}/status"
date --iso-8601=seconds > "\${RUN_DIR}/finished_at"
exit 88
EOF
  chmod +x "${run_dir}/command.sh"
}

append_manifest() {
  local run_id="$1" env="$2" seed="$3" gpu="$4" requested_steps="$5" expected_final="$6" epoch_steps="$7" reported_prefill="$8" actual_prefill="$9" pid="${10}" status="${11}" run_dir="${12}"
  printf "%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s\n" \
    "${run_id}" "${env}" "${seed}" "${gpu}" "${CFG_SOURCE}" "${CFG_PROFILE}" \
    "${CFG_TARGET_TOTAL_ENV_STEPS}" "${requested_steps}" "${expected_final}" \
    "${CFG_NUM_EVALS}" "${CFG_NUM_ENVS}" "${CFG_NUM_EVAL_ENVS}" "${CFG_EPISODE_LENGTH}" \
    "${CFG_UNROLL_LENGTH}" "${CFG_BATCH_SIZE}" "${CFG_BATCH_FALLBACKS}" \
    "${CFG_MIN_REPLAY_SIZE}" "${CFG_MAX_REPLAY_SIZE}" "${CFG_TRAIN_STEP_MULTIPLIER}" \
    "${CFG_DISCOUNTING}" "${CFG_CONTRASTIVE_LOSS_FN}" "${CFG_ENERGY_FN}" \
    "${CFG_POLICY_LR}" "${CFG_CRITIC_LR}" "${CFG_H_DIM}" "${CFG_N_HIDDEN}" "${CFG_USE_LN}" \
    "${reported_prefill}" "${actual_prefill}" "${epoch_steps}" "${pid}" "${status}" \
    "${run_dir}" "${run_dir}/command.sh" >> "${MANIFEST}"
}

prepare_runs() {
  csv_header
  : > "${OUTPUT_ROOT}/run_dirs.list"

  local idx=0
  for seed in "${SEEDS[@]}"; do
    for env in "${ENVS[@]}"; do
      set_config_for_env "${env}"
      local alignment requested_steps expected_final epoch_steps reported_prefill actual_prefill
      IFS=, read -r requested_steps expected_final epoch_steps reported_prefill actual_prefill < <(
        calc_step_alignment "${CFG_TARGET_TOTAL_ENV_STEPS}" "${CFG_NUM_ENVS}" "${CFG_UNROLL_LENGTH}" "${CFG_MIN_REPLAY_SIZE}" "${CFG_NUM_EVALS}"
      )
      local gpu="${GPUS[$((idx % ${#GPUS[@]}))]}"
      local run_id="${EXP_PREFIX}_${CFG_PROFILE}_${env}_seed${seed}"
      local run_dir="${OUTPUT_ROOT}/${run_id}"
      mkdir -p "${run_dir}"
      official_workdir "${run_dir}"
      write_command_file "${run_dir}" "${env}" "${seed}" "${gpu}" "${requested_steps}" "${run_id}"
      append_manifest "${run_id}" "${env}" "${seed}" "${gpu}" "${requested_steps}" "${expected_final}" "${epoch_steps}" "${reported_prefill}" "${actual_prefill}" "" "queued" "${run_dir}"
      printf "%s\n" "${run_dir}" >> "${OUTPUT_ROOT}/run_dirs.list"
      echo "Prepared ${run_id} gpu=${gpu} profile=${CFG_PROFILE} target=${CFG_TARGET_TOTAL_ENV_STEPS} requested=${requested_steps} expected_final=${expected_final}"
      idx=$((idx + 1))
    done
  done
}

write_scheduler() {
  local scheduler="${OUTPUT_ROOT}/scheduler.sh"
  cat > "${scheduler}" <<EOF
#!/usr/bin/env bash
set -euo pipefail

OUTPUT_ROOT="${OUTPUT_ROOT}"
GPUS=(${GPUS[*]})
mapfile -t RUN_DIRS < "\${OUTPUT_ROOT}/run_dirs.list"

worker() {
  local worker_idx="\$1"
  local gpu="\$2"
  local total_workers="\${#GPUS[@]}"
  local run_dir
  local i
  for i in "\${!RUN_DIRS[@]}"; do
    if (( i % total_workers != worker_idx )); then
      continue
    fi
    run_dir="\${RUN_DIRS[\${i}]}"
    echo "worker=\${worker_idx} gpu=\${gpu} start \${run_dir}"
    if bash "\${run_dir}/command.sh"; then
      echo "worker=\${worker_idx} gpu=\${gpu} complete \${run_dir}"
    else
      code=\$?
      echo "worker=\${worker_idx} gpu=\${gpu} failed code=\${code} \${run_dir}" >&2
    fi
  done
}

pids=()
for worker_idx in "\${!GPUS[@]}"; do
  gpu="\${GPUS[\${worker_idx}]}"
  worker "\${worker_idx}" "\${gpu}" > "\${OUTPUT_ROOT}/scheduler.worker\${worker_idx}.stdout.log" 2> "\${OUTPUT_ROOT}/scheduler.worker\${worker_idx}.stderr.log" &
  pids+=("\$!")
done

printf "%s\n" "\${pids[@]}" > "\${OUTPUT_ROOT}/scheduler_worker_pids"
status=0
for pid in "\${pids[@]}"; do
  if ! wait "\${pid}"; then
    status=1
  fi
done

date --iso-8601=seconds > "\${OUTPUT_ROOT}/scheduler_finished_at"
exit "\${status}"
EOF
  chmod +x "${scheduler}"
}

launch_suite() {
  prepare_runs
  write_scheduler

  if [[ "${RUN_NOW}" != "1" ]]; then
    echo "Prepared only. Manifest: ${MANIFEST}"
    return
  fi

  if [[ "${DETACH}" == "1" ]]; then
    setsid bash "${OUTPUT_ROOT}/scheduler.sh" > "${OUTPUT_ROOT}/scheduler.stdout.log" 2> "${OUTPUT_ROOT}/scheduler.stderr.log" < /dev/null &
    local pid="$!"
    echo "${pid}" > "${OUTPUT_ROOT}/scheduler_pid"
    echo "Scheduler pid=${pid}"
  else
    bash "${OUTPUT_ROOT}/scheduler.sh" > "${OUTPUT_ROOT}/scheduler.stdout.log" 2> "${OUTPUT_ROOT}/scheduler.stderr.log"
  fi
  echo "Manifest: ${MANIFEST}"
}

show_status() {
  if [[ ! -f "${MANIFEST}" ]]; then
    echo "No manifest at ${MANIFEST}" >&2
    exit 1
  fi
  tail -n +2 "${MANIFEST}" | while IFS=, read -r run_id env seed gpu config_source profile target_total requested_total expected_final num_evals num_envs num_eval_envs episode_length unroll_length batch_size batch_fallbacks min_replay max_replay train_step_multiplier discounting loss_fn energy_fn policy_lr critic_lr h_dim n_hidden use_ln reported_prefill actual_prefill epoch_train_steps pid status run_dir command_file; do
    local live="queued"
    local current_pid=""
    if [[ -f "${run_dir}/pid" ]]; then
      current_pid="$(<"${run_dir}/pid")"
    fi
    if [[ -f "${run_dir}/status" ]]; then
      live="$(<"${run_dir}/status")"
    fi
    if [[ -n "${current_pid}" ]] && [[ -r "/proc/${current_pid}/cmdline" ]] && tr '\0' ' ' < "/proc/${current_pid}/cmdline" | rg -q --fixed-strings "${run_dir}" && [[ "${live}" == "running" ]]; then
      live="running"
    elif [[ "${live}" == "running" ]]; then
      live="interrupted_or_stale"
    elif [[ -f "${run_dir}/stderr.log" ]] && rg -q "total steps:" "${run_dir}/stderr.log"; then
      live="complete"
    elif [[ -f "${run_dir}/stderr.log" ]] && rg -q "Traceback|AssertionError|Exception|ERROR|failed_" "${run_dir}/stderr.log"; then
      live="failed_or_needs_attention"
    fi
    local active_batch completed_batch last_step
    active_batch="$(cat "${run_dir}/active_batch" 2>/dev/null || true)"
    completed_batch="$(cat "${run_dir}/completed_batch" 2>/dev/null || true)"
    last_step="$(rg "step: [0-9]+$|step: [0-9]+," "${run_dir}/stderr.log" 2>/dev/null | tail -1 || true)"
    printf "%s env=%s seed=%s gpu=%s profile=%s status=%s pid=%s batch=%s completed_batch=%s %s\n" \
      "${run_id}" "${env}" "${seed}" "${gpu}" "${profile}" "${live}" "${current_pid}" "${active_batch}" "${completed_batch}" "${last_step}"
  done
}

case "${1:-launch}" in
  launch)
    launch_suite
    ;;
  dry-run)
    RUN_NOW=0 launch_suite
    ;;
  status)
    show_status
    ;;
  help|-h|--help)
    usage
    ;;
  *)
    echo "Unknown command: ${1}" >&2
    usage >&2
    exit 2
    ;;
esac
