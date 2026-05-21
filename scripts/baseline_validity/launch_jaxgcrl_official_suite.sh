#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
JAXGCRL_DIR="${JAXGCRL_DIR:-/root/remote/JaxGCRL}"
CONDA_ENV="${CONDA_ENV:-scaling-crl}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${ROOT_DIR}/outputs/baseline_validity/jaxgcrl_official_10m_$(date +%Y%m%d_%H%M%S)}"

ENVS=(${ENVS:-arm_push_easy ant_big_maze})
SEEDS=(${SEEDS:-0 1 2})
GPUS=(${GPUS:-0 1 2 3 4 5})

BASE_TOTAL_ENV_STEPS="${BASE_TOTAL_ENV_STEPS:-10000000}"
NUM_EVALS="${NUM_EVALS:-50}"
NUM_ENVS="${NUM_ENVS:-512}"
NUM_EVAL_ENVS="${NUM_EVAL_ENVS:-256}"
EPISODE_LENGTH="${EPISODE_LENGTH:-1000}"
ARM_REACH_EPISODE_LENGTH="${ARM_REACH_EPISODE_LENGTH:-100}"
ARM_PUSH_EPISODE_LENGTH="${ARM_PUSH_EPISODE_LENGTH:-150}"
ARM_BINPICK_EPISODE_LENGTH="${ARM_BINPICK_EPISODE_LENGTH:-150}"
UNROLL_LENGTH="${UNROLL_LENGTH:-62}"
BATCH_SIZE="${BATCH_SIZE:-256}"
MIN_REPLAY_SIZE="${MIN_REPLAY_SIZE:-1000}"
MAX_REPLAY_SIZE="${MAX_REPLAY_SIZE:-10000}"
TRAIN_STEP_MULTIPLIER="${TRAIN_STEP_MULTIPLIER:-1}"
DISCOUNTING="${DISCOUNTING:-0.99}"
CONTRASTIVE_LOSS_FN="${CONTRASTIVE_LOSS_FN:-bwd_infonce}"
ENERGY_FN="${ENERGY_FN:-norm}"
XLA_MEM_FRACTION="${XLA_MEM_FRACTION:-.90}"
WANDB_MODE="${WANDB_MODE:-offline}"
EXP_PREFIX="${EXP_PREFIX:-baseline_validity_official_crl_10m}"
RUN_NOW="${RUN_NOW:-1}"
DETACH="${DETACH:-1}"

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
  BASE_TOTAL_ENV_STEPS=${BASE_TOTAL_ENV_STEPS}
  NUM_EVALS=${NUM_EVALS}
  RUN_NOW=${RUN_NOW}
  DETACH=${DETACH}
EOF
}

aligned_total_env_steps() {
  local base="$1"
  local actor_step=$((NUM_ENVS * UNROLL_LENGTH))
  local reported_prefill=$((MIN_REPLAY_SIZE * NUM_ENVS))
  local actual_prefill_steps=$(((MIN_REPLAY_SIZE + UNROLL_LENGTH - 1) / UNROLL_LENGTH))
  local actual_prefill=$((actual_prefill_steps * actor_step))
  local epoch_stride=$((NUM_EVALS * actor_step))
  local k=$(((base - reported_prefill) / epoch_stride))
  if ((k < 1)); then
    k=1
  fi
  local expected_final=$((actual_prefill + k * epoch_stride))
  if ((expected_final >= base)); then
    printf "%s,%s,%s,%s,%s\n" "${base}" "${expected_final}" "${k}" "${reported_prefill}" "${actual_prefill}"
    return
  fi
  k=$((k + 1))
  local requested=$((reported_prefill + k * epoch_stride))
  expected_final=$((actual_prefill + k * epoch_stride))
  printf "%s,%s,%s,%s,%s\n" "${requested}" "${expected_final}" "${k}" "${reported_prefill}" "${actual_prefill}"
}

episode_length_for_env() {
  local env="$1"
  case "${env}" in
    arm_reach|arm_grasp)
      echo "${ARM_REACH_EPISODE_LENGTH}"
      ;;
    arm_push_easy|arm_push_hard)
      echo "${ARM_PUSH_EPISODE_LENGTH}"
      ;;
    arm_binpick_easy|arm_binpick_hard)
      echo "${ARM_BINPICK_EPISODE_LENGTH}"
      ;;
    *)
      echo "${EPISODE_LENGTH}"
      ;;
  esac
}

official_workdir() {
  local run_dir="$1"
  mkdir -p "${run_dir}/workdir"
  ln -sfn "${JAXGCRL_DIR}/jaxgcrl/envs" "${run_dir}/workdir/envs"
}

write_manifest_header() {
  if [[ ! -f "${MANIFEST}" ]]; then
    printf "run_id,env,seed,gpu,base_total_env_steps,requested_total_env_steps,expected_final_env_steps,num_evals,num_envs,num_eval_envs,episode_length,unroll_length,batch_size,min_replay_size,max_replay_size,epoch_train_steps,reported_prefill_env_steps,actual_prefill_env_steps,pid,status,run_dir,command_file\n" > "${MANIFEST}"
  fi
}

append_manifest() {
  local run_id="$1" env="$2" seed="$3" gpu="$4" base_steps="$5" requested_steps="$6" expected_final="$7" run_episode_length="$8" epoch_steps="$9" reported_prefill="${10}" actual_prefill="${11}" pid="${12}" status="${13}" run_dir="${14}"
  printf "%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s\n" \
    "${run_id}" "${env}" "${seed}" "${gpu}" "${base_steps}" "${requested_steps}" "${expected_final}" \
    "${NUM_EVALS}" "${NUM_ENVS}" "${NUM_EVAL_ENVS}" "${run_episode_length}" "${UNROLL_LENGTH}" \
    "${BATCH_SIZE}" "${MIN_REPLAY_SIZE}" "${MAX_REPLAY_SIZE}" "${epoch_steps}" \
    "${reported_prefill}" "${actual_prefill}" "${pid}" "${status}" "${run_dir}" "${run_dir}/command.sh" >> "${MANIFEST}"
}

build_command() {
  local run_dir="$1" env="$2" seed="$3" gpu="$4" requested_steps="$5" run_episode_length="$6" exp_name="$7"
  printf "%q " bash -lc \
    "source /root/anaconda3/etc/profile.d/conda.sh && conda activate ${CONDA_ENV} && cd '${run_dir}/workdir' && PYTHONPATH='${JAXGCRL_DIR}' CUDA_VISIBLE_DEVICES='${gpu}' MUJOCO_GL=egl XLA_PYTHON_CLIENT_MEM_FRACTION='${XLA_MEM_FRACTION}' python '${JAXGCRL_DIR}/run.py' --env '${env}' --total-env-steps '${requested_steps}' --num-evals '${NUM_EVALS}' --num-envs '${NUM_ENVS}' --num-eval-envs '${NUM_EVAL_ENVS}' --episode-length '${run_episode_length}' --action-repeat 1 --seed '${seed}' --exp-name '${exp_name}' --wandb-mode '${WANDB_MODE}' --no-log-wandb --visualization-interval 0 crl --batch-size '${BATCH_SIZE}' --discounting '${DISCOUNTING}' --unroll-length '${UNROLL_LENGTH}' --min-replay-size '${MIN_REPLAY_SIZE}' --max-replay-size '${MAX_REPLAY_SIZE}' --contrastive-loss-fn '${CONTRASTIVE_LOSS_FN}' --energy-fn '${ENERGY_FN}' --train-step-multiplier '${TRAIN_STEP_MULTIPLIER}'"
  printf "\n"
}

launch_suite() {
  if ((${#GPUS[@]} < ${#ENVS[@]} * ${#SEEDS[@]})); then
    echo "Need at least $((${#ENVS[@]} * ${#SEEDS[@]})) GPU ids, got ${#GPUS[@]}: ${GPUS[*]}" >&2
    exit 2
  fi

  write_manifest_header
  local aligned
  IFS=, read -r requested_steps expected_final epoch_steps reported_prefill actual_prefill < <(aligned_total_env_steps "${BASE_TOTAL_ENV_STEPS}")

  local idx=0
  for env in "${ENVS[@]}"; do
    for seed in "${SEEDS[@]}"; do
      local gpu="${GPUS[$idx]}"
      local run_episode_length
      run_episode_length="$(episode_length_for_env "${env}")"
      local run_id="${EXP_PREFIX}_${env}_seed${seed}"
      local run_dir="${OUTPUT_ROOT}/${run_id}"
      local exp_name="${run_id}"
      mkdir -p "${run_dir}"
      official_workdir "${run_dir}"
      {
        printf "#!/usr/bin/env bash\nset -euo pipefail\n"
        build_command "${run_dir}" "${env}" "${seed}" "${gpu}" "${requested_steps}" "${run_episode_length}" "${exp_name}"
      } > "${run_dir}/command.sh"
      chmod +x "${run_dir}/command.sh"

      echo "Prepared ${run_id} on GPU ${gpu}"
      echo "  episode_length=${run_episode_length}; requested_total_env_steps=${requested_steps}; expected_final_env_steps=${expected_final}"
      if [[ "${RUN_NOW}" == "1" ]]; then
        if [[ "${DETACH}" == "1" ]]; then
          setsid bash "${run_dir}/command.sh" > "${run_dir}/stdout.log" 2> "${run_dir}/stderr.log" < /dev/null &
          local pid="$!"
          echo "${pid}" > "${run_dir}/pid"
          append_manifest "${run_id}" "${env}" "${seed}" "${gpu}" "${BASE_TOTAL_ENV_STEPS}" "${requested_steps}" "${expected_final}" "${run_episode_length}" "${epoch_steps}" "${reported_prefill}" "${actual_prefill}" "${pid}" "started" "${run_dir}"
          echo "  pid=${pid}"
        else
          append_manifest "${run_id}" "${env}" "${seed}" "${gpu}" "${BASE_TOTAL_ENV_STEPS}" "${requested_steps}" "${expected_final}" "${run_episode_length}" "${epoch_steps}" "${reported_prefill}" "${actual_prefill}" "" "foreground" "${run_dir}"
          "${run_dir}/command.sh" > "${run_dir}/stdout.log" 2> "${run_dir}/stderr.log"
        fi
      else
        append_manifest "${run_id}" "${env}" "${seed}" "${gpu}" "${BASE_TOTAL_ENV_STEPS}" "${requested_steps}" "${expected_final}" "${run_episode_length}" "${epoch_steps}" "${reported_prefill}" "${actual_prefill}" "" "prepared" "${run_dir}"
      fi
      idx=$((idx + 1))
    done
  done

  echo "Manifest: ${MANIFEST}"
}

show_status() {
  if [[ ! -f "${MANIFEST}" ]]; then
    echo "No manifest at ${MANIFEST}" >&2
    exit 1
  fi
  tail -n +2 "${MANIFEST}" | while IFS=, read -r run_id env seed gpu base_steps requested_steps expected_final num_evals num_envs num_eval_envs episode_length unroll_length batch_size min_replay max_replay epoch_steps reported_prefill actual_prefill pid status run_dir command_file; do
    local live="not_started"
    if [[ -n "${pid}" ]] && kill -0 "${pid}" 2>/dev/null; then
      live="running"
    elif [[ -f "${run_dir}/stderr.log" ]] && rg -q "total steps:" "${run_dir}/stderr.log"; then
      live="complete"
    elif [[ -f "${run_dir}/stderr.log" ]] && rg -q "Traceback|AssertionError|Exception|ERROR" "${run_dir}/stderr.log"; then
      live="failed_or_needs_attention"
    elif [[ -f "${run_dir}/stderr.log" ]]; then
      live="started_no_completion_yet"
    fi
    local last_step
    last_step="$(rg "step: [0-9]+$|step: [0-9]+," "${run_dir}/stderr.log" 2>/dev/null | tail -1 || true)"
    printf "%s env=%s seed=%s gpu=%s pid=%s status=%s %s\n" "${run_id}" "${env}" "${seed}" "${gpu}" "${pid}" "${live}" "${last_step}"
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
