#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
JAXGCRL_DIR="${JAXGCRL_DIR:-/root/remote/JaxGCRL}"
CONDA_ENV="${CONDA_ENV:-scaling-crl}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${ROOT_DIR}/outputs/baseline_validity/reproduction}"
CASE="${1:-list}"
RUN_NOW="${RUN_NOW:-0}"
GPU="${GPU:-0}"

mkdir -p "${OUTPUT_ROOT}"

official_workdir() {
  local run_dir="$1"
  mkdir -p "${run_dir}/workdir"
  ln -sfn "${JAXGCRL_DIR}/jaxgcrl/envs" "${run_dir}/workdir/envs"
}

emit_or_run() {
  local run_dir="$1"
  shift
  mkdir -p "${run_dir}"
  printf '%q ' "$@" > "${run_dir}/command.sh"
  printf '\n' >> "${run_dir}/command.sh"
  echo "Run directory: ${run_dir}"
  echo "Command:"
  cat "${run_dir}/command.sh"
  if [[ "${RUN_NOW}" == "1" ]]; then
    "$@" > "${run_dir}/stdout.log" 2> "${run_dir}/stderr.log"
  fi
}

official_crl_1m_seed0() {
  local run_dir="${OUTPUT_ROOT}/official_crl_1m_seed0"
  official_workdir "${run_dir}"
  emit_or_run "${run_dir}" \
    bash -lc "source /root/anaconda3/etc/profile.d/conda.sh && conda activate ${CONDA_ENV} && cd '${run_dir}/workdir' && PYTHONPATH='${JAXGCRL_DIR}' CUDA_VISIBLE_DEVICES='${GPU}' MUJOCO_GL=egl XLA_PYTHON_CLIENT_MEM_FRACTION=.90 python '${JAXGCRL_DIR}/run.py' --env arm_push_easy --total-env-steps 1000000 --num-evals 5 --num-envs 512 --num-eval-envs 128 --episode-length 1000 --seed 0 --exp-name baseline_validity_official_crl_1m_seed0 --wandb-mode offline --no-log-wandb --visualization-interval 0 crl --batch-size 256 --unroll-length 62 --min-replay-size 1000 --max-replay-size 10000 --contrastive-loss-fn bwd_infonce --energy-fn norm --train-step-multiplier 1"
}

official_crl_1m_seed() {
  local seed="$1"
  local run_dir="${OUTPUT_ROOT}/official_crl_1m_seed${seed}"
  official_workdir "${run_dir}"
  emit_or_run "${run_dir}" \
    bash -lc "source /root/anaconda3/etc/profile.d/conda.sh && conda activate ${CONDA_ENV} && cd '${run_dir}/workdir' && PYTHONPATH='${JAXGCRL_DIR}' CUDA_VISIBLE_DEVICES='${GPU}' MUJOCO_GL=egl XLA_PYTHON_CLIENT_MEM_FRACTION=.90 python '${JAXGCRL_DIR}/run.py' --env arm_push_easy --total-env-steps 1000000 --num-evals 5 --num-envs 512 --num-eval-envs 128 --episode-length 1000 --seed ${seed} --exp-name baseline_validity_official_crl_1m_seed${seed} --wandb-mode offline --no-log-wandb --visualization-interval 0 crl --batch-size 256 --unroll-length 62 --min-replay-size 1000 --max-replay-size 10000 --contrastive-loss-fn bwd_infonce --energy-fn norm --train-step-multiplier 1"
}

official_crl_10m_seed() {
  local seed="$1"
  local run_dir="${OUTPUT_ROOT}/official_crl_10m_seed${seed}"
  official_workdir "${run_dir}"
  emit_or_run "${run_dir}" \
    bash -lc "source /root/anaconda3/etc/profile.d/conda.sh && conda activate ${CONDA_ENV} && cd '${run_dir}/workdir' && PYTHONPATH='${JAXGCRL_DIR}' CUDA_VISIBLE_DEVICES='${GPU}' MUJOCO_GL=egl XLA_PYTHON_CLIENT_MEM_FRACTION=.90 python '${JAXGCRL_DIR}/run.py' --env arm_push_easy --total-env-steps 10000000 --num-evals 20 --num-envs 512 --num-eval-envs 128 --episode-length 1000 --seed ${seed} --exp-name baseline_validity_official_crl_10m_seed${seed} --wandb-mode offline --no-log-wandb --visualization-interval 0 crl --batch-size 256 --unroll-length 62 --min-replay-size 1000 --max-replay-size 10000 --contrastive-loss-fn bwd_infonce --energy-fn norm --train-step-multiplier 1"
}

scaled_crl_d() {
  local depth="$1"
  local steps="$2"
  local seed="$3"
  local run_dir="${OUTPUT_ROOT}/scaled_crl_d${depth}_${steps}_seed${seed}"
  emit_or_run "${run_dir}" \
    bash -lc "source /root/anaconda3/etc/profile.d/conda.sh && conda activate ${CONDA_ENV} && cd '${ROOT_DIR}/third_party/scaling_crl_upstream' && CUDA_VISIBLE_DEVICES='${GPU}' MUJOCO_GL=egl XLA_PYTHON_CLIENT_MEM_FRACTION=.90 python train.py --env-id arm_push_easy --total-env-steps ${steps} --num-epochs 5 --num-envs 512 --num-eval-envs 128 --batch-size 256 --episode-length 1000 --unroll-length 62 --min-replay-size 1000 --max-replay-size 10000 --actor-depth ${depth} --critic-depth ${depth} --seed ${seed} --no-track --no-capture-vis --no-checkpoint"
}

case "${CASE}" in
  list)
    echo "Available cases:"
    echo "  official-crl-1m-seed0"
    echo "  official-crl-1m-seed{0,1,2}"
    echo "  official-crl-10m-seed{0,1,2}"
    echo "  scaled-crl-d4-1m-seed0"
    echo "  scaled-crl-d16-1m-seed0"
    echo "  scaled-crl-d64-1m-seed0"
    ;;
  official-crl-1m-seed0|official-crl-1m-seed1|official-crl-1m-seed2)
    official_crl_1m_seed "${CASE##*seed}"
    ;;
  official-crl-10m-seed0|official-crl-10m-seed1|official-crl-10m-seed2)
    official_crl_10m_seed "${CASE##*seed}"
    ;;
  scaled-crl-d4-1m-seed0)
    scaled_crl_d 4 1000000 0
    ;;
  scaled-crl-d16-1m-seed0)
    scaled_crl_d 16 1000000 0
    ;;
  scaled-crl-d64-1m-seed0)
    scaled_crl_d 64 1000000 0
    ;;
  *)
    echo "Unknown case: ${CASE}" >&2
    exit 2
    ;;
esac
