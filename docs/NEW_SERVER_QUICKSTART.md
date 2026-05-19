# 新服务器快速接手

目标: 从干净机器拉仓库后，能快速检查环境、复现 Stage 8，并从干净目录重启下一轮 Scaled CRL 实验。

## 1. 克隆仓库

```bash
git clone git@github.com:IDayday/ECGCRL.git
cd ECGCRL
```

如果只看结果，先读:

```bash
sed -n '1,220p' docs/CURRENT_EXPERIMENT_STATUS.md
sed -n '1,220p' deliverables/experiment_results_20260519/SUMMARY.md
```

## 2. 安装独立 ECGCRL smoke 环境

```bash
conda env create -f environment.yml
conda activate ecgcrl
python -m pip install -e ".[dev]"
python -m pytest tests/smoke_test.py tests/test_env_smoke.py
```

这条路径只验证 `ecgcrl/` 独立实现。论文级实验当前走 Scaled CRL 接入版。

## 3. 安装 Scaled CRL 实验环境

当前 Scaled CRL 代码要求 Python 3.10。CUDA wheel 使用 JAX 0.4.23 的 CUDA 12 构建。

```bash
conda create -n scaling-crl python=3.10 -y
conda activate scaling-crl
python -m pip install --upgrade pip
python -m pip install \
  --find-links https://storage.googleapis.com/jax-releases/jax_cuda_releases.html \
  -e third_party/scaling_crl_ours
python -m pip install pytest matplotlib
```

检查 GPU:

```bash
python - <<'PY'
import jax
print(jax.devices())
PY
```

如需和上游 baseline 同矩阵对齐，额外准备上游 clone:

```bash
git clone https://github.com/wang-kevin3290/scaling-crl third_party/scaling_crl_upstream
git -C third_party/scaling_crl_upstream checkout 86c1f08
```

不需要把上游 clone 加进 Git；它已在 `.gitignore` 中忽略。

## 4. 快速测试

```bash
python -m pytest \
  tests/test_scaled_crl_base_config.py \
  tests/test_scaled_crl_base_forward_shapes.py \
  tests/test_scaled_crl_base_loss_no_extra_terms.py \
  tests/test_e1_evidence_loss_shapes.py \
  tests/test_e2_policy_head_shapes.py \
  tests/test_e3_anchor_loss_shapes.py \
  tests/test_e4_calibration_budget_counting.py
```

如果测试在 CPU 上过慢，先跑 config/shape 测试，再启动 100k smoke。

## 5. 复现 Stage 8 D16 1M

先生成命令清单:

```bash
PYTHON_BIN="$(which python)"

python scripts/scaled_crl/launch_matrix.py \
  --dry_run \
  --results_dir results/scaled_crl_s08_d16_1M_repro \
  --code_dir third_party/scaling_crl_ours \
  --upstream_code_dir third_party/scaling_crl_upstream \
  --python_bin "$PYTHON_BIN" \
  --envs arm_push_easy \
  --methods Upstream_ScaledCRL_D16,ScaledCRL_base_D16,ScaledCRL_E3_D16,ScaledCRL_E4_D16 \
  --seeds 0 \
  --total_env_steps 1000000 \
  --num_epochs 5 \
  --depth 16 \
  --actor_skip_connections 4 \
  --critic_skip_connections 4 \
  --max_replay_size 5000 \
  --cuda_visible_devices 0
```

确认 `results/scaled_crl_s08_d16_1M_repro/dry_run_commands.txt` 后启动:

```bash
python scripts/scaled_crl/launch_matrix.py \
  --results_dir results/scaled_crl_s08_d16_1M_repro \
  --code_dir third_party/scaling_crl_ours \
  --upstream_code_dir third_party/scaling_crl_upstream \
  --python_bin "$PYTHON_BIN" \
  --envs arm_push_easy \
  --methods Upstream_ScaledCRL_D16,ScaledCRL_base_D16,ScaledCRL_E3_D16,ScaledCRL_E4_D16 \
  --seeds 0 \
  --total_env_steps 1000000 \
  --num_epochs 5 \
  --depth 16 \
  --actor_skip_connections 4 \
  --critic_skip_connections 4 \
  --max_replay_size 5000 \
  --cuda_visible_devices 0 \
  --background \
  --max_parallel 1
```

另开窗口监控:

```bash
python scripts/scaled_crl/monitor_runs.py \
  --results_dir results/scaled_crl_s08_d16_1M_repro \
  --until_all_finished \
  --poll_seconds 60
```

聚合:

```bash
python scripts/scaled_crl/aggregate_results.py \
  --results_dir results/scaled_crl_s08_d16_1M_repro
```

## 6. 重启 Stage 9

不要继续旧的 Stage 9 目录；旧 manifest 曾损坏。建议从干净目录开始:

```bash
PYTHON_BIN="$(which python)"

python scripts/scaled_crl/launch_matrix.py \
  --dry_run \
  --results_dir results/scaled_crl_s09_d16_5M_ablation_clean \
  --code_dir third_party/scaling_crl_ours \
  --upstream_code_dir third_party/scaling_crl_upstream \
  --python_bin "$PYTHON_BIN" \
  --envs ant_big_maze,ant_u4_maze,arm_push_hard \
  --methods ScaledCRL_base_D16,ScaledCRL_E1_D16,ScaledCRL_E2_D16,ScaledCRL_E3_D16,ScaledCRL_E4_D16 \
  --seeds 0,1,2 \
  --total_env_steps 5000000 \
  --num_epochs 10 \
  --depth 16 \
  --max_replay_size 5000 \
  --cuda_device_pool 0,1,2,3 \
  --max_parallel 4
```

建议先把 `--envs` 缩到 `ant_big_maze`、`--methods` 缩到 `ScaledCRL_base_D16,ScaledCRL_E3_D16` 跑一轮，确认 monitor/aggregation 稳定后再扩完整 45 run。

## 7. 常用排障

```bash
python scripts/scaled_crl/tail_recent_failures.py \
  --results_dir results/scaled_crl_s09_d16_5M_ablation_clean \
  --limit 5

python scripts/scaled_crl/convert_logs.py \
  --results_dir results/scaled_crl_s09_d16_5M_ablation_clean
```

监控脚本会把 NaN/Inf、Traceback、OOM、进程提前退出写入 `failure_manifest.csv`。失败 run 的最小复现命令在同一个 CSV 里。
