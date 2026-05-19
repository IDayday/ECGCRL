# Scaled CRL 实验脚本

这组脚本服务于 `third_party/scaling_crl_ours/` 的矩阵实验。

## 文件

- `launch_matrix.py`: 生成 manifest、写每个 run 的命令和 config，并按 `--max_parallel` 启动。
- `monitor_runs.py`: 轮询 manifest/stdout/stderr，识别 completed、failed、stalled、NaN/Inf、OOM 和 traceback。
- `convert_logs.py`: 从 stdout 中解析 eval 曲线和 ECGCRL 诊断指标到统一 CSV。
- `aggregate_results.py`: 生成 `per_seed_summary.csv`、`grouped_summary.csv` 和基础曲线图。
- `tail_recent_failures.py`: 打印最近失败 run 的 repro command 和日志尾部。

## 关键约定

- 从仓库根目录执行脚本。
- ours 方法使用 `--code_dir third_party/scaling_crl_ours`。
- upstream baseline 使用 `--upstream_code_dir third_party/scaling_crl_upstream`。
- `--python_bin` 必须指向 Scaled CRL 环境里的 Python。
- `--resume` 会保留 completed rows，并识别已有 live `pid.txt`，避免重复启动仍在运行的 run。
- 结果写到 `results/`，该目录不进 Git；需要交付时再把摘要放到 `deliverables/`。

## 最小 dry-run

```bash
PYTHON_BIN="$(which python)"

python scripts/scaled_crl/launch_matrix.py \
  --dry_run \
  --results_dir results/scaled_crl_smoke \
  --code_dir third_party/scaling_crl_ours \
  --python_bin "$PYTHON_BIN" \
  --envs arm_push_easy \
  --methods ScaledCRL_base_D4,ScaledCRL_E3_D4 \
  --seeds 0 \
  --total_env_steps 100000 \
  --num_epochs 4 \
  --depth 4 \
  --cuda_visible_devices 0
```

## 聚合

```bash
python scripts/scaled_crl/monitor_runs.py \
  --results_dir results/scaled_crl_smoke \
  --until_all_finished

python scripts/scaled_crl/aggregate_results.py \
  --results_dir results/scaled_crl_smoke
```
