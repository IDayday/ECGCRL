# ECGCRL 当前实验状态

更新时间: 2026-05-19 CST

这个仓库现在有两条可用路径:

- `ecgcrl/`: 独立 ECG-CRL smoke 实现，用于验证 loss、replay、calibration 和诊断指标。
- `third_party/scaling_crl_ours/`: 基于 `wang-kevin3290/scaling-crl` 的 Scaled CRL 接入版，用于当前主要实验。

关键入口:

- `third_party/scaling_crl_ours/train.py`: Scaled CRL 主训练入口，新增 `ScaledCRL_base`、`E1`、`E2`、`E3`、`E4` 方法开关。
- `third_party/scaling_crl_ours/buffer.py`: 新增 future horizon 暴露，用于证据权重和动作锚定。
- `scripts/scaled_crl/`: 矩阵启动、监控、日志转换、聚合和失败排查脚本。
- `tests/test_e*_*.py`: E1-E4 形状、flags-off 等价、预算计数和诊断语义测试。
- `deliverables/experiment_results_20260519/`: 当前有效实验结果、表格、报告和 Stage 9 事故快照。

## 已完成

E1/E2/E3/E4 的 100k smoke 均已跑通实现路径。首次 E4 因无事件 epoch 里显式记录 `Array(nan)` 被 monitor 标失败，修复日志语义后 retry 通过。

Stage 8 的 `arm_push_easy` 对齐实验已完成:

| stage | methods | seed | steps | 状态 |
| --- | --- | ---: | ---: | --- |
| D4 1M | upstream/base/E1/E2/E3/E4 | 0 | 1,000,000 | 6/6 completed |
| D16 1M | upstream/base/E3/E4 | 0 | 1,000,000 | 4/4 completed |

核心结论:

- D4 与 D16 的 `Upstream_ScaledCRL` 和 `ScaledCRL_base` 曲线对齐，说明 base 改造没有破坏上游行为。
- D4/D16 的 E2/E3/E4 在 seed-0 final success 上高于 base/upstream，但 AUC/best success 不占优；当前只能作为稳定性和诊断通过信号。
- D16 下 E3 是下一轮更稳的扩展候选。
- E4 的校准预算计数正确，但 loss 有有限尖峰且有额外 wall-clock 开销，应先调参再扩大。

Stage 8 关键指标见:

- `deliverables/experiment_results_20260519/tables/stage8_key_metrics.csv`
- `deliverables/experiment_results_20260519/reports/stage8_d4_report.md`
- `deliverables/experiment_results_20260519/reports/stage8_d16_report.md`

## Stage 9 状态

Stage 9 D16 5M 大矩阵不能用于方法比较。

计划矩阵为 45 个 run: 3 个环境 x 5 个方法 x 3 个 seed。当前交付快照中只恢复出 6 个完成 run，均来自 `ant_big_maze` 的 base/E1；另外 37 个未启动、2 个已启动但没有 eval 记录。`run_manifest.csv` 曾被二进制内容污染，已把损坏快照保存在交付包 metadata 中。

可恢复结果:

| env | method | completed seeds | final success mean | auc success mean |
| --- | --- | ---: | ---: | ---: |
| ant_big_maze | ScaledCRL_base_D16 | 3 | 0.0 | 0.0 |
| ant_big_maze | ScaledCRL_E1_D16 | 3 | 0.0 | 0.0 |

Stage 9 只应作为调度事故和重启参考。下一轮请使用新的 `results/` 目录重建 manifest，不要在旧目录上继续 resume。

## 下一步建议

1. 在新服务器先跑测试和 100k smoke，确认 JAX/CUDA/MuJoCo 环境正常。
2. 复现 Stage 8 D16 1M 的 base/upstream 对齐，再跑 E3/E4 单 seed。
3. 扩大时优先 E3 D16，在 `ant_big_maze` 上先跑 3 seeds；通过后再扩 `ant_u4_maze` 和 `arm_push_hard`。
4. E4 先降低或调度 `algo_calibration_loss_weight` / failure penalty，确认 loss 尖峰消失后再进完整矩阵。
5. Stage 9 重新启动时用全新的 `results/scaled_crl_s09_d16_5M_ablation_clean/`，并先 `--dry_run` 检查命令清单。

## 已知注意点

- `results/` 不进 Git，当前有效摘要在 `deliverables/experiment_results_20260519/`。
- `third_party/scaling_crl_upstream/` 是本地上游 clone，不进 Git；需要 upstream baseline 时按 quickstart 重新 clone 到 `86c1f08`。
- `third_party/scaling_crl_ours/` 已排除嵌套 `.git`、缓存、上游 demo 图片和 `results_data`，保留训练所需代码与环境 XML/mesh assets。
