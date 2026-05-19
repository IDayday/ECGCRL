# 当前实验结果总结

- 生成时间: 2026-05-19 11:27 CST (+0800)
- 项目: ECG-CRL / Scaled CRL 对齐与消融
- 包内只放精简交付物: 报告、CSV、曲线图、Stage 9 必要日志；未包含 W&B 离线大文件。

## 总体结论

1. E1/E2/E3/E4 的 100k smoke 均已跑通实现路径；首次 E4 因 NaN 日志语义被 monitor 标失败，修复后 retry 通过。
2. Stage 8 的 D4 与 D16 1M `arm_push_easy` 对齐实验完成且无失败；我们的 base 与 upstream 在成功曲线、AUC、time_at_goal 上对齐。
3. Stage 8 中 E2/E3/E4 的 seed-0 final success 高于 base/upstream，但 AUC/best success 不占优；这只能作为稳定性与诊断通过信号，不能当性能结论。
4. D16 下 E3 是当前更安全的后续扩展候选；E4 校准预算控制正确，但存在损失尖峰和额外开销，应先调参再扩大。
5. Stage 9 D16 5M 大矩阵未完成，当前不能用于方法比较。实际快照显示没有训练进程在跑，manifest 已损坏，且只恢复出 6 个完成 run。

## Stage 8 关键指标

| stage | method | final_success | best_success | auc_success | final_time_at_goal | best_time_at_goal | calib_budget_ratio |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| stage8_d4_1M | ScaledCRL_E1_D4 | 0 | 0.25 | 0.0699 | 0 | 249.9375 | NA |
| stage8_d4_1M | ScaledCRL_E2_D4 | 0.1875 | 0.1875 | 0.0583 | 187.5 | 187.5 | NA |
| stage8_d4_1M | ScaledCRL_E3_D4 | 0.1875 | 0.1875 | 0.0583 | 187.5 | 187.5 | NA |
| stage8_d4_1M | ScaledCRL_E4_D4 | 0.1875 | 0.1875 | 0.056 | 187.5 | 187.5 | 0.004 |
| stage8_d4_1M | ScaledCRL_base_D4 | 0 | 0.25 | 0.0699 | 0 | 249.9375 | NA |
| stage8_d4_1M | Upstream_ScaledCRL_D4 | 0 | 0.25 | 0.0699 | 0 | 249.9375 | NA |
| stage8_d16_1M | ScaledCRL_E3_D16 | 0.1875 | 0.1875 | 0.0583 | 187.5 | 187.5 | NA |
| stage8_d16_1M | ScaledCRL_E4_D16 | 0.1875 | 0.1875 | 0.056 | 187.5 | 187.5 | 0.004 |
| stage8_d16_1M | ScaledCRL_base_D16 | 0 | 0.25 | 0.0699 | 0 | 249.9375 | NA |
| stage8_d16_1M | Upstream_ScaledCRL_D16 | 0 | 0.25 | 0.0699 | 0 | 249.9375 | NA |

补充解读:

- D4 base 与 upstream: final success 0.0、best success 0.25、AUC success 0.069936，完全对齐。
- D16 base 与 upstream: final success 0.0、best success 0.25、AUC success 0.069936，完全对齐。
- D4 E2/E3/E4 final success 均为 0.1875，但 AUC 约 0.056-0.058，低于 base/upstream 的 0.069936。
- D16 E3/E4 final success 均为 0.1875；E4 记录 `calibration_env_steps=4000`，预算比 0.004，未超过配置预算。

## Stage 9 当前快照

| status | count |
| --- | ---: |
| completed_by_log | 6 |
| not_started | 37 |
| started_no_eval | 2 |

已恢复出的完成结果仅覆盖 `ant_big_maze`:

| env | method | completed seeds | final_success_mean | best_success_mean | auc_success_mean |
| --- | --- | ---: | ---: | ---: | ---: |
| ant_big_maze | ScaledCRL_E1_D16 | 3 | 0 | 0 | 0 |
| ant_big_maze | ScaledCRL_base_D16 | 3 | 0 | 0 | 0 |

Stage 9 风险/异常:

- 计划矩阵为 45 个 run: 3 个环境 x 5 个方法 x 3 个 seed。
- 实际没有任何 `train.py` 进程在运行。
- `run_manifest.csv` 当前是二进制内容，已作为 `metadata/stage9_run_manifest_corrupt_snapshot.bin` 保留。
- `failure_manifest.csv` 记录 `ScaledCRL_base_D16_ant_big_maze_seed1_5000000` 曾 `process_died`，但 stdout 可恢复出完整 10 个 eval 点；这说明调度状态不干净。
- 两个 E2 `ant_big_maze` run 启动但没有 epoch/eval 记录，stdout 含 NUL/二进制污染，视为不可用。
- `ant_u4_maze` 与 `arm_push_hard` 尚无可用训练结果。

## 建议

1. 对外汇报时只使用 Stage 8 作为当前有效实验结果。
2. Stage 9 需要从干净 manifest 重启或重建矩阵，先小批量验证 monitor/launcher，再扩到 45 run。
3. 下一轮建议优先扩 E3 D16；E4 先降低或调度 calibration loss/selector 后再进入完整矩阵。

## 包内容

- `reports/`: 人工实验报告和 Stage 9 事故说明。
- `tables/`: Stage 8 聚合表、Stage 9 恢复表。
- `plots/`: Stage 8 success/time_at_goal 曲线。
- `stage9_logs/`: Stage 9 已启动 run 的 stdout/stderr/config/command。
- `metadata/`: 实验计划、Stage 9 命令清单、失败清单和损坏 manifest 快照。
