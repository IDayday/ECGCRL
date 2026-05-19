# ECGCRL Scaled CRL 接入说明

来源: `https://github.com/wang-kevin3290/scaling-crl`

上游基准 commit: `86c1f08 data for plots from paper`

本目录保留训练所需的上游代码、环境文件和 ECGCRL 改动，但不保留嵌套 `.git`、`__pycache__`、上游 README 图片和 `results_data`。

## 本项目改动

- `train.py`: 新增 ECGCRL 方法开关、配置校验、诊断日志、E1/E2/E3/E4 loss scaffold、在线校准预算计数。
- `buffer.py`: 新增 `flatten_crl_fn_with_horizon`，在 future relabeling 时暴露 `future_horizon`、`future_state` 和 `future_action`。
- `configs/ours_scaled_crl/`: D4/D16/D32 base 配置，用于 sanity check 和矩阵模板。

## 方法映射

| label | `--algo-method` | 关键开关 |
| --- | --- | --- |
| `ScaledCRL_base` | `ScaledCRL_base` | 只保留 upstream-equivalent loss，允许 extra diagnostics |
| `ScaledCRL_E1_*` | `ScaledCRL_E1_evidence` | evidence lower bound + weak negatives |
| `ScaledCRL_E2_*` | `ScaledCRL_E2_policy_score` | E1 + policy score head，actor 使用 policy score |
| `ScaledCRL_E3_*` | `ScaledCRL_E3_anchor` | E2 + action anchor |
| `ScaledCRL_E4_*` | `ScaledCRL_E4_calibration` | E3 + online calibration |

## 重要不变量

- `ScaledCRL_base` 不允许打开 ECGCRL loss flags；测试覆盖 flags-off 等价。
- E4 的 calibration env steps 必须计入 total budget，不能额外免费增加环境交互。
- 缺失的 calibration event metric 不应写显式 NaN；monitor 会把日志中的 NaN/Inf 标为失败。
- Stage 8 只支持“实现稳定/对齐通过”的结论，不支持性能优越结论。
