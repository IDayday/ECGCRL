# ECG-CRL 实验计划

## 总目标

验证在线目标条件强化学习中，重放轨迹提供的是“路径存在证据”，而不是“当前策略能力标签”。核心实验要证明：

1. 同轨迹未来状态作为下界证据，比硬标签更稳健。
2. 跨轨迹随机目标作为弱负 / 未观测样本，比严格负样本更合理。
3. evidence reachability 与 policy reachability 分离后，高分失败率下降。
4. 支持动作锚定能减少 actor 利用 critic 分布外高估。
5. 小预算在线校准能发现并修正当前策略过高置信度。
6. 闭包必须后置、单侧、非递归，否则容易放大虚假可达性。

---

## 阶段 0：强基线复现

| 组别 | 方法 | 目的 |
|---|---|---|
| B0 | JaxGCRL CRL | 主基线 |
| B1 | SAC + HER | 常规对照 |
| B2 | TD3 + HER | 常规对照 |
| B3 | GCSL / WGCSL | 动作锚定对照 |
| B4 | 本包 PointReach ECG-CRL | 机制 smoke test |

指标：

```text
训练成功率
测试成功率
最终距离
训练速度
seed 方差
```

通过标准：

```text
JaxGCRL CRL 在简单/中等环境上稳定复现；
本包 PointReach 能跑通日志、checkpoint 和诊断；
后续改动只集中在 evidence/policy/calibration 模块。
```

---

## 阶段 1：证据语义实验

| 组别 | 设置 | 目的 |
|---|---|---|
| E0 | 原始 CRL 正负样本 | 基线 |
| E1 | future goal 按 `gamma^h` 加权 | 验证远近证据权重 |
| E2 | 同轨迹 future goal 为下界证据 | 验证下界语义 |
| E3 | 跨轨迹 goal 为弱负样本 | 验证非严格负样本 |
| E4 | 下界证据 + 弱负样本 | 主候选 |

本包对应：

```bash
python -m ecgcrl.train --config configs/stage1_evidence_semantics.yaml
```

关键指标：

```text
evidence_pos_score
evidence_neg_score
diag/future_target
diag/high_policy_low_evidence_rate
eval/success_rate
eval/final_distance
```

判断：

```text
E4 > E0：证据语义修正确有收益；
E2 校准提升但成功率不提升：说明策略耦合仍有问题；
E3 分数全局过高：弱负过轻；
E3 变保守：弱负过重。
```

---

## 阶段 2：证据 / 策略可达性分离

| 组别 | 设置 | 目的 |
|---|---|---|
| P0 | 单一分数驱动 actor | 对照 |
| P1 | evidence + policy 双头，actor 混合使用 | 初步分离 |
| P2 | actor 主要最大化 policy head | 主候选 |
| P3 | evidence 只训练/诊断/闭包，不直接驱动 actor | 最安全版本 |

本包对应：

```bash
python -m ecgcrl.train --config configs/stage0_baseline_no_anchor.yaml
python -m ecgcrl.train --config configs/stage2_policy_split_anchor.yaml
```

关键指标：

```text
diag/actor_policy_score
diag/actor_evidence_score
diag/actor_policy_minus_evidence
diag/high_policy_low_evidence_rate
eval/success_rate
```

判断：

```text
P2/P3 降低 high_policy_low_evidence_rate：分离有效；
分离后成功率下降：policy head 信号不足，需要校准；
单分数更好：当前分离过保守，需混合权重或 delayed split。
```

---

## 阶段 3：支持动作锚定实验

| 组别 | 设置 | 目的 |
|---|---|---|
| G0 | 无动作锚定 | 对照 |
| G1 | 常数动作锚定 | 验证动作外推 |
| G2 | `gamma^h` 证据加权动作锚定 | 主候选 |
| G3 | 证据加权锚定 + policy/evidence gap penalty | 稳定版本 |

本包主要参数：

```yaml
algo:
  action_anchor_mode: evidence_weighted
  action_anchor_coef: 1.0
  actor_evidence_guard_weight: 0.25
```

关键指标：

```text
actor_anchor_loss
actor_anchor_coef
actor_replay_action_mse
actor_policy_evidence_gap
eval/success_rate
```

判断：

```text
G1/G2 > G0：策略动作外推是瓶颈；
G2 > G1：证据强度加权有独立收益；
G3 更稳：actor 确实利用了 policy/evidence gap。
```

---

## 阶段 4：小预算在线校准

| 组别 | 设置 | 目的 |
|---|---|---|
| C0 | 无校准 | 对照 |
| C1 | 2% 预算，只记录不训练 | 验证高分失败是否真实存在 |
| C2 | 2% 预算 + policy-head 校准 loss | 主候选 |
| C3 | 5% 预算 + policy-head 校准 loss | 检查上限收益 |

本包对应：

```bash
python -m ecgcrl.train --config configs/stage3_online_calibration.yaml
```

关键指标：

```text
calibration/probes
calibration/success_rate
calibration/mean_selected_policy_score
calibration/mean_selected_evidence_score
calibration_loss
diag/high_policy_low_evidence_rate
eval/success_rate
```

判断：

```text
C1 高分失败多：问题真实；
C2 成功率提升且 high_score_failure 下降：校准有效；
C3 只略好：2% 预算足够；
C2 降低成功率：失败惩罚过强或目标选择过偏。
```

---

## 阶段 5：安全闭包

| 组别 | 设置 | 目的 |
|---|---|---|
| K0 | 无闭包 | 对照 |
| K1 | 同轨迹两段见证闭包 | smoke test |
| K2 | 重放随机见证点闭包 | 验证采样闭包 |
| K3 | 投影见证点闭包 | 验证 replay manifold 投影 |
| K4 | 在线校准 + 安全闭包 | 最终候选 |

本包对应：

```bash
python -m ecgcrl.train --config configs/stage4_safe_closure.yaml
```

闭包规则：

```text
只做单侧 lower-bound；
不从 critic 递归 bootstrap；
不直接驱动 actor；
只在 evidence/policy/calibration 稳定后打开。
```

关键指标：

```text
closure_loss
evidence_pos_score
diag/high_policy_low_evidence_rate
eval/success_rate
```

---

## 推荐论文主实验表

| 表 | 内容 |
|---|---|
| Table 1 | JaxGCRL 环境上 baseline vs ECG-CRL 成功率、最终距离、训练速度 |
| Table 2 | E0-E4 证据语义消融 |
| Table 3 | P0-P3 evidence/policy 分离消融 |
| Table 4 | G0-G3 动作锚定消融 |
| Table 5 | C0-C3 校准预算消融 |
| Table 6 | K0-K4 安全闭包后置实验 |

推荐图：

```text
Figure 1: evidence score vs policy score over training
Figure 2: high-policy-low-evidence rate over training
Figure 3: replay action vs actor action MSE
Figure 4: calibration selected target success rate
Figure 5: final success curves across seeds
```

---

## 失败与淘汰标准

停止或降级该主线的条件：

```text
强基线无法复现；
证据语义修正不改善任何校准指标；
动作锚定不降低 actor/replay action gap；
在线校准找不到系统性高分失败；
所有模块叠加后仍不优于 JaxGCRL CRL。
```

如果校准有效但成功率收益有限，可以把贡献调整为：

```text
一个诊断和安全校准框架，而不是强性能提升算法。
```
