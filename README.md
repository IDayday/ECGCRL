# ECG-CRL：证据校准的对比式目标条件强化学习

这个代码包实现了文档中的完整第一版算法：**Evidence-Calibrated Contrastive Goal-Conditioned RL, ECG-CRL**。它不是继续把 QRC 闭包作为主路径，而是在对比式目标条件 RL 的训练范式上加入四个机制：

1. **证据语义修正**：同轨迹未来状态是 `gamma^h` 的下界证据，不是精确标签；跨轨迹随机目标是弱负 / 未观测样本，不是严格不可达。
2. **证据可达性与策略可达性分离**：critic 输出两个头：`evidence_head` 和 `policy_head`。
3. **支持动作锚定**：actor 早期在同轨迹未来目标上向重放动作靠拢，默认使用 `gamma^h` 作为锚定权重。
4. **小预算在线校准**：可选地选择“高策略分数、低证据支撑或分数差距大”的目标进行短 rollout 探针，并只校准 policy head。

包内带一个轻量 2D PointReach 环境，便于先跑通算法和诊断指标。正式论文实验建议把 `ecgcrl/losses.py` 中的 loss 接入 JaxGCRL 的 CRL 主干。

## 当前仓库状态

截至 2026-05-19，主要实验已经迁到 Scaled CRL 接入版:

- 新服务器接手步骤: `docs/NEW_SERVER_QUICKSTART.md`
- 当前实验进度: `docs/CURRENT_EXPERIMENT_STATUS.md`
- 当前结果交付包: `deliverables/experiment_results_20260519/`
- Scaled CRL 改造版: `third_party/scaling_crl_ours/`
- 矩阵启动/监控/聚合脚本: `scripts/scaled_crl/`

当前有效结论以 Stage 8 为准: D4/D16 `arm_push_easy` 1M 对齐实验已完成，`ScaledCRL_base` 与 upstream 曲线对齐；E3 是下一轮 D16 扩展的优先候选。Stage 9 D16 5M 大矩阵发生调度/manifest 事故，不能用于方法比较，应从干净结果目录重启。

---

## 目录结构

```text
ecgcrl_code_package/
├── ecgcrl/
│   ├── agent.py                # ECG-CRL agent：actor、双 critic、优化器、更新逻辑
│   ├── losses.py               # 证据下界、弱负、policy head、动作锚定、校准、闭包 loss
│   ├── networks.py             # 纯 JAX MLP actor/critic，critic 双头输出
│   ├── replay_buffer.py        # 轨迹级 replay，保留同轨迹 future relabeling 语义
│   ├── calibration.py          # 高风险目标选择与在线探针
│   ├── closure.py              # 安全非递归闭包工具
│   ├── diagnostics.py          # 成功率、分数差距、高分低证据率等诊断
│   ├── train.py                # 训练入口
│   ├── evaluate.py             # 评估入口
│   ├── jaxgcrl_adapter.py      # 接入 JaxGCRL 的 batch 映射和说明
│   └── envs/point_reach.py     # 独立 smoke-test 环境
├── configs/                    # 分阶段实验配置
├── scripts/                    # 运行脚本
│   └── scaled_crl/             # Scaled CRL 矩阵启动、监控、聚合工具
├── third_party/scaling_crl_ours/# Scaled CRL 接入版，当前主实验入口
├── deliverables/               # 精简实验报告、表格和结果快照
├── docs/EXPERIMENT_PLAN.md     # 实验计划
├── docs/CURRENT_EXPERIMENT_STATUS.md
├── docs/NEW_SERVER_QUICKSTART.md
├── requirements.txt
├── environment.yml
└── pyproject.toml
```

---

## 环境配置

### 方案 A：Conda + CPU，最简单

```bash
cd ecgcrl_code_package
conda env create -f environment.yml
conda activate ecgcrl
pip install -e .
python -m pytest tests/smoke_test.py
```

### 方案 B：venv + CPU

```bash
cd ecgcrl_code_package
python3.10 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
python -m pytest tests/smoke_test.py
```

### 方案 C：Linux + NVIDIA GPU

JAX 的 GPU wheel 与 CUDA 版本强相关。建议先确认 CUDA：

```bash
nvcc --version
```

如果 CUDA 版本较新，可以使用 JAX 官方 CUDA 12 wheel：

```bash
cd ecgcrl_code_package
python3.10 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install "jax[cuda12]" -f https://storage.googleapis.com/jax-releases/jax_cuda_releases.html
pip install -r requirements.txt
pip install -e .
python - <<'PY'
import jax
print(jax.devices())
PY
```

如果你直接使用 JaxGCRL 作为主底座，请优先按 JaxGCRL 仓库的 `environment.yml` 或 README 安装；本包的 loss 和 replay 逻辑再迁移进去。

---

## 快速运行

```bash
cd ecgcrl_code_package
python -m ecgcrl.train --config configs/base_point.yaml \
  --set train.total_env_steps=10000 \
  --set train.eval_interval=2000 \
  --set train.output_dir=runs/demo_point

python -m ecgcrl.evaluate --run_dir runs/demo_point --episodes 20
```

或直接：

```bash
bash scripts/run_point_demo.sh
```

训练日志输出到：

```text
runs/demo_point/metrics.csv
runs/demo_point/config.resolved.yaml
runs/demo_point/checkpoint_final.pkl
```

---

## 算法实现对应关系

### 1. 下界证据

同轨迹样本 `(s_t, a_t, g=s_{t+h})` 的目标为：

```text
target = gamma^h
```

但 loss 不是硬回归，而是：

```text
max(0, target - evidence_score)^2
+ very_small_anchor * max(0, evidence_score - target)^2
```

这表示“至少存在一条 h 步路径”，而不是“真实最短距离精确等于 h”。

### 2. 弱负样本

跨轨迹 goal 只用于防止分数整体塌成全高：

```text
weak_neg_weight * max(0, evidence_score_neg - weak_neg_margin)^2
```

默认 `weak_neg_weight=0.10`，明显小于正证据权重。

### 3. 双头 critic

critic 输出两个 logit：

```text
head 0: evidence_logit  # replay evidence reachability
head 1: policy_logit    # current-policy reachability
```

策略更新默认最大化 `policy_head`，但加入 evidence guard：

```text
actor_objective = policy_score - guard * max(0, policy_score - evidence_score)^2
```

### 4. 支持动作锚定

默认 actor loss：

```text
actor_loss = - actor_objective
           + anchor_coef(t) * gamma^h * ||pi(s, g) - a_replay||^2
           + action_l2
```

锚定权重会随训练衰减，避免最终退化成纯行为克隆。

### 5. 在线校准

校准模块从 replay 中选取高风险目标：

```text
risk = policy_score - low_evidence_weight * evidence_score + gap_weight * (policy_score - evidence_score)
```

然后从 replay start state rollout 当前策略。成功样本和失败样本都只训练 `policy_head`，失败不写入 `evidence_head`，因此不会把目标判成全局不可达。

### 6. 安全闭包

闭包默认关闭。打开后也只执行：

```text
one-sided lower-bound correction
non-recursive
no direct actor driving
```

对应配置为 `configs/stage4_safe_closure.yaml`。

---

## 分阶段实验

最小矩阵：

```bash
bash scripts/run_ablation_matrix.sh
```

阶段含义：

| 配置 | 对应阶段 | 目的 |
|---|---|---|
| `stage0_baseline_no_anchor.yaml` | `CRL_default` | 纯 CRL 默认基线 |
| `stage1_evidence_semantics.yaml` | `E1_evidence_only` | 只打开证据语义 |
| `stage2_policy_split_anchor.yaml` | `E2_policy_split` | 只打开 evidence/policy 分离 |
| `stage3_anchor.yaml` | `E3_anchor` | 在 E2 上加入动作锚定 |
| `stage4_online_calibration.yaml` | `E4_calibration` | 在 E3 上加入 2% 预算校准 |
| `stage4_safe_closure.yaml` | `E5_safe_closure` | 在前面稳定后打开安全闭包 |

核心指标在 `metrics.csv`：

```text
eval/success_rate
eval/final_distance
diag/actor_policy_minus_evidence
diag/high_policy_low_evidence_rate
diag/replay_action_actor_action_mse
calibration/success_rate
critic_loss / actor_loss
```

---

## 接入 JaxGCRL 的建议

本包先给出独立可运行实现，便于确认机制。正式接入 JaxGCRL 时优先修改这些位置：

1. 在 CRL critic 网络增加两个 scalar head：`evidence_logit`、`policy_logit`。
2. 在 replay sampler 暴露：`obs`、`actions`、`future_goals`、`future_gaps`、`neg_goals`。
3. 用 `ecgcrl/losses.py` 的 `evidence_policy_critic_loss` 替代或叠加原 contrastive loss。
4. 在 actor update 中加入 `actor_loss` 的 policy-head objective、evidence guard、action anchor。
5. 若环境支持状态恢复，再加入 `calibration.py` 的小预算探针；若不支持，先把校准作为评估诊断模块。

`ecgcrl/jaxgcrl_adapter.py` 提供了 batch key 映射模板。

---

## 重要限制

1. 独立 PointReach 环境只用于 smoke test 和机制验证，不代表论文级 benchmark。
2. 当前闭包是保守版本，只使用同轨迹两段见证；跨轨迹投影闭包需要结合 JaxGCRL 环境和 replay manifold 另做候选投影。
3. 在线校准需要环境支持 `reset_to(state, goal)`；JaxGCRL/MJX 场景中应使用可恢复 pipeline state 或改成当前在线状态上的探针。
4. 当前实现不依赖 Flax/Optax，便于移植；如果追求速度，建议把网络和优化器替换为 JaxGCRL 原生 Haiku/Optax/训练循环。
