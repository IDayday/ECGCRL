# Phase 0 Protocol Audit

## Scope

This audit covers the local ECGCRL wrapper in this repository and the adjacent JaxGCRL checkout at `/root/remote/JaxGCRL`. It does not claim that current local runs are a full Scaled CRL/SOTA protocol.

## 1. Training Entry And Config

- Local ECGCRL entry: `python -m ecgcrl.train`.
- Main training loop: `ecgcrl/train.py`.
- Config dataclasses: `ecgcrl/config.py`.
- YAML configs: `configs/*.yaml` and env overrides in `configs/envs/*.yaml`.
- JaxGCRL adapter: `ecgcrl/envs/jaxgcrl_adapter.py`.
- Native fast path: `ecgcrl/fast_jaxgcrl.py`, but Phase 1 diagnostics are implemented on the standard `ecgcrl.train` path first.

Key local defaults:

| Field | Local default / location |
|---|---|
| env name | `configs/base_point.yaml`, default `point_reach` |
| seed | `train.seed`, default `0` |
| total env steps | `train.total_env_steps`, base point default `50_000` |
| batch size | `train.batch_size`, default `256` |
| num envs | `env.num_envs` / `env.parallel_envs`, default `1` |
| replay size | `train.replay_capacity`, default `1_000_000` |
| update schedule | `train.update_schedule=per_env_step` |
| UTD proxy | `active_envs * train.updates_per_step`, capped by `max_updates_per_step` if set |
| eval interval | `train.eval_interval`, base point default `5_000` |
| eval metrics | `eval/success_rate`, `eval/final_distance`, `eval/episode_length`, `eval/time_near_goal` |

Current minimal runnable commands:

```bash
python -m ecgcrl.train --config configs/base_point.yaml \
  --set train.total_env_steps=10000 \
  --set train.eval_interval=2000 \
  --set train.output_dir=runs/demo_point

python -m ecgcrl.train --config configs/stage0_baseline_no_anchor.yaml \
  --set env.name=arm_push_easy \
  --set env.episode_length=150 \
  --set env.max_episode_steps=150 \
  --set train.total_env_steps=100000 \
  --enable_e2e_diagnostics \
  --diag_probe_enable \
  --diag_object_metrics_enable
```

## 2. Scaled CRL Configuration Status

Local ECGCRL networks (`ecgcrl/networks.py`) are simple pure-JAX MLPs:

- residual connections: not implemented locally.
- LayerNorm: not implemented locally.
- activation: default ReLU in `mlp_apply`; not Swish.
- actor/critic depth: controlled only by `network.hidden_dims`; no separate `actor_depth` / `critic_depth`.
- actor/critic skip connections: not present; equivalent to residual disabled.

Adjacent JaxGCRL CRL (`/root/remote/JaxGCRL/jaxgcrl/agents/crl`) differs:

- `skip_connections` default is `4`; `0` means residual disabled.
- `use_relu=False` means Swish is used.
- `use_ln=False` by default, although LayerNorm is supported in the encoder.
- `n_hidden` default is `2`, passed as `network_depth`.
- default run config is much larger: `total_env_steps=50_000_000`, `num_envs=256`, `num_eval_envs=256`.
- CRL default replay is `max_replay_size=10000`, `min_replay_size=1000`, `batch_size=256`, `unroll_length=62`.
- JaxGCRL logs a UTD-style value in `run.py`; with `episode_length=1001`, `batch_size=256`, `unroll_length=62`, and multiplier `1`, this is roughly `1:16`.

Manipulation notes in JaxGCRL state that arm manipulation often used LayerNorm, max replay 10k, batch 128, unroll length equal to episode length, and train step multiplier 64, giving about `1:2` UTD. The current local ECGCRL configs are therefore reduced protocol, not strong Scaled CRL.

## 3. Existing E1 / E3 / E4

E1 evidence semantics:

- Config: `configs/stage1_evidence_semantics.yaml`.
- Loss: `ecgcrl/losses.py::evidence_policy_critic_loss`.
- Same-trajectory future labels use lower-bound evidence semantics via `evidence_lower_bound_loss`.
- Weak negatives are controlled by `weak_negative_weight` / `weak_neg_weight`.
- Existing metrics include evidence/policy scores and score gaps, previously logged unconditionally.

E3 action anchor:

- Config: `configs/stage3_anchor.yaml`.
- Loss: `ecgcrl/losses.py::actor_loss`.
- Anchor mode defaults to `evidence_weighted`.
- Coefficient default is `action_anchor_weight=1.0`, decayed by `action_anchor_decay_steps=250000` with floor `anchor_min_coef=0.05`.
- This is a weak actor regularizer on replay actions, not a full support-constrained actor.

E4 calibration:

- Config: `configs/stage4_online_calibration.yaml`.
- Probe code: `ecgcrl/calibration.py`.
- Probe labels go into `CalibrationBuffer` and train only the policy head in `evidence_policy_critic_loss`.
- Failure is not used as evidence-head negative, which matches the safety rule.
- Loss spikes remain plausible because calibration labels are inserted online with nonzero `calibration_loss_weight`; Stage A should treat this as logging-only or policy-head-only evidence, not as proof for evidence penalties.

## 4. Stage 9 / Manifest Risks

Relevant scripts:

- `scripts/launch_parallel_matrix.py`
- `scripts/s03_postprocess.py`

Risks recorded:

- Launcher writes multiple manifest files repeatedly while jobs run. A crash or interrupted write can leave partial manifests.
- `command_manifest.txt` stores raw command strings; postprocess uses text search to detect deprecated configs.
- Job stdout/stderr are redirected into `_launcher_logs`, which is good, but subprocess aggregation happens after all jobs and can fail even if training jobs completed.
- There is no atomic write/rename for manifest CSVs.
- Failure manifests only include rows with `status=failed`; incomplete or killed jobs need explicit status audit.

Minimal fix recommendation:

- Write manifests through a temporary file and atomic rename.
- Record launcher heartbeat timestamp.
- Treat `running` rows older than a timeout as incomplete in postprocess.
- Keep stdout redirection as-is, but ensure analysis scripts never parse mixed stdout as CSV.

## 5. Evaluation Metrics

Current local evaluation is not only final success:

- per-eval metrics: success, final distance, episode length, time near goal.
- summary metrics: final last-k success, AUC success, final last-k time near goal, best success/final distance.

Missing before Phase 1:

- score-success calibration bins.
- ECE.
- high-score rollout probe artifact rows.
- support/action-distance artifact rows.
- arm push contact/object progress proxies.

## Baseline Trust Status

The current baseline is useful for diagnostics and smoke tests, but not trustworthy as a strong SOTA/Scaled CRL baseline. The local ECGCRL path lacks residual connections, LayerNorm, Swish, and strong JaxGCRL scale. Stage A conclusions must be framed as diagnostic evidence about the current implementation/protocol unless repeated under strong JaxGCRL settings.

## Reduced Protocol Gap

| Dimension | Current local ECGCRL | Strong JaxGCRL direction |
|---|---|---|
| total steps | 50k defaults, Stage A 100k/1M planned | 50M default; hard envs often 5M-50M+ |
| num envs | 1 by default | 256 default |
| architecture | ReLU MLP, no LN/residual | Swish, skip connections, optional LN |
| replay | Python trajectory replay, 1M capacity | JAX replay queue, 10k episode-time capacity |
| diagnostics | now flag-gated V0 | should later be ported to fast/strong path |

## Must Fix Before Phase 1 Gate

- Diagnostics must be disabled by default.
- Diagnostics must not alter actor/critic losses or replay sampling.
- The training CLI must expose the E2E diagnostic flags.
- Score bins, ECE, support distance, probe rows, and object progress artifacts must be written when enabled.
- `arm_push_easy` and `arm_push_hard` must be routable through the environment registry for smoke.
