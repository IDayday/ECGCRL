# Stage 6 E3 Action Anchor Smoke Report

Date: 2026-05-19

## Matrix

- env: `arm_push_easy`
- seed: 0
- depth: D4 actor / D4 critic
- total env steps: 100k
- methods: `ScaledCRL_base_D4`, `ScaledCRL_E1_D4`, `ScaledCRL_E2_D4`, `ScaledCRL_E3_D4`
- launcher dry-run: `dry_run_commands.txt`
- monitor: `monitor_runs.py --until_all_finished`

## Status

All four runs completed. `failure_manifest.csv` is empty and no NaN/Inf was
detected.

## Eval Summary

| method | final success_rate | best success_rate | final time_at_goal | best time_at_goal | wall-clock |
| --- | ---: | ---: | ---: | ---: | ---: |
| ScaledCRL_base_D4 | 0.125 | 0.25 | 125.0 | 249.9375 | 231.69s |
| ScaledCRL_E1_D4 | 0.125 | 0.25 | 125.0 | 249.9375 | 231.10s |
| ScaledCRL_E2_D4 | 0.0625 | 0.0625 | 62.5 | 62.5 | 234.25s |
| ScaledCRL_E3_D4 | 0.0625 | 0.0625 | 62.5 | 62.5 | 234.48s |

E3 is stable and has similar short-smoke eval behavior to E2. It does not
recover base performance in 100k, so later runs should treat E3 as a diagnostic
implementation pass, not yet a performance win.

## Anchor Diagnostics

At the final epoch:

- `action_anchor_loss`: 0.00172425
- `action_anchor_weight_mean`: 0.0038123
- `action_anchor_weight_max`: 0.02346738
- `policy_action_l2_to_replay_action`: 1.4911919
- `policy_action_l2_by_horizon`: 1.4463909
- `actor_loss_without_anchor`: 0.5375875
- `actor_loss_with_anchor`: 0.5376737

The anchor term is nonzero but small, as intended by the default weight 0.05.
`policy_action_l2_to_replay_action` decreased from epoch 0 (1.5483297) to the
final epoch (1.4911919), though it is not monotonic over this short run.

## Decision

Stage 6 passes the smoke criteria: no NaN, anchor diagnostics are populated,
the anchor term is finite/nonzero, and base/E1 remain intact. E2/E3 underperform
base in this 100k setting; before larger ablations, consider lowering
`algo_policy_score_weight` or running a short E3 variant with weaker policy-score
loss to decouple policy head instability from the action-anchor test.
