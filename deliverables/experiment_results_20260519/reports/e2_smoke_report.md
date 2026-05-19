# Stage 5 E2 Policy-Score Split Smoke Report

Date: 2026-05-19

## Matrix

- env: `arm_push_easy`
- seed: 0
- depth: D4 actor / D4 critic
- total env steps: 100k
- methods: `ScaledCRL_base_D4`, `ScaledCRL_E1_D4`, `ScaledCRL_E2_D4`
- launcher dry-run: `dry_run_commands.txt`
- monitor: `monitor_runs.py --until_all_finished`

## Status

All three runs completed. `failure_manifest.csv` is empty and no NaN/Inf was
detected.

## Eval Summary

| method | final success_rate | best success_rate | final time_at_goal | best time_at_goal | wall-clock |
| --- | ---: | ---: | ---: | ---: | ---: |
| ScaledCRL_base_D4 | 0.125 | 0.25 | 125.0 | 249.9375 | 234.45s |
| ScaledCRL_E1_D4 | 0.125 | 0.25 | 125.0 | 249.9375 | 233.06s |
| ScaledCRL_E2_D4 | 0.0625 | 0.0625 | 62.5 | 62.5 | 235.10s |

E2 is stable but weaker than base/E1 in this short smoke. This is not treated as
a performance conclusion because the purpose here is implementation correctness.

## Policy-Score Diagnostics

The actor is using the policy score head, not the evidence score. At final epoch:

- `actor_evidence_score`: -4.168153
- `actor_policy_score`: -3.4860358
- `policy_score`: -3.5439048
- `evidence_score`: -3.6007147
- `score_gap`: -0.05681003
- `policy_score_loss`: 1.0024807
- `score_gap_penalty`: 0.8595587

The policy score head output is distinct from evidence score and is logged in
`metrics.csv`; `policy_score_loss` decreased sharply from the first epoch.

## Decision

Stage 5 passes the smoke criteria: no NaN, policy head shapes/tests pass, actor
uses policy score, and base/E1 remain intact. The E2 loss scale is fairly large
early in training, so later ablations should consider a smaller
`algo_policy_score_weight` if E2/E3 underperform.
