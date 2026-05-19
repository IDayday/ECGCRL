# Stage 4 E1 Evidence Semantics Smoke Report

Date: 2026-05-19

## Matrix

- env: `arm_push_easy`
- seed: 0
- depth: D4 actor / D4 critic
- total env steps: 100k
- methods: `ScaledCRL_base_D4`, `ScaledCRL_E1_D4`
- launcher: `scripts/scaled_crl/launch_matrix.py`
- monitor: `scripts/scaled_crl/monitor_runs.py --until_all_finished`

## Status

Both runs completed. `failure_manifest.csv` is empty.

## Eval Summary

| method | final env steps | final success_rate | best success_rate | final time_at_goal | best time_at_goal | wall-clock |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ScaledCRL_base_D4 | 99,200 | 0.125 | 0.25 | 125.0 | 249.9375 | 232.89s |
| ScaledCRL_E1_D4 | 99,200 | 0.125 | 0.25 | 125.0 | 249.9375 | 231.66s |

No NaN/Inf was detected.

## Evidence Diagnostics

E1 logs the required evidence fields. At the final epoch:

- `evidence_pos_score`: -2.086621
- `evidence_neg_score`: -9.771414
- `evidence_score_gap`: 7.6847935
- `evidence_lower_bound_loss`: 1.4866378
- `weak_negative_loss`: 0.12777556
- `original_crl_loss`: 2.2981496
- `total_critic_loss`: 2.386017

The positive evidence score is consistently higher than the shuffled weak
negative score, and the auxiliary losses remain finite.

## Decision

Stage 4 passes. E1 does not perturb `ScaledCRL_base` in this smoke setting and
exposes the required evidence diagnostics. Proceed to E2 policy-score split.
