# Stage 7 E4 Online Calibration Smoke Report

Date: 2026-05-19

## Matrix

- env: `arm_push_easy`
- seed: 0
- depth: D4 actor / D4 critic
- total env steps: 100k
- methods: `ScaledCRL_E3_D4`, `ScaledCRL_E4_D4`
- retry method after logging fix: `ScaledCRL_E4_retry_D4`

## Status

- `ScaledCRL_E3_D4`: completed.
- first `ScaledCRL_E4_D4`: process completed, but monitor correctly marked it failed because event metrics used explicit `Array(nan)` on epochs without a new calibration event.
- `ScaledCRL_E4_retry_D4`: completed after fixing the logging to omit absent event metrics.

The failed first E4 run is retained in `failure_manifest.csv` with its minimal
reproduction command. Aggregation skips failed manifest rows and uses the retry.

## Eval Summary

| method | final env step | final success_rate | best success_rate | final time_at_goal | best time_at_goal | wall-clock |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ScaledCRL_E3_D4 | 99,200 | 0.0625 | 0.0625 | 62.5 | 62.5 | 235.86s |
| ScaledCRL_E4_retry_D4 | 84,928 | 0.0625 | 0.0625 | 62.5 | 62.5 | 289.40s |

E4 uses fewer regular training steps because calibration steps are counted
against the same total budget.

## Calibration Accounting

Final retry metrics:

- `regular_env_steps`: 83,328
- `calibration_env_steps`: 1,600
- `completed_env_steps`: 84,928
- configured budget: 2,000 env steps
- observed calibration budget ratio: 0.016
- `completed_env_steps <= total_env_steps`: true
- `calibration_env_steps <= configured budget`: true
- `calibration_event_count`: 2
- `calibration_success_count`: 4
- `calibration_failure_count`: 28
- `calibration_buffer_size`: 32
- `calibration_policy_loss`: 5.2774124 at final epoch

Calibration event rows are non-empty for the first two events. Later epochs had
no new event because the next 800-step probe would exceed the 2,000-step budget.

## Decision

Stage 7 passes after retry: calibration has real env interaction, counts those
steps in total, records event and cumulative metrics, and does not exceed the
configured budget. The short E4 smoke is not a performance win and has higher
wall-clock overhead, so E4 should stay optional until longer D16 evidence says
the calibration loss is worth the cost.
