# Stage 8 D16 1M Alignment Report

- Date: 2026-05-19
- Env: `arm_push_easy`
- Seed: 0
- Total env steps: 1,000,000
- Runs: 4 completed, 0 failed
- Logs converted: `metrics.csv`, `eval_curves.csv`
- Aggregates: `per_seed_summary.csv`, `grouped_summary.csv`, `metric_num_non_nan.csv`

## Baseline Equivalence

`Upstream_ScaledCRL_D16` and `ScaledCRL_base_D16` are aligned on the logged evaluator curve:

- final success_any: 0.0 vs 0.0
- best success_any: 0.25 vs 0.25
- AUC success: 0.069936 vs 0.069936
- final time_at_goal: 0.0 vs 0.0
- best time_at_goal: 249.9375 vs 249.9375

D16 is not worse than D4 on best evaluator signal in this lightweight seed-0 alignment.

## Ours D16 Summary

- `ScaledCRL_E3_D16`: completed without NaN; final success_any 0.1875; final time_at_goal 187.5; final policy_action_l2_to_replay_action 1.784405.
- `ScaledCRL_E4_D16`: completed without NaN; final success_any 0.1875; final time_at_goal 187.5; calibration_env_steps 4000, completed_env_steps 964256, budget ratio 0.004 <= configured 0.02.

## Diagnostics

E3 shows a modest decrease in policy_action_l2_to_replay_action over training, from 1.8827884 at epoch 0 to 1.784405 at epoch 4. E4 respects budget accounting, but its critic/calibration losses had large finite spikes during training, so E4 should not be expanded before tuning calibration weights or selector behavior.

## Decision

Stage 8 D16 passes the base-equivalence and no-NaN checks. For the next pilot, `ScaledCRL_E3_anchor` is the safer ours variant to expand first. `ScaledCRL_E4_calibration` should be kept as diagnostic/tuning only unless a smaller calibration loss/penalty setting is tested.
