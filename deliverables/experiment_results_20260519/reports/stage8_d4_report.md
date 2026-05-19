# Stage 8 D4 1M Alignment Report

- Date: 2026-05-19
- Env: `arm_push_easy`
- Seed: 0
- Total env steps: 1,000,000
- Runs: 6 completed, 0 failed
- Logs converted: `metrics.csv`, `eval_curves.csv`
- Aggregates: `per_seed_summary.csv`, `grouped_summary.csv`, `metric_num_non_nan.csv`

## Baseline Equivalence

`Upstream_ScaledCRL_D4` and `ScaledCRL_base_D4` are aligned on the logged evaluator curve:

- final success_any: 0.0 vs 0.0
- best success_any: 0.25 vs 0.25
- AUC success: 0.069936 vs 0.069936
- final time_at_goal: 0.0 vs 0.0
- best time_at_goal: 249.9375 vs 249.9375

This supports continuing Stage 8 D16 without changing the base implementation.

## Ours D4 Summary

- `ScaledCRL_E1_D4`: no NaN; evidence gap logged; final success_any 0.0, best 0.25.
- `ScaledCRL_E2_D4`: no NaN; actor uses policy score; final success_any 0.1875, best 0.1875.
- `ScaledCRL_E3_D4`: no NaN; anchor diagnostics logged; final success_any 0.1875, best 0.1875; final policy_action_l2_to_replay_action 1.8011228.
- `ScaledCRL_E4_D4`: no NaN; calibration diagnostics logged; final success_any 0.1875, best 0.1875; final calibration_env_steps 4000, completed_env_steps 964256, budget ratio 0.004 <= configured 0.02.

## Notes

The seed-0 final metric favors E2/E3/E4 over base, but AUC success is slightly lower than base/upstream because early evaluator points are weaker. Treat this as a stability/pass signal rather than a performance claim.
