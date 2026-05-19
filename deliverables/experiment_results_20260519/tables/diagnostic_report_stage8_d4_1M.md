# Diagnostic Report

- metrics rows: 30
- per-seed rows: 6
- grouped rows: 6
- success_rate maps to upstream `eval/episode_success_any`.
- time_at_goal maps to upstream `eval/episode_success`; these are accumulated episode metric values, not success rates.
- Missing metrics are emitted as NaN and counted in `metric_num_non_nan.csv`.
