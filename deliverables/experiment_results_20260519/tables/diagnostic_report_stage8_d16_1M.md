# Diagnostic Report

- metrics rows: 20
- per-seed rows: 4
- grouped rows: 4
- success_rate maps to upstream `eval/episode_success_any`.
- time_at_goal maps to upstream `eval/episode_success`; these are accumulated episode metric values, not success rates.
- Missing metrics are emitted as NaN and counted in `metric_num_non_nan.csv`.
