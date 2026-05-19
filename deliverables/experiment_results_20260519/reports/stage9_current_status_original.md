# Current Status

- Date: 2026-05-19
- Matrix: Stage 9 D16 5M ablation
- Env list: `ant_big_maze`, `ant_u4_maze`, `arm_push_hard`
- Methods: `ScaledCRL_base_D16`, `ScaledCRL_E1_D16`, `ScaledCRL_E2_D16`, `ScaledCRL_E3_D16`, `ScaledCRL_E4_D16`
- Seeds: 0, 1, 2
- Planned runs: 45
- Current state at last manual check: 1 completed, 3 running, 41 pending

## Completed Before This Matrix

- Stage 8 D4 1M: 6/6 completed, 0 failed.
- Stage 8 D16 1M: 4/4 completed, 0 failed.
- Base/upstream alignment passed for both D4 and D16 on `arm_push_easy`.

## Stage 9 Monitor

- Launcher tmux session: `scaled_crl_s09_launcher`
- Monitor tmux session: `scaled_crl_s09_monitor`
- Launcher log: `launcher_tmux.log`
- Monitor log: `monitor_tmux.log`
- Scheduler incident details: `scheduler_incident_report.md`

## Important Caveat

Stage 9 is running and must not be interpreted as passed yet. Results should only be judged after all runs are completed or failed and aggregation has been rerun.
