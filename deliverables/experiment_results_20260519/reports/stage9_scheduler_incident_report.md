# Scheduler Incident Report

- Date: 2026-05-19
- Stage: `s09_d16_5M_ablation`
- Affected runs:
  - `ScaledCRL_base_D16_ant_big_maze_seed0_5000000`
  - `ScaledCRL_base_D16_ant_big_maze_seed1_5000000`
  - `ScaledCRL_base_D16_ant_big_maze_seed2_5000000`

## What Happened

The first `nohup` launcher process exited while leaving the first three training processes alive. A later `tmux` resume run only treated rows with `status=running` as live. One orphaned run had a live PID but `status=pending`, and two rows were restarted, causing duplicate seed0/seed1 processes to briefly write to the same stdout paths.

## Immediate Fix

The duplicate tmux-started seed0/seed1 processes were killed. The original three seed0/seed1/seed2 processes were left running and the manifest PID files were restored to their original live bash PIDs:

- seed0: `317928`
- seed1: `317929`
- seed2: `317931`

`scripts/scaled_crl/launch_matrix.py` was patched so `--resume` treats any row with a live `pid.txt` as running, including rows whose manifest status is stale or pending. A second bug was also fixed: rebuilt manifest rows now preserve the existing row status instead of resetting every non-completed row to `pending`.

After the patch:

- seed0 and seed1 were restarted cleanly and are tracked by current live PIDs.
- seed2 completed from the original orphaned process and was marked completed in `run_manifest.csv`.

## Data Integrity Note

The seed0/seed1 stdout files were reopened during the scheduler incident. They are being treated as restarted runs from the current clean PIDs. Seed2 completed successfully but should still be reviewed during aggregation because it was produced by the original orphaned process before the scheduler fix.
