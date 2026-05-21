# JaxGCRL Strict Official Suite Launch Report

Date: 2026-05-21 Asia/Shanghai

## Scope

This report covers the strict-official rerun launch for:

- `arm_push_easy`, seeds `1 2 3`
- `ant_big_maze`, seeds `1 2 3`

Only launcher, analysis, and reporting files were changed. Official JaxGCRL training logic was not modified.

## Files Modified

- `scripts/baseline_validity/launch_jaxgcrl_strict_official_suite.sh`
- `scripts/baseline_validity/analyze_jaxgcrl_official_suite.py`
- `reports/baseline_validity/jaxgcrl_strict_official_20260521_0712_launch_report.md`

The JaxGCRL checkout at `/root/remote/JaxGCRL` was not edited in this launch.

## Config Sources

- `arm_push_easy`: official manipulation environment guidance in `/root/remote/JaxGCRL/jaxgcrl/envs/manipulation/environment_descriptions.md`.
- `ant_big_maze`: JaxGCRL ICLR 2025 data-rich setting for the reported Ant Big Maze result, plus official repo/paper defaults for implementation fields.

## Effective Run Config

| env | profile | seeds | GPUs | target env steps | requested env steps | expected final env steps |
|---|---|---:|---|---:|---:|---:|
| `arm_push_easy` | `manipulation_doc` | `1,2,3` | `3,4,5` queued | 50000000 | 53785600 | 53798400 |
| `ant_big_maze` | `paper_data_rich_large` | `1,2,3` | `3,4,5` queued | 300000000 | 302592000 | 302647296 |

`requested env steps` is intentionally higher than the official target because the current official training loop floors epochs. The launcher aligns the observed final count to be at least the official target.

Key per-env flags:

| env | num_envs | episode_length | unroll | batch | batch fallback | train_step_multiplier | loss | energy | h_dim | n_hidden | LN |
|---|---:|---:|---:|---:|---|---:|---|---|---:|---:|---|
| `arm_push_easy` | 256 | 150 | 150 | 128 | `128:64:32` | 64 | `fwd_infonce` | `norm` | 256 | 2 | yes |
| `ant_big_maze` | 1024 | 1000 | 62 | 256 | `256:128:64` | 1 | `fwd_infonce` | `l2` | 1024 | 4 | yes |

Batch fallback is enabled only for OOM-style failures.

## Commands Run

All commands below succeeded unless noted.

- `git status --short`
- `git -C /root/remote/JaxGCRL status --short`
- `source /root/anaconda3/etc/profile.d/conda.sh && conda activate scaling-crl && PYTHONPATH=/root/remote/JaxGCRL python /root/remote/JaxGCRL/run.py crl --help | rg ...`
- `bash -n scripts/baseline_validity/launch_jaxgcrl_strict_official_suite.sh`
- `RUN_NOW=0 OUTPUT_ROOT=/tmp/jaxgcrl_strict_official_dryrun bash scripts/baseline_validity/launch_jaxgcrl_strict_official_suite.sh dry-run`
- `OUTPUT_ROOT=/root/remote/ECGCRL/outputs/baseline_validity/jaxgcrl_strict_official_20260521_0712 bash scripts/baseline_validity/launch_jaxgcrl_strict_official_suite.sh launch`
- `OUTPUT_ROOT=/root/remote/ECGCRL/outputs/baseline_validity/jaxgcrl_strict_official_20260521_0712 bash scripts/baseline_validity/launch_jaxgcrl_strict_official_suite.sh status`
- `python -m py_compile scripts/baseline_validity/analyze_jaxgcrl_official_suite.py`
- `python scripts/baseline_validity/analyze_jaxgcrl_official_suite.py --root outputs/baseline_validity/jaxgcrl_strict_official_20260521_0712`

One intermediate dry-run failed before launch due to a launcher quoting bug in `append_manifest`; it was fixed before any strict training was started.

## Output Paths

- Suite root: `outputs/baseline_validity/jaxgcrl_strict_official_20260521_0712/`
- Manifest: `outputs/baseline_validity/jaxgcrl_strict_official_20260521_0712/manifest.csv`
- Scheduler logs:
  - `outputs/baseline_validity/jaxgcrl_strict_official_20260521_0712/scheduler.stdout.log`
  - `outputs/baseline_validity/jaxgcrl_strict_official_20260521_0712/scheduler.stderr.log`
  - `outputs/baseline_validity/jaxgcrl_strict_official_20260521_0712/scheduler.worker*.stdout.log`
  - `outputs/baseline_validity/jaxgcrl_strict_official_20260521_0712/scheduler.worker*.stderr.log`
- Per-run logs: `outputs/baseline_validity/jaxgcrl_strict_official_20260521_0712/<run_id>/stdout.log` and `stderr.log`
- Analysis tables:
  - `outputs/baseline_validity/jaxgcrl_strict_official_20260521_0712/analysis/status.csv`
  - `outputs/baseline_validity/jaxgcrl_strict_official_20260521_0712/analysis/metrics_long.csv`
  - `outputs/baseline_validity/jaxgcrl_strict_official_20260521_0712/analysis/per_run_summary.csv`
  - `outputs/baseline_validity/jaxgcrl_strict_official_20260521_0712/analysis/env_summary.csv`
  - `outputs/baseline_validity/jaxgcrl_strict_official_20260521_0712/analysis/report.md`
- Figures: none yet.

## Current Status At Launch Check

Scheduler PID: `873135`

Initial running jobs:

- `arm_push_easy` seed 1, GPU 3, batch 128
- `ant_big_maze` seed 1, GPU 4, batch 256
- `arm_push_easy` seed 2, GPU 5, batch 128

Queued jobs:

- `ant_big_maze` seed 2, GPU 3
- `arm_push_easy` seed 3, GPU 4
- `ant_big_maze` seed 3, GPU 5

Initial logs show all three running jobs accepted their strict configs and entered JAX/Brax initialization or training. No OOM fallback had triggered at the time this report was written.

The two first-wave `arm_push_easy` jobs emitted the first eval/training metrics at `step: 307200`, confirming that the training loop and evaluator are running under the strict manipulation config. `ant_big_maze` seed 1 was still running under batch 256 with no OOM or traceback at the latest launch check.

## Current Judgment

The likely core issue in the earlier reproduction was a configuration and scale mismatch: the previous 10M light run did not match the data-rich Ant Big Maze reported setting, and the arm task did not use the official manipulation high-update configuration. This launch fixes that by using per-environment official profiles.

The final performance gate has not passed yet because training is still running and no completed eval table exists. The launch/config gate passes: strict configs are parsed by official JaxGCRL, two arm runs have emitted first metrics, jobs are running on isolated GPUs, and the remaining seeds are queued without sharing GPUs.
