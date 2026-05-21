# JaxGCRL Official 10M Reproduction Report

Run root: `outputs/baseline_validity/jaxgcrl_official_10m_20260521_060241/`

## Summary

Six runs completed cleanly: `arm_push_easy` seeds 0,1,2 and `ant_big_maze` seeds 0,1,2.  Each seed used one GPU.  All runs requested `10,035,200` env steps and completed at `10,062,848` env steps, avoiding the official CRL step-rounding assertion seen in the earlier 10M attempt.

Completion gate: **pass**.

Performance-parity gate: **not passed**.  `ant_big_maze` remains essentially unsolved at this 10M configuration.  `arm_push_easy` completes, but no exact public JaxGCRL performance table for this env/scale is available in the local official docs; current metrics are not strong enough to claim parity.

## Files Modified

- `scripts/baseline_validity/launch_jaxgcrl_official_suite.sh`
- `scripts/baseline_validity/analyze_jaxgcrl_official_suite.py`
- `reports/baseline_validity/jaxgcrl_official_10m_20260521_060241_report.md`

No official JaxGCRL source file was modified in this pass.

## Config And Flags

- Official runner: `/root/remote/JaxGCRL/run.py`
- Agent: `crl`
- Envs: `arm_push_easy`, `ant_big_maze`
- Seeds: `0,1,2`
- GPU map: `arm_push_easy` -> GPUs `0,1,2`; `ant_big_maze` -> GPUs `3,4,5`
- Base target: `10,000,000`; aligned request: `10,035,200`; expected final: `10,062,848`
- Shared flags: `--num-evals 50 --num-envs 512 --num-eval-envs 256 --batch-size 256 --unroll-length 62 --min-replay-size 1000 --max-replay-size 10000 --discounting 0.99 --contrastive-loss-fn bwd_infonce --energy-fn norm --train-step-multiplier 1 --wandb-mode offline --no-log-wandb --visualization-interval 0`
- Env-specific episode length: `arm_push_easy=150` from official env recommendation; `ant_big_maze=1000`

## Commands Run

| command | status |
|---|---|
| `bash -n scripts/baseline_validity/launch_jaxgcrl_official_suite.sh` | success |
| `RUN_NOW=0 OUTPUT_ROOT=/tmp/jaxgcrl_suite_dryrun bash scripts/baseline_validity/launch_jaxgcrl_official_suite.sh dry-run` | success |
| `OUTPUT_ROOT=.../jaxgcrl_official_10m_20260521_060241 bash scripts/baseline_validity/launch_jaxgcrl_official_suite.sh launch` | success |
| `python scripts/baseline_validity/analyze_jaxgcrl_official_suite.py --root outputs/baseline_validity/jaxgcrl_official_10m_20260521_060241` | success |

Superseded attempts:

- `jaxgcrl_official_10m_20260521_054333` and `...054506`: launch wrapper did not survive process-group cleanup; no training result used.
- `jaxgcrl_official_10m_20260521_054614`: started successfully but was stopped because `arm_push_easy` was using the generic `episode_length=1000` rather than the official manipulation-env recommendation `150`; no result used.

## Output Paths

- Manifest: `outputs/baseline_validity/jaxgcrl_official_10m_20260521_060241/manifest.csv`
- Status: `outputs/baseline_validity/jaxgcrl_official_10m_20260521_060241/analysis/status.csv`
- Long metrics: `outputs/baseline_validity/jaxgcrl_official_10m_20260521_060241/analysis/metrics_long.csv`
- Per-run summary: `outputs/baseline_validity/jaxgcrl_official_10m_20260521_060241/analysis/per_run_summary.csv`
- Env summary: `outputs/baseline_validity/jaxgcrl_official_10m_20260521_060241/analysis/env_summary.csv`
- Markdown summary: `outputs/baseline_validity/jaxgcrl_official_10m_20260521_060241/analysis/report.md`
- Logs/checkpoints: each run directory contains `stdout.log`, `stderr.log`, `command.sh`, `workdir/runs/.../args.pkl`, and `workdir/runs/.../ckpt/final`
- Figures: none generated

## Key Results

| env | metric | last mean | last std | best mean | last-five mean |
|---|---|---:|---:|---:|---:|
| `ant_big_maze` | `eval/episode_success` | 0.0027 | 0.0038 | 0.0160 | 0.0035 |
| `ant_big_maze` | `eval/episode_success_any` | 0.0027 | 0.0038 | 0.0160 | 0.0035 |
| `ant_big_maze` | `eval/episode_success_easy` | 0.0273 | 0.0113 | 0.0627 | 0.0295 |
| `arm_push_easy` | `eval/episode_success` | 11.5480 | 2.1185 | 24.3933 | 12.7648 |
| `arm_push_easy` | `eval/episode_success_any` | 0.1340 | 0.0255 | 0.2177 | 0.1356 |
| `arm_push_easy` | `eval/episode_success_easy` | 115.0830 | 5.7049 | 136.4180 | 122.4795 |

Per-run `eval/episode_success`:

| env | seed | last | best | last-five |
|---|---:|---:|---:|---:|
| `ant_big_maze` | 0 | 0.008 | 0.020 | 0.004 |
| `ant_big_maze` | 1 | 0.000 | 0.016 | 0.0048 |
| `ant_big_maze` | 2 | 0.000 | 0.012 | 0.0016 |
| `arm_push_easy` | 0 | 13.703 | 39.438 | 18.4804 |
| `arm_push_easy` | 1 | 12.273 | 18.512 | 10.8258 |
| `arm_push_easy` | 2 | 8.668 | 15.230 | 8.9882 |

## Judgment

The main launch/evaluation blocker was not algorithmic; it was protocol plumbing:

- Official CRL floors training epochs and asserts final steps meet the request.  Requesting exactly `10,000,000` can fail; requesting the aligned `10,035,200` finishes at `10,062,848`.
- Detached launches needed `setsid` in this execution environment.
- `arm_push_easy` should use the official manipulation-env episode length `150`, not the generic `1000` train.sh example.

Best current judgment: training completion is now reliable for this suite, but the reproduced 10M CRL baseline does **not** demonstrate official-performance parity on the two selected environments.  The next gate for research claims remains closed until a stronger official-scale reproduction or a documented target-metric match is established.

References used for protocol interpretation:

- JaxGCRL official repository: https://github.com/MichalBortkiewicz/JaxGCRL
- JaxGCRL example training script: https://github.com/MichalBortkiewicz/JaxGCRL/blob/master/scripts/train.sh
- JaxGCRL manipulation env note: https://github.com/MichalBortkiewicz/JaxGCRL/blob/master/jaxgcrl/envs/manipulation/environment_descriptions.md
