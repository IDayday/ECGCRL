
# Baseline Reproduction Plan

## Execution Environment

- Official source: `/root/remote/JaxGCRL`, commit `5b6d5d772c834a8269f492d9fe99df13339882aa`.
- Execution conda env: `scaling-crl`.
- Local compatibility deviation: JAX/JAXLIB `0.4.23+cuda11.cudnn86` instead of official package-declared CUDA12/JAX 0.4.25.
- Output root: `outputs/baseline_validity/reproduction/`.

## Ladder

L0 debug:

- Official JaxGCRL `arm_push_easy` env smoke only.

L1 reduced controlled:

- Official JaxGCRL CRL, `arm_push_easy`, 1M, seed 0.
- Then 1M seeds 0,1,2 only if seed0 has sane logs.

L2 official-like:

- Official JaxGCRL CRL, `arm_push_easy`, 10M, seeds 0,1,2.
- If feasible: 50M seeds 0,1,2.

L3 scaled:

- Local Scaled CRL upstream D16/D64, 10M seed0 first.
- If throughput allows: D64 50M/100M seeds 0,1,2.

## Immediate Safe Run

Run only:

```bash
RUN_NOW=1 bash scripts/baseline_validity/run_arm_push_easy_baseline_ladder.sh official-crl-1m-seed0
```

Estimated wall time: first run may spend several minutes compiling MJX/XLA. A 1M run is expected to be in the low tens of minutes on an RTX 3090, but this must be measured from logs before launching additional seeds.

CLI note: in the current `tyro` version inside `scaling-crl`, run-level options must appear before the `crl` subcommand and CRL-agent options after it. This is a command-line compatibility adjustment only; it does not change the algorithm.

Evaluator/output compatibility note: the first official 1M attempt failed at evaluation with `KeyError: 'dist'` because `arm_push_easy` did not emit that metric key. `/root/remote/JaxGCRL/jaxgcrl/utils/evaluator.py` was patched to aggregate only metric keys present in `eval_metrics.episode_metrics`. The second attempt passed that point but stalled in first-epoch HTML rendering, so `/root/remote/JaxGCRL/jaxgcrl/agents/crl/crl.py` now treats `visualization_interval=0` as render-disabled and the ladder command sets `--visualization-interval 0`. The third attempt completed all five 1M eval points but failed during final model-save return because upstream only assigned `params` inside the checkpoint branch; `/root/remote/JaxGCRL/jaxgcrl/agents/crl/crl.py` now returns final params regardless of checkpointing. These are logging/output/final-save changes only and must be reported with the run; no training losses or diagnostics are enabled.

## Required Logged Metrics

- `eval/episode_success` as near-goal time proxy.
- `eval/episode_success_any`.
- `training/sps`.
- actor/critic/entropy losses from stdout.
- last-five-eval near-goal time via `analyze_baseline_ladder.py`.

No diagnostics are enabled in the baseline run.
