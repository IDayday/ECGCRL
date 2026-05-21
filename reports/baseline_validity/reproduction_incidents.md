# Baseline Reproduction Incidents

## official-crl-1m-seed0 attempt 1

- Command: `RUN_NOW=1 bash scripts/baseline_validity/run_arm_push_easy_baseline_ladder.sh official-crl-1m-seed0`
- Output directory: `outputs/baseline_validity/reproduction/official_crl_1m_seed0/`
- Status: failed after training start, during the first evaluation pass.
- Error: `KeyError: 'dist'` in `/root/remote/JaxGCRL/jaxgcrl/utils/evaluator.py`.
- Interpretation: evaluation/logging compatibility issue for `arm_push_easy`; not evidence of algorithmic failure.
- Remediation: patched the official evaluator to skip absent eval metric keys. This does not change training loss, actor extraction, replay, optimizer state, environment dynamics, or any ECGCRL diagnostic/method behavior.

The failed logs are preserved under `outputs/baseline_validity/reproduction/official_crl_1m_seed0_failed_dist_metric/`.

## official-crl-1m-seed0 attempt 2

- Command: `RUN_NOW=1 bash scripts/baseline_validity/run_arm_push_easy_baseline_ladder.sh official-crl-1m-seed0`
- Output directory: `outputs/baseline_validity/reproduction/official_crl_1m_seed0/`, later preserved as `outputs/baseline_validity/reproduction/official_crl_1m_seed0_interrupted_render/`
- Status: interrupted after reaching `step: 634880`; no completed metric row was printed.
- Issue: first-epoch HTML rendering path stalled after `actor input shape: (1, 21)`.
- Interpretation: output/rendering overhead issue; not evidence of algorithmic failure.
- Remediation: patched `/root/remote/JaxGCRL/jaxgcrl/agents/crl/crl.py` so `visualization_interval=0` disables rendering, and updated the ladder command to pass `--visualization-interval 0`.

## official-crl-1m-seed0 attempt 3

- Command: `RUN_NOW=1 bash scripts/baseline_validity/run_arm_push_easy_baseline_ladder.sh official-crl-1m-seed0`
- Output directory: `outputs/baseline_validity/reproduction/official_crl_1m_seed0/`, later preserved as `outputs/baseline_validity/reproduction/official_crl_1m_seed0_failed_return_params/`
- Status: completed all five eval points through `total steps: 1015808`, then failed during return/final-save.
- Error: `UnboundLocalError: local variable 'params' referenced before assignment` in `/root/remote/JaxGCRL/jaxgcrl/agents/crl/crl.py`.
- Interpretation: final artifact-save return bug when checkpointing is disabled; metrics are usable as a reduced 1M reproduction signal, but the command did not cleanly complete.
- Remediation: patched `/root/remote/JaxGCRL/jaxgcrl/agents/crl/crl.py` to return final `(alpha, actor, critic)` params regardless of checkpointing.

## official-crl-10m-seed0 attempt 1

- Command: `RUN_NOW=1 bash scripts/baseline_validity/run_arm_push_easy_baseline_ladder.sh official-crl-10m-seed0`
- Output directory: `outputs/baseline_validity/reproduction/official_crl_10m_seed0/`
- Status: produced 20 eval points through `step: 9427968`, then exited with `AssertionError` because `total_steps < total_env_steps`.
- Error: upstream training loop floors `num_training_steps_per_epoch`; with `total_env_steps=10000000` and `num_evals=20`, the realized final step was below the requested target.
- Key metric snapshot: `eval/episode_success` last `16.938`, best `183.477`, mean over 20 eval points `63.26875`, last-five mean `38.7344`.
- Interpretation: this is not a clean official performance reproduction. It is an incomplete official-like 10M attempt and must not be used for SOTA or failure claims.
- Remediation needed: rerun with a rounded step target or epoch/eval schedule that cleanly satisfies the upstream assertion, then repeat seeds before any public-performance conclusion.
