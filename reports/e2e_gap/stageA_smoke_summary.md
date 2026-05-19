# Stage A Smoke Summary

## Status

This is a Phase 1 debug smoke summary, not the final 100k Stage A smoke. The 100k command is generated in `scripts/e2e_gap/run_stageA_smoke.sh`; the completed arm run here used 64 env steps only to validate JaxGCRL/MJX adapter, diagnostics logging, and object metric extraction.

## Commands Run

| Command | Status |
|---|---|
| `python -m compileall ecgcrl scripts/e2e_gap tests` | PASS |
| `pytest -q ...` | FAIL: `pytest` not installed in default `urlb` env |
| `python -m pytest ...` | FAIL: `jax`/`pytest` missing in default `urlb` env |
| `conda run -n gcrlo python -m pytest -q tests/test_e2e_diagnostics.py tests/test_env_registry.py` | PASS, 7 tests |
| `conda run -n gcrlo python -m pytest -q tests/smoke_test.py` | PASS, 6 tests |
| `conda run -n gcrlo python scripts/inspect_env_backend.py --env arm_push_easy ...` | PASS |
| PointReach diagnostics smoke to `/tmp/ecgcrl_diag_smoke` | PASS |
| `arm_push_easy` diagnostics debug to `/tmp/ecgcrl_arm_debug` | PASS |

## Artifacts

| Artifact | Path |
|---|---|
| Phase 0 audit | `reports/e2e_gap/phase0_protocol_audit.md` |
| Stage A smoke script | `scripts/e2e_gap/run_stageA_smoke.sh` |
| Stage A diagnostic script | `scripts/e2e_gap/run_stageA_diagnostics.sh` |
| Stage A analysis script | `scripts/e2e_gap/analyze_stageA.py` |
| Point diagnostics artifacts | `/tmp/ecgcrl_diag_artifacts` |
| Arm debug train logs | `/tmp/ecgcrl_arm_debug/metrics.csv`, `/tmp/ecgcrl_arm_debug/summary.csv` |
| Arm debug diagnostics | `/tmp/ecgcrl_arm_diag/score_bins.csv`, `/tmp/ecgcrl_arm_diag/probe_results.csv`, `/tmp/ecgcrl_arm_diag/object_metrics.csv` |
| Backend inspect | `outputs/e2e_gap/env_inspect/arm_push_easy_jaxgcrl.json` |

## Diagnostics Recorded

- Q/action gap: yes.
- `policy_action_l2_to_replay_action`: yes.
- support distance and support violation rate: yes.
- score bins and ECE: yes.
- high-score probe rows: yes.
- arm object/contact proxy metrics: yes.
- NaN/loss spike in short debug: none observed; actor and critic losses remained finite.
- Diagnostics disabled path: covered by `test_train_diagnostics_disabled_keeps_diag_artifacts_off`.

## Arm Push Debug Numbers

These numbers are from the 64-step debug run and are not research evidence.

| Metric | Value |
|---|---:|
| final last-k success | 0.25 |
| best success | 0.5 |
| AUC success | 0.375 |
| high_score_failure_rate | 0.0 |
| ECE | 0.4800 |
| Q_replay_action - Q_policy_action | -0.000112 |
| abs score action gap | 0.001149 |
| policy action L2 to replay action | 0.7084 |
| support violation rate | 0.25 |
| proxy contact frequency | 0.0 |
| object goal distance improvement | 0.001063 |
| wrong direction push rate | 0.0 |

## Gate

- Phase 1 implementation smoke: PASS.
- Stage A 100k smoke: NOT YET PASSED in this turn; script is ready and defaults to 100k.
- Phase B freeze-critic actor extraction: NO-GO until Stage A 100k/1M diagnostics produce stable evidence.
