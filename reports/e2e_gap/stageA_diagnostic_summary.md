# Stage A Diagnostic Summary

## 1. Baseline Protocol Status

The full Stage A diagnostic matrix has not been run yet. Scripts are generated and diagnostics are smoke-tested. Current completed runs are short debug runs only.

Current status:

- `arm_push_easy` routes through the JaxGCRL adapter.
- Logging uses CSV/JSONL artifacts, not wandb.
- V0 diagnostics are flag-gated and default off.
- Diagnostics do not modify actor loss, critic loss, or replay sampling.
- Current local ECGCRL protocol is reduced, not strong Scaled CRL.

## 2. Main Performance

Debug-only arm_push_easy result:

| env | steps | seed | final_success | best_success | AUC_success | last-k time_at_goal |
|---|---:|---:|---:|---:|---:|---:|
| arm_push_easy | 64 | 0 | 0.25 | 0.5 | 0.375 | 0.015625 |

These values are only smoke signals and must not be used as research conclusions.

## 3. Evidence-To-Execution Diagnostics

Debug-only arm_push_easy result:

| metric | value |
|---|---:|
| high_score_failure_rate | 0.0 |
| ECE | 0.4800 |
| Q_replay_action - Q_policy_action | -0.000112 |
| abs score action gap | 0.001149 |
| policy_action_l2_to_replay_action | 0.7084 |
| support_distance | 0.7084 |
| support_violation_rate | 0.25 |

## 4. Manipulation Diagnostics

Debug-only arm_push_easy result:

| metric | value |
|---|---:|
| proxy_contact_frequency | 0.0 |
| object_goal_distance_improvement | 0.001063 |
| object_displacement_toward_goal | 0.001063 |
| wrong_direction_push_rate | 0.0 |

## 5. Core Problem Classification

No core problem classification yet. The completed run is too short and many probe successes come from replay reset states already near goals.

Stage A will classify using:

- CASE 1: high-score failure plus high action support distance.
- CASE 2: high-score failure plus poor object/contact progress.
- CASE 3: low evidence/executable scores and eval goals outside replay support.
- CASE 4: topology/stitching or Euclidean shortcut mismatch.
- CASE 5: score-success calibrated and support OK but performance low, implying protocol/eval/horizon issue.

## 6. Go/No-Go For Phase 2

NO-GO. Do not implement freeze-critic actor extraction until `scripts/e2e_gap/run_stageA_smoke.sh` completes at 100k and the Stage A 1M diagnostics matrix has non-empty probe and score-bin artifacts.
