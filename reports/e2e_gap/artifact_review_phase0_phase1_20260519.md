# Artifact Review: Phase 0 / Phase 1

Date: 2026-05-19

## Gate Status

- Phase 0 audit: completed.
- Phase 1 V0 diagnostics: smoke-passed.
- Stage A 100k: not run.
- Stage A 1M matrix: not run.
- ant_big_maze diagnostics: missing.
- Phase B: NO-GO.
- SC-Actor: DO NOT IMPLEMENT.
- X head: DO NOT IMPLEMENT.
- Freeze-critic actor extraction: DO NOT IMPLEMENT.

## Main Problem

Main problem: protocol/scale.

More precise main problem:

reduced protocol + slow non-vectorized diagnostic path + strong Scaled CRL not connected.

Current artifacts only establish that the protocol audit exists and V0 diagnostics can produce smoke artifacts. They do not establish high-score failure, a valid Q-gap, ant topology failure, or Stage A behavior at 100k/1M scale.

## Evidence Table

| Evidence | arm_push_easy | ant_big_maze | conclusion |
|---|---:|---:|---|
| steps | 64 | N/A | debug only |
| high_score_failure_rate | 0.0 | N/A | H1 not supported |
| ECE | 0.480016 | N/A | unreliable, too few probes |
| Q_replay_action - Q_policy_action | -0.000112 | N/A | H2 Q-gap not supported |
| abs score action gap | 0.001149 | N/A | tiny |
| policy_action_l2_to_replay_action | 0.708366 | N/A | weak support mismatch signal |
| support_distance | 0.708366 | N/A | weak support mismatch signal |
| support_violation_rate | 0.25 | N/A | weak support mismatch signal |
| proxy_contact_frequency | 0.0 | N/A | inconclusive |
| object_goal_distance_improvement | 0.001063 | N/A | inconclusive |
| final / best / AUC success | 0.25 / 0.5 / 0.375 | N/A | debug only |

## Reliability Flags

- DEBUG_ONLY: arm_push_easy has only 64 steps.
- PROBE_COUNT_LOW: too few probe rows for H1.
- ECE_UNRELIABLE: probe count is below 100 and score bins are not reliable.
- SCORE_BIN_COLLAPSED: calibration bins are too sparse for a conclusion.
- ACTION_Q_SEMANTICS_UNVERIFIED: previous Q labels were action-conditioned score proxies, not verified Bellman Q values.
- ant_big_maze missing: no topology conclusion is allowed.

## Current Judgment

Do not enter Phase B. The current best judgment is that the blocker is protocol/scale, not an established actor extraction problem. The next valid work is artifact QA, throughput/protocol bridge, and coverage/topology diagnostics implementation.
