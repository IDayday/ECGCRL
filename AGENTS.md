# AGENTS.md

Guidance for agents working in this repository.

## Project Focus

Current research thread: Evidence-to-Execution Gap in Online Goal-Conditioned RL.

Core claim to test:

- Replay and hindsight trajectories only prove that a goal was reachable in the past.
- Whether the current goal-conditioned actor can roll out to that goal is a different object.
- Do not jump directly to complex methods or large main experiments.
- First establish whether these diagnostic failures are real:
  - high-score failure,
  - actor action support mismatch,
  - `Q_replay_action - Q_policy_action` gap,
  - contact/object progress failure.
- If diagnostic evidence is not supported, stop research point 1 and pivot to coverage/frontier or topology/stitching.
- If diagnostic evidence is supported, next consider a support-constrained actor, then an executable head `X(s,g)`.

## Engineering Rules

- Before any file modification, run `git status --short`.
- Never overwrite or revert user changes unless explicitly asked.
- All new behavior must be disableable by flags.
- When diagnostics are disabled, keep the original training path as unchanged as practical.
- V0 diagnostic-only work must not change actor or critic losses.
- Do not start 45-run matrices or heavy hard-env sweeps before:
  - protocol audit,
  - 100k smoke,
  - 1M diagnostic.
- Do not directly scale E4-style calibration yet.
- Early probe failure can be used only as logging or as a soft label for an X-head.
- Early probe failure must not train or alter the evidence critic.

## Experiment Gates

Phase 0:

- Complete a baseline protocol audit report.

Phase 1:

- Implement V0 diagnostics.
- Verify diagnostics pass smoke tests.

Phase 2:

- Generate the Stage A minimal experiment script.
- Run at least `arm_push_easy` 100k seed 0.

Phase 3:

- Use the observed results to decide whether to enter freeze-critic actor extraction.

## Required Reporting

Every substantial result report must include:

- files modified,
- flags added,
- commands run,
- success or failure for each command,
- paths for logs, tables, and figures,
- current best judgment about the likely core issue,
- whether the next-stage gate passes.

## Implementation Preference

- Keep diagnostics side-effect-free unless explicitly enabled.
- Prefer small, auditable scripts over large launch matrices.
- Prefer local repo conventions and existing config patterns.
- Keep new outputs under explicit run or results directories.
- Use focused tests and smoke runs before longer experiments.
