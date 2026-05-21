#!/usr/bin/env python3
"""Build baseline validity reports from the current clean repo state."""

from __future__ import annotations

import csv
import json
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
REPORTS = ROOT / "reports" / "baseline_validity"
OUTPUTS = ROOT / "outputs" / "baseline_validity"
JAXGCRL = Path("/root/remote/JaxGCRL")


def sh(cmd: list[str], cwd: Path) -> str:
    try:
        return subprocess.check_output(cmd, cwd=cwd, text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return "unknown"


def write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text.rstrip() + "\n")


def write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys()) if rows else []
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    REPORTS.mkdir(parents=True, exist_ok=True)
    OUTPUTS.mkdir(parents=True, exist_ok=True)

    ecg_commit = sh(["git", "rev-parse", "HEAD"], ROOT)
    jax_commit = sh(["git", "rev-parse", "HEAD"], JAXGCRL)
    scaling_commit = sh(["git", "rev-parse", "HEAD"], ROOT / "third_party" / "scaling_crl_upstream")

    run_inventory = [
        {
            "run_id": "previous_100k_arm_push_easy",
            "status": "ARTIFACTS_DELETED",
            "classification": "REDUCED_PROTOCOL",
            "algorithm": "unknown after cleanup; prior result must not be treated as official JaxGCRL or SOTA-like Scaled CRL",
            "code_path": "deleted historical outputs/reports; not auditable from current artifacts",
            "losses_active": "unknown; diagnostics-modified path possible",
            "architecture": "unknown",
            "protocol": "100k reduced diagnostic run",
            "valid_claim": "early reduced-protocol diagnostic signal only",
        },
        {
            "run_id": "official_jaxgcrl_current_checkout",
            "status": "READY_FOR_REPRODUCTION",
            "classification": "OFFICIAL_LIKE_JAXGCRL",
            "algorithm": "official JaxGCRL CRL",
            "code_path": f"/root/remote/JaxGCRL/run.py, commit {jax_commit}",
            "losses_active": "CRL InfoNCE critic, actor entropy objective; no ECGCRL diagnostics/losses",
            "architecture": "current checkout default n_hidden=2 unless overridden; network classes default depth=4",
            "protocol": "planned arm_push_easy reproduction; no completed training curve yet",
            "valid_claim": "baseline reproduction not yet passed",
        },
        {
            "run_id": "scaled_crl_upstream_current_checkout",
            "status": "READY_FOR_REPRODUCTION",
            "classification": "SCALED_CRL_PARTIAL",
            "algorithm": "local Scaled CRL upstream snapshot",
            "code_path": f"third_party/scaling_crl_upstream/train.py, ECGCRL repo commit {ecg_commit}",
            "losses_active": "CRL losses in upstream snapshot; no ECGCRL method flags",
            "architecture": "actor_depth/critic_depth configurable; defaults D4, residual blocks, LayerNorm, Swish",
            "protocol": "planned only; no new clean run completed",
            "valid_claim": "candidate scaled baseline, not official JaxGCRL",
        },
    ]
    write_csv(REPORTS / "baseline_run_inventory.csv", run_inventory)

    write(
        REPORTS / "baseline_identity_audit.md",
        f"""
# Baseline Identity Audit

Status: **not passed**. Historical `arm_push_easy` result artifacts were intentionally removed as stale, so previous runs cannot be upgraded into official or SOTA-like evidence.

## Audited Runs

| run | algorithm | code path | active losses | architecture | protocol | classification |
|---|---|---|---|---|---|---|
| previous 100k arm_push_easy | unknown after cleanup | deleted historical outputs/reports | unknown, possibly diagnostic-modified | unknown | 100k reduced diagnostic | REDUCED_PROTOCOL |
| official JaxGCRL current checkout | CRL | `/root/remote/JaxGCRL/run.py`, commit `{jax_commit}` | CRL InfoNCE critic, actor entropy | current checkout default `n_hidden=2` unless overridden; Swish; optional LayerNorm only if `use_ln=true` | planned reproduction | OFFICIAL_LIKE_JAXGCRL candidate |
| local Scaled CRL upstream | Scaled CRL-style CRL | `third_party/scaling_crl_upstream/train.py`, repo commit `{ecg_commit}` | CRL losses | D4 default, residual blocks, LayerNorm, Swish | planned reproduction | SCALED_CRL_PARTIAL candidate |

## Required Answers

1. Exact algorithm run: previous 100k is **not auditable** and must be treated only as a reduced diagnostic signal. Clean official reproduction has not completed.
2. Exact code path: official candidate is `/root/remote/JaxGCRL/run.py`; Scaled candidate is `third_party/scaling_crl_upstream/train.py`.
3. Active losses: no current clean completed baseline run exists; future official runs must keep ECGCRL diagnostics/losses off.
4. Architecture: official checkout and Scaled snapshot differ. Official current checkout has `CRL.n_hidden=2` default; Scaled snapshot defaults to D4 residual/LN/Swish.
5. Protocol: previous 100k is more than 10x shorter than public 10M/100M+ scales and cannot be compared to public performance.
6. SOTA-like status: **no existing run is SOTA-like**. Future Scaled D64 at sufficient scale may become SCALED_CRL_STRONG only after reproduction passes.

## Current Environment Note

Official JaxGCRL is installed editable into conda env `scaling-crl` with a local-compatible CUDA/JAX stack (`jaxlib 0.4.23+cuda11.cudnn86`). This is an execution-stack deviation from the official package dependency declaration and must be logged with every reproduction.
""",
    )

    public_rows = [
        {
            "source": "JaxGCRL official repo/PyPI docs",
            "env": "arm_push_easy",
            "publicly_reported": "env listed; exact performance table not found in official docs",
            "metric": "official evaluator logs eval/episode_success and eval/episode_success_any",
            "training_scale": "README quick example 10M; RunConfig default 50M; scripts/train.sh uses 10M",
            "performance": "not found for this exact env in official docs",
            "source_url": "https://github.com/MichalBortkiewicz/JaxGCRL",
        },
        {
            "source": "Scaled CRL OpenReview paper",
            "env": "Arm Push Easy",
            "publicly_reported": "yes",
            "metric": "time steps near goal out of 1000, averaged over last five epochs",
            "training_scale": "100M for Arm Push Easy figure; paper reports scaled runs 100M-400M depending task; num_envs 512; UTD 1:40; batch_size 512 per user-provided reference",
            "performance": "CRL D4: 308 +/- 33; CRL D64: 762 +/- 30; figure also shows D16 about 805",
            "source_url": "https://openreview.net/pdf/02b99eaebf1d2f8e374b97c7a8328bfcc906c581.pdf",
        },
    ]
    write_csv(REPORTS / "public_performance_table.csv", public_rows)
    write(
        REPORTS / "public_performance_table.md",
        """
# Public Performance Table

| source | exact env reported | metric | scale | reported performance |
|---|---|---|---|---|
| JaxGCRL official repo/PyPI docs | `arm_push_easy` is listed as an environment; no exact public performance table found | official evaluator logs `eval/episode_success` and `eval/episode_success_any` | README/train script examples include 10M; config default is 50M | no exact `arm_push_easy` number found |
| Scaled CRL paper | yes, Arm Push Easy | time steps near goal out of 1000, averaged over last five epochs | 100M Arm Push Easy curve; scaled experiments 100M-400M by task; user reference: UTD 1:40, num_envs 512, batch 512, residual/LN/Swish | CRL D4 `308 +/- 33`; CRL D64 `762 +/- 30`; figure shows D16 about `805` |

Sources:

- Official JaxGCRL repo: https://github.com/MichalBortkiewicz/JaxGCRL
- JaxGCRL PyPI docs: https://pypi.org/project/jaxgcrl/
- Scaled CRL OpenReview PDF: https://openreview.net/pdf/02b99eaebf1d2f8e374b97c7a8328bfcc906c581.pdf

Do not compare our `final_success` directly against Scaled CRL `time at goal`. They are different metrics.
""",
    )
    write(
        REPORTS / "metric_mapping.md",
        """
# Metric Mapping

## Official JaxGCRL

`jaxgcrl/utils/evaluator.py` accumulates per-step environment metrics through Brax evaluation. For manipulation environments, the environment metric `success` is a per-step indicator that the object is within threshold. The logged `eval/episode_success` is therefore interpreted as near-goal time accumulated across an episode, not final-state success.

`eval/episode_success_any` is the fraction of evaluation episodes with at least one successful timestep.

## Scaled CRL Paper

The public Scaled CRL number for Arm Push Easy is reported as **time steps near goal out of 1000**, averaged over the last five epochs.

## Local ECGCRL / Prior Diagnostics

Previous local reports used `final_success`, best/AUC success, and diagnostic quantities. These cannot be compared as the same metric as Scaled CRL near-goal time.

## Required Analysis Rule

For every new baseline run, report both:

- final or any-success if available;
- near-goal time out of 1000 via `eval/episode_success` / last-five-eval average.
""",
    )

    gap_rows = [
        {"item": "total_env_steps", "our_100k_run": "100k", "JaxGCRL_official": "10M example / 50M default", "ScaledCRL_D4": "100M", "ScaledCRL_D16": "100M", "ScaledCRL_D64": "100M", "status": "our prior run is DEBUG_OR_EARLY_ONLY"},
        {"item": "num_envs", "our_100k_run": "unknown", "JaxGCRL_official": "512 in train.sh / 256 default", "ScaledCRL_D4": "512", "ScaledCRL_D16": "512", "ScaledCRL_D64": "512", "status": "unresolved for prior run"},
        {"item": "batch_size", "our_100k_run": "unknown", "JaxGCRL_official": "256", "ScaledCRL_D4": "512 paper reference; local snapshot default 256", "ScaledCRL_D16": "512 paper reference", "ScaledCRL_D64": "512 paper reference", "status": "paper/local mismatch must be logged"},
        {"item": "UTD", "our_100k_run": "unknown", "JaxGCRL_official": "approx episode_length/(batch_size*unroll_length) with train_step_multiplier=1", "ScaledCRL_D4": "1:40 reference", "ScaledCRL_D16": "1:40 reference", "ScaledCRL_D64": "1:40 reference", "status": "our prior run unknown"},
        {"item": "replay_size", "our_100k_run": "unknown", "JaxGCRL_official": "10000", "ScaledCRL_D4": "10000 local snapshot", "ScaledCRL_D16": "10000 local snapshot", "ScaledCRL_D64": "10000 local snapshot", "status": "pending"},
        {"item": "min_replay_size", "our_100k_run": "unknown", "JaxGCRL_official": "1000", "ScaledCRL_D4": "1000", "ScaledCRL_D16": "1000", "ScaledCRL_D64": "1000", "status": "pending"},
        {"item": "episode_length", "our_100k_run": "unknown", "JaxGCRL_official": "1000 in train.sh / 1001 default", "ScaledCRL_D4": "1000", "ScaledCRL_D16": "1000", "ScaledCRL_D64": "1000", "status": "pending"},
        {"item": "actor_depth", "our_100k_run": "unknown", "JaxGCRL_official": "current CRL default n_hidden=2 unless overridden", "ScaledCRL_D4": "4", "ScaledCRL_D16": "16", "ScaledCRL_D64": "64", "status": "depth gap blocks SOTA-like claim"},
        {"item": "critic_depth", "our_100k_run": "unknown", "JaxGCRL_official": "current CRL default n_hidden=2 unless overridden", "ScaledCRL_D4": "4", "ScaledCRL_D16": "16", "ScaledCRL_D64": "64", "status": "depth gap blocks SOTA-like claim"},
        {"item": "residual", "our_100k_run": "unknown", "JaxGCRL_official": "skip connection frequency, not Scaled residual block", "ScaledCRL_D4": "yes", "ScaledCRL_D16": "yes", "ScaledCRL_D64": "yes", "status": "missing relative to Scaled"},
        {"item": "LayerNorm", "our_100k_run": "unknown", "JaxGCRL_official": "false by default", "ScaledCRL_D4": "yes", "ScaledCRL_D16": "yes", "ScaledCRL_D64": "yes", "status": "missing relative to Scaled unless enabled"},
        {"item": "Swish", "our_100k_run": "unknown", "JaxGCRL_official": "yes unless use_relu", "ScaledCRL_D4": "yes", "ScaledCRL_D16": "yes", "ScaledCRL_D64": "yes", "status": "aligned"},
        {"item": "eval metric", "our_100k_run": "final_success/diagnostics", "JaxGCRL_official": "eval/episode_success near-goal time proxy", "ScaledCRL_D4": "near-goal time out of 1000", "ScaledCRL_D16": "near-goal time out of 1000", "ScaledCRL_D64": "near-goal time out of 1000", "status": "metric mismatch unresolved for prior run"},
        {"item": "eval interval", "our_100k_run": "unknown", "JaxGCRL_official": "total_env_steps / num_evals", "ScaledCRL_D4": "total_env_steps / num_epochs", "ScaledCRL_D16": "total_env_steps / num_epochs", "ScaledCRL_D64": "total_env_steps / num_epochs", "status": "pending"},
        {"item": "eval episodes", "our_100k_run": "unknown", "JaxGCRL_official": "num_eval_envs", "ScaledCRL_D4": "num_eval_envs", "ScaledCRL_D16": "num_eval_envs", "ScaledCRL_D64": "num_eval_envs", "status": "pending"},
    ]
    write_csv(REPORTS / "config_gap_to_sota.csv", gap_rows)
    write(
        REPORTS / "config_gap_to_sota.md",
        "# Config Gap To SOTA\n\n"
        + "| item | our_100k_run | JaxGCRL_official | ScaledCRL_D4 | ScaledCRL_D16 | ScaledCRL_D64 | status |\n"
        + "|---|---:|---:|---:|---:|---:|---|\n"
        + "\n".join(
            f"| {r['item']} | {r['our_100k_run']} | {r['JaxGCRL_official']} | {r['ScaledCRL_D4']} | {r['ScaledCRL_D16']} | {r['ScaledCRL_D64']} | {r['status']} |"
            for r in gap_rows
        )
        + "\n\nClassification: `DEBUG_OR_EARLY_ONLY` for the prior 100k run. Metric mismatch remains unresolved for public comparison until clean reproduction logs are analyzed.\n",
    )

    gate = {
        "baseline_identity_known": False,
        "metric_mapping_resolved": False,
        "official_performance_known": False,
        "config_gap_acceptable": False,
        "training_scale_sufficient": False,
        "baseline_reproduction_passed": False,
        "allowed_claims": [
            "diagnostics pipeline runs",
            "early reduced-protocol signal observed",
            "baseline validity not yet established",
            "need official-like / SOTA-like reproduction",
        ],
        "forbidden_claims": [
            "coverage/frontier is the dominant blocker",
            "actor extraction is not the main problem",
            "arm_push_easy is not solved by baseline",
            "object-static evidence is a true SOTA failure",
            "new frontier method is required",
            "our method improves over baseline",
        ],
    }
    write(REPORTS / "baseline_gate_decision.json", json.dumps(gate, indent=2))
    write(
        REPORTS / "claim_permission_table.md",
        """
# Claim Permission Table

| claim | status before gate passes |
|---|---|
| diagnostics pipeline runs | allowed |
| early reduced-protocol signal observed | allowed |
| baseline validity not yet established | allowed |
| need official-like / SOTA-like reproduction | allowed |
| coverage/frontier is the dominant blocker | forbidden |
| actor extraction is not the main problem | forbidden |
| arm_push_easy is not solved by baseline | forbidden |
| object-static evidence is a true SOTA failure | forbidden |
| new frontier method is required | forbidden |
| our method improves over baseline | forbidden |
""",
    )
    write(
        REPORTS / "reduced_protocol_claims.md",
        """
# Reduced Protocol Claims

The previous `final_scientific_conclusion.md`, if referenced from old artifacts, is **not** a final scientific conclusion about Scaled CRL or JaxGCRL.

It is re-labeled as a provisional diagnosis under 100k reduced diagnostic runs only.

Required relabeling:

- T3 pivot decision -> provisional pivot hypothesis.
- coverage/frontier dominant blocker -> early reduced-baseline coverage/frontier signature.
- recommended method -> do not implement until baseline gate passes.

The previous 100k `arm_push_easy` result is downgraded to:

> early reduced-protocol diagnostic signal only
""",
    )
    write(
        REPORTS / "baseline_reproduction_plan.md",
        f"""
# Baseline Reproduction Plan

## Execution Environment

- Official source: `/root/remote/JaxGCRL`, commit `{jax_commit}`.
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

## Required Logged Metrics

- `eval/episode_success` as near-goal time proxy.
- `eval/episode_success_any`.
- `training/sps`.
- actor/critic/entropy losses from stdout.
- last-five-eval near-goal time via `analyze_baseline_ladder.py`.

No diagnostics are enabled in the baseline run.
""",
    )


if __name__ == "__main__":
    main()
