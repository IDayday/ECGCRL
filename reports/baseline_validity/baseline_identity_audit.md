
# Baseline Identity Audit

Status: **not passed**. Historical `arm_push_easy` result artifacts were intentionally removed as stale, so previous runs cannot be upgraded into official or SOTA-like evidence.

## Audited Runs

| run | algorithm | code path | active losses | architecture | protocol | classification |
|---|---|---|---|---|---|---|
| previous 100k arm_push_easy | unknown after cleanup | deleted historical outputs/reports | unknown, possibly diagnostic-modified | unknown | 100k reduced diagnostic | REDUCED_PROTOCOL |
| official JaxGCRL current checkout | CRL | `/root/remote/JaxGCRL/run.py`, commit `5b6d5d772c834a8269f492d9fe99df13339882aa` | CRL InfoNCE critic, actor entropy | current checkout default `n_hidden=2` unless overridden; Swish; optional LayerNorm only if `use_ln=true` | planned reproduction | OFFICIAL_LIKE_JAXGCRL candidate |
| local Scaled CRL upstream | Scaled CRL-style CRL | `third_party/scaling_crl_upstream/train.py`, repo commit `1f7836025b6df2ee4b87633b22e1940b8cee3081` | CRL losses | D4 default, residual blocks, LayerNorm, Swish | planned reproduction | SCALED_CRL_PARTIAL candidate |

## Required Answers

1. Exact algorithm run: previous 100k is **not auditable** and must be treated only as a reduced diagnostic signal. Clean official reproduction has not completed.
2. Exact code path: official candidate is `/root/remote/JaxGCRL/run.py`; Scaled candidate is `third_party/scaling_crl_upstream/train.py`.
3. Active losses: no current clean completed baseline run exists; future official runs must keep ECGCRL diagnostics/losses off.
4. Architecture: official checkout and Scaled snapshot differ. Official current checkout has `CRL.n_hidden=2` default; Scaled snapshot defaults to D4 residual/LN/Swish.
5. Protocol: previous 100k is more than 10x shorter than public 10M/100M+ scales and cannot be compared to public performance.
6. SOTA-like status: **no existing run is SOTA-like**. Future Scaled D64 at sufficient scale may become SCALED_CRL_STRONG only after reproduction passes.

## Current Environment Note

Official JaxGCRL is installed editable into conda env `scaling-crl` with a local-compatible CUDA/JAX stack (`jaxlib 0.4.23+cuda11.cudnn86`). This is an execution-stack deviation from the official package dependency declaration and must be logged with every reproduction.

## Reproduction Compatibility Note

The official checkout is currently dirty only because of two eval/output compatibility patches:

- `/root/remote/JaxGCRL/jaxgcrl/utils/evaluator.py` skips absent eval metric keys. The first `arm_push_easy` 1M attempt reached training and failed during evaluation because the evaluator hard-indexed `dist`, while this environment emitted success metrics without `dist`.
- `/root/remote/JaxGCRL/jaxgcrl/agents/crl/crl.py` treats `visualization_interval=0` as render-disabled. The second attempt passed the `dist` issue but got stuck in first-epoch HTML rendering, before metric printing.
- `/root/remote/JaxGCRL/jaxgcrl/agents/crl/crl.py` returns final `(alpha, actor, critic)` params even when checkpointing is disabled. The third attempt completed all five 1M eval points but failed during final return because upstream only defined `params` inside the checkpoint branch.

These patches change eval/output robustness only; they do not alter the CRL loss, actor loss, entropy objective, environment dynamics, replay, or optimizer path.
