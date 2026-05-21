# Baseline Reproduction Status

Status: **L1 reduced reproduction completed; baseline validity gate not passed**.

## Completed Runs

| run | env | algorithm | steps | seed | status | output |
|---|---|---|---:|---:|---|---|
| official_crl_1m_seed0 | arm_push_easy | official JaxGCRL CRL | 1,015,808 | 0 | clean complete | `outputs/baseline_validity/reproduction/official_crl_1m_seed0/` |
| official_crl_1m_seed1 | arm_push_easy | official JaxGCRL CRL | 1,015,808 | 1 | clean complete | `outputs/baseline_validity/reproduction/official_crl_1m_seed1/` |
| official_crl_1m_seed2 | arm_push_easy | official JaxGCRL CRL | 1,015,808 | 2 | clean complete | `outputs/baseline_validity/reproduction/official_crl_1m_seed2/` |

All runs used diagnostics off and no ECGCRL method intervention.

## Incomplete Official-Like Attempt

| run | env | algorithm | requested steps | realized last step | seed | status | reason |
|---|---|---|---:|---:|---:|---|---|
| official_crl_10m_seed0 | arm_push_easy | official JaxGCRL CRL | 10,000,000 | 9,427,968 | 0 | failed after eval logging | upstream step-rounding assertion |

This 10M-class attempt is **not** a completed official reproduction. It produced usable diagnostic logs for scheduling/throughput, but it does not satisfy the clean-completion requirement.

## Key Reduced 1M Metrics

`eval/episode_success` is treated as near-goal time proxy for these JaxGCRL logs.

| metric | seeds | last mean | last std | best mean | best std | last-five mean | last-five std |
|---|---:|---:|---:|---:|---:|---:|---:|
| eval/episode_success | 3 | 81.036 | 25.843 | 93.745 | 12.754 | 64.641 | 10.647 |
| eval/episode_success_any | 3 | 0.086 | 0.028 | 0.096 | 0.013 | 0.066 | 0.011 |

Per-seed and long-form tables:

- `reports/baseline_validity/baseline_ladder_summary.csv`
- `reports/baseline_validity/baseline_ladder_group_summary.csv`
- `reports/baseline_validity/baseline_ladder_metrics_long.csv`

## Interpretation Boundary

This is only a reduced 1M reproduction signal. It does **not** establish public performance parity, SOTA failure, coverage/frontier dominance, actor support conclusions, or the need for a new method.

Next baseline-validity step: rerun official-like 10M seed0 with a rounded step target or eval schedule that cleanly satisfies the upstream assertion, then repeat seeds 1,2. Scaled CRL D16/D64 should remain separate from the JaxGCRL official reproduction claim.
