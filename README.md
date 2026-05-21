# ECGCRL Repository Reset

Current status: historical experiment reports, result artifacts, and stale
protocol documents have been cleared.

Current priority:

1. Reproduce the original JaxGCRL CRL baseline performance from the official
   implementation and protocol.
2. Record the exact code path, commit, environment, command, metric definition,
   and training scale used for that reproduction.
3. Treat all previous ECGCRL / Scaled-CRL diagnostic conclusions as obsolete
   unless they are revalidated after the official baseline is reproduced.

Research method work is paused until the original JaxGCRL baseline is stable.
Do not start SC-Actor, X-head, frontier curriculum, contact bonuses, weighted
relabeling, or any other method intervention before this reproduction gate
passes.

## Local Code

- `ecgcrl/`: local ECGCRL implementation and adapters.
- `configs/`: local experiment configuration files.
- `scripts/`: utility and launch scripts.
- `third_party/scaling_crl_upstream/`: local Scaled CRL upstream snapshot.
- `third_party/scaling_crl_ours/`: local Scaled CRL snapshot with ECGCRL-related
  edits.

These local paths are not a substitute for the official JaxGCRL reproduction
unless the exact upstream source, commit, command, and metric mapping are
verified.
