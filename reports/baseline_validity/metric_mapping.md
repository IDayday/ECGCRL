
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
