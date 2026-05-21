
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
