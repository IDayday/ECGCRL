# Config Gap To SOTA

| item | our_100k_run | JaxGCRL_official | ScaledCRL_D4 | ScaledCRL_D16 | ScaledCRL_D64 | status |
|---|---:|---:|---:|---:|---:|---|
| total_env_steps | 100k | 10M example / 50M default | 100M | 100M | 100M | our prior run is DEBUG_OR_EARLY_ONLY |
| num_envs | unknown | 512 in train.sh / 256 default | 512 | 512 | 512 | unresolved for prior run |
| batch_size | unknown | 256 | 512 paper reference; local snapshot default 256 | 512 paper reference | 512 paper reference | paper/local mismatch must be logged |
| UTD | unknown | approx episode_length/(batch_size*unroll_length) with train_step_multiplier=1 | 1:40 reference | 1:40 reference | 1:40 reference | our prior run unknown |
| replay_size | unknown | 10000 | 10000 local snapshot | 10000 local snapshot | 10000 local snapshot | pending |
| min_replay_size | unknown | 1000 | 1000 | 1000 | 1000 | pending |
| episode_length | unknown | 1000 in train.sh / 1001 default | 1000 | 1000 | 1000 | pending |
| actor_depth | unknown | current CRL default n_hidden=2 unless overridden | 4 | 16 | 64 | depth gap blocks SOTA-like claim |
| critic_depth | unknown | current CRL default n_hidden=2 unless overridden | 4 | 16 | 64 | depth gap blocks SOTA-like claim |
| residual | unknown | skip connection frequency, not Scaled residual block | yes | yes | yes | missing relative to Scaled |
| LayerNorm | unknown | false by default | yes | yes | yes | missing relative to Scaled unless enabled |
| Swish | unknown | yes unless use_relu | yes | yes | yes | aligned |
| eval metric | final_success/diagnostics | eval/episode_success near-goal time proxy | near-goal time out of 1000 | near-goal time out of 1000 | near-goal time out of 1000 | metric mismatch unresolved for prior run |
| eval interval | unknown | total_env_steps / num_evals | total_env_steps / num_epochs | total_env_steps / num_epochs | total_env_steps / num_epochs | pending |
| eval episodes | unknown | num_eval_envs | num_eval_envs | num_eval_envs | num_eval_envs | pending |

Classification: `DEBUG_OR_EARLY_ONLY` for the prior 100k run. Metric mismatch remains unresolved for public comparison until clean reproduction logs are analyzed.
