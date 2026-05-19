# Q/Action Gap Semantics Audit

Date: 2026-05-19

## Questions

1. critic input 是否包含 action？

Yes. `ecgcrl/networks.py::init_critic` creates an MLP with input dimension `obs_dim + action_dim + goal_dim`, and `critic_apply` concatenates `[obs, action, goal]`.

2. critic score 是否 action-conditioned？

Yes. The local critic score is action-conditioned because `critic_score_dict(critic_params, obs, action, goal)` forwards the supplied action through `critic_apply`.

3. critic_score_replay_action 如何计算？

It is computed by scoring replay samples with their replay action: `agent.scores(batch["obs"], batch["actions"], batch["future_goals"])`, then selecting the configured actor score head from the replay-action critic outputs.

4. critic_score_policy_action 如何计算？

It is computed by first applying the current actor to `(obs, future_goal)`, then scoring that actor action with the same critic through `agent.score_current_policy(batch["obs"], batch["future_goals"])`.

5. Q_replay_action / Q_policy_action 是否是真正 action-conditioned Q？

No. They are action-conditioned critic scores, but they are not verified Bellman Q values. The critic heads are trained as evidence/policy reachability classifiers, not TD Q-functions. H2 must not use them as a true Q-gap.

6. 如果不是，立刻改名。

Implemented naming direction:

- `score_replay_action_proxy`
- `score_policy_action_proxy`
- `score_action_proxy_gap`

Backward-compatible `diag/score_action_gap` may remain as a proxy alias. `diag/Q_replay_action` and `diag/Q_policy_action` must not be used for conclusions.

7. H2 判断不得使用假 Q-gap。

Decision: H2 Q-gap conclusion is blocked. Reports and plots should call this a score/action proxy gap unless a future audit verifies true Bellman-Q semantics.
