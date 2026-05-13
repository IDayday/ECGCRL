"""Adapter notes for porting ECG-CRL into JaxGCRL.

This file is intentionally dependency-free. JaxGCRL evolves quickly, so the
robust integration point is not a hard import but the following mapping:

1. Add two critic heads to the CRL critic network: evidence_logit and policy_logit.
2. In the CRL replay sampler, expose same-trajectory future goals and their time
   gaps, plus cross-trajectory achieved goals for weak negatives.
3. Replace/add the CRL contrastive loss with losses.evidence_policy_critic_loss.
4. Add losses.actor_loss to the actor update, using the policy head and the
   action-anchoring term.
5. Use calibration.run_calibration_round only if the environment supports probe
   resets or equivalent state restoration.

The helper below converts common batch names into this package's expected names.
"""

from __future__ import annotations

from typing import Any, Dict, Mapping


def map_batch(
    batch: Mapping[str, Any],
    *,
    obs_key: str = "obs",
    action_key: str = "actions",
    future_goal_key: str = "future_goals",
    neg_goal_key: str = "neg_goals",
    future_gap_key: str = "future_gaps",
    original_goal_key: str = "goals",
) -> Dict[str, Any]:
    """Map a JaxGCRL-style batch to ECG-CRL loss keys.

    You may need to adjust the key names after inspecting the concrete JaxGCRL
    replay batch. The returned dictionary can be passed to ECGCRLAgent.update or
    directly to losses.evidence_policy_critic_loss / losses.actor_loss.
    """
    return {
        "obs": batch[obs_key],
        "actions": batch[action_key],
        "future_goals": batch[future_goal_key],
        "original_goals": batch.get(original_goal_key, batch[future_goal_key]),
        "neg_goals": batch[neg_goal_key],
        "future_gaps": batch[future_gap_key],
    }
