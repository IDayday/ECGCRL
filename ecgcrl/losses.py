"""Losses for Evidence-Calibrated Contrastive GCRL."""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import jax
import jax.numpy as jnp

from .config import AlgorithmConfig, ClosureConfig
from .jax_utils import bce_with_logits
from .networks import actor_apply, critic_score_dict


def _to_jax_batch(batch: Dict[str, Any]) -> Dict[str, jnp.ndarray]:
    return {k: jnp.asarray(v) for k, v in batch.items()}


def _mean_ensemble(x: jnp.ndarray) -> jnp.ndarray:
    return jnp.mean(x)


def _target_from_gap(gamma: float, gaps: jnp.ndarray) -> jnp.ndarray:
    return jnp.power(jnp.asarray(gamma, dtype=jnp.float32), gaps.astype(jnp.float32))


def evidence_policy_critic_loss(
    critic_params: Dict[str, Any],
    actor_params: Dict[str, Any],
    replay_batch: Dict[str, Any],
    algo: AlgorithmConfig,
    calibration_batch: Optional[Dict[str, Any]] = None,
    closure_batch: Optional[Dict[str, Any]] = None,
    closure_cfg: Optional[ClosureConfig] = None,
) -> Tuple[jnp.ndarray, Dict[str, jnp.ndarray]]:
    """Critic loss with evidence head + policy head.

    Positive examples are same-trajectory future states. They are lower-bound
    evidence: a low prediction is wrong, but a prediction above gamma^h is not
    automatically wrong because the observed suffix may be non-shortest.
    """
    batch = _to_jax_batch(replay_batch)
    obs = batch["obs"]
    actions = batch["actions"]
    future_goals = batch["future_goals"]
    neg_goals = batch["neg_goals"]
    target = _target_from_gap(algo.gamma, batch["future_gaps"])
    target_b = target[None, :]

    pos = critic_score_dict(critic_params, obs, actions, future_goals)
    neg = critic_score_dict(critic_params, obs, actions, neg_goals)

    e_pos = pos["evidence_scores"]
    e_pos_logits = pos["evidence_logits"]
    e_neg = neg["evidence_scores"]
    e_neg_logits = neg["evidence_logits"]

    # Lower-bound positive: only penalize evidence score below gamma^h.
    evidence_lower = jnp.mean(jnp.square(jax.nn.relu(target_b - e_pos)))
    # Small anchor prevents unconstrained overestimation without treating gamma^h as exact.
    evidence_upper_anchor = jnp.mean(jnp.square(jax.nn.relu(e_pos - target_b)))
    evidence_pos_bce = jnp.mean(bce_with_logits(e_pos_logits, target_b))
    # Cross-trajectory random goals are weak negatives/unobserved, not strict negatives.
    weak_neg_margin = jnp.mean(jnp.square(jax.nn.relu(e_neg - algo.weak_neg_margin)))
    weak_neg_bce = jnp.mean(bce_with_logits(e_neg_logits, jnp.zeros_like(e_neg_logits)))

    evidence_loss = (
        algo.lower_bound_weight * evidence_lower
        + algo.upper_anchor_weight * evidence_upper_anchor
        + algo.positive_bce_weight * evidence_pos_bce
        + algo.weak_neg_weight * (weak_neg_margin + 0.25 * weak_neg_bce)
    )

    # Policy reachability head: receives weaker replay supervision and strong online
    # calibration labels when available. This avoids pretending replay evidence is
    # already current-policy capability.
    p_pos_logits = pos["policy_logits"]
    p_neg_logits = neg["policy_logits"]
    p_pos = pos["policy_scores"]
    p_neg = neg["policy_scores"]
    policy_replay = jnp.mean(bce_with_logits(p_pos_logits, target_b))
    policy_weak_neg = jnp.mean(jnp.square(jax.nn.relu(p_neg - algo.weak_neg_margin)))
    policy_consistency_replay = jnp.mean(jnp.square(jax.nn.relu(p_pos - e_pos)))

    actor_actions = jax.lax.stop_gradient(actor_apply(actor_params, obs, future_goals))
    actor_scores = critic_score_dict(critic_params, obs, actor_actions, future_goals)
    policy_consistency_actor = jnp.mean(jnp.square(jax.nn.relu(actor_scores["policy_scores"] - actor_scores["evidence_scores"])))

    policy_loss = (
        algo.policy_replay_weight * policy_replay
        + algo.policy_weak_neg_weight * policy_weak_neg
        + algo.policy_consistency_weight * (policy_consistency_replay + policy_consistency_actor)
    )

    cal_loss = jnp.array(0.0, dtype=jnp.float32)
    cal_success_rate = jnp.array(0.0, dtype=jnp.float32)
    if calibration_batch is not None and len(calibration_batch.get("obs", [])) > 0:
        cal = _to_jax_batch(calibration_batch)
        cal_scores = critic_score_dict(critic_params, cal["obs"], cal["actions"], cal["goals"])
        labels = cal["successes"][None, :]
        # Failure is a current-policy confidence correction, not global evidence
        # that the target is unreachable; therefore it trains only the policy head.
        cal_loss = jnp.mean(bce_with_logits(cal_scores["policy_logits"], labels))
        cal_success_rate = jnp.mean(cal["successes"])
        policy_loss = policy_loss + algo.calibration_loss_weight * cal_loss

    closure_loss = jnp.array(0.0, dtype=jnp.float32)
    if closure_batch is not None and closure_cfg is not None and closure_cfg.enabled and closure_cfg.loss_weight > 0:
        cb = _to_jax_batch(closure_batch)
        closure_scores = critic_score_dict(critic_params, cb["obs"], cb["actions"], cb["target_goals"])
        # Non-recursive one-sided closure target from observed two-segment gaps.
        closure_target = _target_from_gap(algo.gamma, cb["total_gaps"])[None, :]
        closure_target = jnp.maximum(closure_target, algo.closure_min_target)
        closure_loss = jnp.mean(jnp.square(jax.nn.relu(closure_target - closure_scores["evidence_scores"])))
        evidence_loss = evidence_loss + closure_cfg.loss_weight * closure_loss

    total = evidence_loss + policy_loss
    metrics = {
        "critic_loss": total,
        "evidence_loss": evidence_loss,
        "evidence_lower": evidence_lower,
        "evidence_upper_anchor": evidence_upper_anchor,
        "evidence_pos_bce": evidence_pos_bce,
        "weak_neg_margin": weak_neg_margin,
        "weak_neg_bce": weak_neg_bce,
        "policy_loss": policy_loss,
        "policy_replay": policy_replay,
        "policy_weak_neg": policy_weak_neg,
        "policy_consistency_replay": policy_consistency_replay,
        "policy_consistency_actor": policy_consistency_actor,
        "calibration_loss": cal_loss,
        "calibration_success_rate": cal_success_rate,
        "closure_loss": closure_loss,
        "evidence_pos_score": jnp.mean(e_pos),
        "evidence_neg_score": jnp.mean(e_neg),
        "policy_pos_score": jnp.mean(p_pos),
        "policy_neg_score": jnp.mean(p_neg),
        "target_reachability": jnp.mean(target),
    }
    return total, metrics


def _anchor_weight(algo: AlgorithmConfig, step: int | float) -> jnp.ndarray:
    if algo.action_anchor_mode == "none" or algo.action_anchor_coef <= 0:
        return jnp.asarray(0.0, dtype=jnp.float32)
    step_arr = jnp.asarray(step, dtype=jnp.float32)
    if algo.anchor_decay_steps <= 0:
        decay = jnp.asarray(1.0, dtype=jnp.float32)
    else:
        decay = jnp.maximum(
            jnp.asarray(algo.anchor_min_coef, dtype=jnp.float32),
            1.0 - step_arr / jnp.asarray(algo.anchor_decay_steps, dtype=jnp.float32),
        )
    return jnp.asarray(algo.action_anchor_coef, dtype=jnp.float32) * decay


def actor_loss(
    actor_params: Dict[str, Any],
    critic_params: Dict[str, Any],
    replay_batch: Dict[str, Any],
    algo: AlgorithmConfig,
    step: int | float = 0,
) -> Tuple[jnp.ndarray, Dict[str, jnp.ndarray]]:
    batch = _to_jax_batch(replay_batch)
    obs = batch["obs"]
    goals = batch["future_goals"]
    replay_actions = batch["actions"]
    actor_actions = actor_apply(actor_params, obs, goals)
    scores = critic_score_dict(critic_params, obs, actor_actions, goals)
    p = scores["policy_min"]
    e = scores["evidence_min"]

    if algo.actor_score == "evidence":
        base_score = e
    elif algo.actor_score == "min_policy_evidence":
        base_score = jnp.minimum(p, e)
    else:
        base_score = p

    # Guard against policy head outrunning evidence support at the actor action.
    gap_penalty = jnp.square(jax.nn.relu(p - e))
    objective = base_score - algo.actor_evidence_guard_weight * gap_penalty
    maximize_score_loss = -jnp.mean(objective)

    anchor_coef = _anchor_weight(algo, step)
    if algo.action_anchor_mode == "none" or algo.action_anchor_coef <= 0:
        anchor = jnp.array(0.0, dtype=jnp.float32)
        anchor_mean_weight = jnp.array(0.0, dtype=jnp.float32)
    elif algo.action_anchor_mode == "constant":
        weights = jnp.ones_like(batch["future_gaps"])
        anchor = jnp.mean(weights * jnp.sum(jnp.square(actor_actions - replay_actions), axis=-1))
        anchor_mean_weight = jnp.mean(weights)
    elif algo.action_anchor_mode == "advantage_weighted":
        replay_scores = critic_score_dict(critic_params, obs, replay_actions, goals)["policy_min"]
        adv = jax.lax.stop_gradient(jax.nn.relu(replay_scores - p))
        weights = adv / (jnp.mean(adv) + 1e-6)
        anchor = jnp.mean(weights * jnp.sum(jnp.square(actor_actions - replay_actions), axis=-1))
        anchor_mean_weight = jnp.mean(weights)
    else:
        # Evidence-weighted anchoring: short-horizon same-trajectory suffixes are
        # stronger support than far-future suffixes.
        weights = _target_from_gap(algo.gamma, batch["future_gaps"])
        anchor = jnp.mean(weights * jnp.sum(jnp.square(actor_actions - replay_actions), axis=-1))
        anchor_mean_weight = jnp.mean(weights)

    action_l2 = jnp.mean(jnp.sum(jnp.square(actor_actions), axis=-1))
    total = maximize_score_loss + anchor_coef * anchor + algo.action_l2 * action_l2
    metrics = {
        "actor_loss": total,
        "actor_score_loss": maximize_score_loss,
        "actor_anchor_loss": anchor,
        "actor_anchor_coef": jnp.asarray(anchor_coef),
        "actor_anchor_mean_weight": anchor_mean_weight,
        "actor_action_l2": action_l2,
        "actor_policy_score": jnp.mean(p),
        "actor_evidence_score": jnp.mean(e),
        "actor_policy_evidence_gap": jnp.mean(p - e),
        "actor_gap_penalty": jnp.mean(gap_penalty),
        "actor_replay_action_mse": jnp.mean(jnp.sum(jnp.square(actor_actions - replay_actions), axis=-1)),
    }
    return total, metrics
