"""Losses for Evidence-Calibrated Contrastive GCRL."""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import jax
import jax.numpy as jnp

from .config import (
    AlgorithmConfig,
    ClosureConfig,
    algo_effective_actor_score_flags,
    algo_effective_anchor_decay_steps,
    algo_effective_anchor_weight,
    algo_effective_score_gap_penalty,
    algo_effective_weak_negative_weight,
)
from .jax_utils import bce_with_logits
from .networks import actor_apply, critic_score_dict


def _to_jax_batch(batch: Dict[str, Any]) -> Dict[str, jnp.ndarray]:
    return {k: jnp.asarray(v) for k, v in batch.items()}


def _mean_ensemble(x: jnp.ndarray) -> jnp.ndarray:
    return jnp.mean(x)


def _target_from_gap(gamma: float, gaps: jnp.ndarray) -> jnp.ndarray:
    return jnp.power(jnp.asarray(gamma, dtype=jnp.float32), gaps.astype(jnp.float32))


def _positive_weights(algo: AlgorithmConfig, gaps: jnp.ndarray) -> jnp.ndarray:
    gaps = gaps.astype(jnp.float32)
    if algo.future_positive_weighting == "none":
        return jnp.ones_like(gaps)
    if algo.future_positive_weighting == "inverse_h":
        return 1.0 / jnp.maximum(gaps, 1.0)
    if algo.future_positive_weighting == "exp_decay":
        return jnp.exp(-0.25 * jnp.maximum(gaps - 1.0, 0.0))
    return _target_from_gap(algo.gamma, gaps)


def select_actor_score(
    algo: AlgorithmConfig,
    *,
    policy_score: jnp.ndarray,
    evidence_score: jnp.ndarray,
) -> jnp.ndarray:
    use_evidence, use_policy = algo_effective_actor_score_flags(algo)
    terms = []
    if use_policy and algo.use_policy_score_head:
        terms.append(jnp.asarray(algo.policy_score_weight, dtype=jnp.float32) * policy_score)
    if use_evidence:
        terms.append(jnp.asarray(algo.evidence_score_weight, dtype=jnp.float32) * evidence_score)
    if not terms:
        return evidence_score
    return sum(terms)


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
    pos_weights = _positive_weights(algo, batch["future_gaps"])[None, :]
    weak_negative_weight = jnp.asarray(algo_effective_weak_negative_weight(algo), dtype=jnp.float32)
    lower_bound_target = jnp.maximum(0.0, target_b - jnp.asarray(algo.lower_bound_margin, dtype=jnp.float32))

    pos = critic_score_dict(critic_params, obs, actions, future_goals)
    neg = critic_score_dict(critic_params, obs, actions, neg_goals)

    e_pos = pos["evidence_scores"]
    e_pos_logits = pos["evidence_logits"]
    e_neg = neg["evidence_scores"]
    e_neg_logits = neg["evidence_logits"]

    if algo.evidence_lower_bound_loss:
        evidence_lower = jnp.mean(pos_weights * jnp.square(jax.nn.relu(lower_bound_target - e_pos)))
        evidence_upper_anchor = jnp.mean(pos_weights * jnp.square(jax.nn.relu(e_pos - target_b)))
    else:
        evidence_lower = jnp.mean(pos_weights * jnp.square(e_pos - target_b))
        evidence_upper_anchor = jnp.array(0.0, dtype=jnp.float32)
    evidence_pos_bce = jnp.mean(pos_weights * bce_with_logits(e_pos_logits, target_b))
    # Cross-trajectory random goals are weak negatives/unobserved, not strict negatives.
    weak_neg_margin = jnp.mean(jnp.square(jax.nn.relu(e_neg - algo.weak_neg_margin)))
    weak_neg_bce = jnp.mean(bce_with_logits(e_neg_logits, jnp.zeros_like(e_neg_logits)))

    evidence_loss = (
        algo.lower_bound_weight * evidence_lower
        + algo.upper_anchor_weight * evidence_upper_anchor
        + algo.positive_bce_weight * evidence_pos_bce
        + weak_negative_weight * (weak_neg_margin + 0.25 * weak_neg_bce)
    )

    policy_replay = jnp.array(0.0, dtype=jnp.float32)
    policy_weak_neg = jnp.array(0.0, dtype=jnp.float32)
    policy_consistency_replay = jnp.array(0.0, dtype=jnp.float32)
    policy_consistency_actor = jnp.array(0.0, dtype=jnp.float32)
    p_pos = e_pos
    p_neg = e_neg
    policy_loss = jnp.array(0.0, dtype=jnp.float32)
    if algo.use_policy_score_head:
        # Policy reachability head: receives weaker replay supervision and strong
        # online calibration labels when available. This avoids pretending replay
        # evidence is already current-policy capability.
        p_pos_logits = pos["policy_logits"]
        p_neg_logits = neg["policy_logits"]
        p_pos = pos["policy_scores"]
        p_neg = neg["policy_scores"]
        policy_replay = jnp.mean(pos_weights * bce_with_logits(p_pos_logits, target_b))
        policy_weak_neg = jnp.mean(jnp.square(jax.nn.relu(p_neg - algo.weak_neg_margin)))
        policy_consistency_replay = jnp.mean(jnp.square(jax.nn.relu(p_pos - e_pos)))

        actor_actions = jax.lax.stop_gradient(actor_apply(actor_params, obs, future_goals))
        actor_scores = critic_score_dict(critic_params, obs, actor_actions, future_goals)
        policy_consistency_actor = jnp.mean(
            jnp.square(jax.nn.relu(actor_scores["policy_scores"] - actor_scores["evidence_scores"]))
        )

        policy_loss = (
            algo.policy_replay_weight * policy_replay
            + algo.policy_weak_neg_weight * policy_weak_neg
            + algo.policy_consistency_weight * (policy_consistency_replay + policy_consistency_actor)
        )

    cal_loss = jnp.array(0.0, dtype=jnp.float32)
    cal_success_rate = jnp.array(0.0, dtype=jnp.float32)
    if algo.use_policy_score_head and calibration_batch is not None and len(calibration_batch.get("obs", [])) > 0:
        cal = _to_jax_batch(calibration_batch)
        cal_scores = critic_score_dict(critic_params, cal["obs"], cal["actions"], cal["goals"])
        labels = cal["successes"][None, :]
        cal_weights = labels * cal.get("success_bonus", jnp.ones_like(cal["successes"]))[None, :]
        cal_weights = cal_weights + (1.0 - labels) * cal.get("failure_penalty", jnp.ones_like(cal["successes"]))[None, :]
        # Failure is a current-policy confidence correction, not global evidence
        # that the target is unreachable; therefore it trains only the policy head.
        cal_loss = jnp.mean(cal_weights * bce_with_logits(cal_scores["policy_logits"], labels))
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
        "positive_weight_mean": jnp.mean(pos_weights),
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
    anchor_weight = algo_effective_anchor_weight(algo)
    if algo.action_anchor_mode == "none" or anchor_weight <= 0:
        return jnp.asarray(0.0, dtype=jnp.float32)
    step_arr = jnp.asarray(step, dtype=jnp.float32)
    decay_steps = algo_effective_anchor_decay_steps(algo)
    if decay_steps <= 0:
        decay = jnp.asarray(1.0, dtype=jnp.float32)
    else:
        decay = jnp.maximum(
            jnp.asarray(algo.anchor_min_coef, dtype=jnp.float32),
            1.0 - step_arr / jnp.asarray(decay_steps, dtype=jnp.float32),
        )
    return jnp.asarray(anchor_weight, dtype=jnp.float32) * decay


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
    policy_for_actor = p if algo.use_policy_score_head else e
    base_score = select_actor_score(algo, policy_score=policy_for_actor, evidence_score=e)

    # Guard against policy head outrunning evidence support at the actor action.
    gap_penalty = jnp.square(jax.nn.relu(policy_for_actor - e))
    objective = base_score - algo_effective_score_gap_penalty(algo) * gap_penalty
    maximize_score_loss = -jnp.mean(objective)

    anchor_coef = _anchor_weight(algo, step)
    replay_action_delta = jnp.sum(jnp.square(actor_actions - replay_actions), axis=-1)
    future_gaps = batch["future_gaps"]
    if algo.action_anchor_mode == "none" or algo_effective_anchor_weight(algo) <= 0:
        anchor = jnp.array(0.0, dtype=jnp.float32)
        anchor_mean_weight = jnp.array(0.0, dtype=jnp.float32)
        anchor_by_horizon = jnp.array(0.0, dtype=jnp.float32)
    elif algo.action_anchor_mode == "constant":
        weights = jnp.ones_like(future_gaps)
        anchor = jnp.mean(weights * replay_action_delta)
        anchor_mean_weight = jnp.mean(weights)
        anchor_by_horizon = anchor_mean_weight
    elif algo.action_anchor_mode == "decay":
        weights = 1.0 / jnp.maximum(future_gaps, 1.0)
        anchor = jnp.mean(weights * replay_action_delta)
        anchor_mean_weight = jnp.mean(weights)
        anchor_by_horizon = anchor_mean_weight
    elif algo.action_anchor_mode == "advantage_weighted":
        replay_scores = critic_score_dict(critic_params, obs, replay_actions, goals)["policy_min"]
        adv = jax.lax.stop_gradient(jax.nn.relu(replay_scores - policy_for_actor))
        weights = adv / (jnp.mean(adv) + 1e-6)
        anchor = jnp.mean(weights * replay_action_delta)
        anchor_mean_weight = jnp.mean(weights)
        anchor_by_horizon = anchor_mean_weight
    else:
        # Evidence-weighted anchoring: short-horizon same-trajectory suffixes are
        # stronger support than far-future suffixes.
        weights = _positive_weights(algo, future_gaps)
        if algo.action_anchor_max_horizon > 0:
            weights = weights * (future_gaps <= float(algo.action_anchor_max_horizon))
        anchor = jnp.mean(weights * replay_action_delta)
        anchor_mean_weight = jnp.mean(weights)
        anchor_by_horizon = jnp.mean(weights * future_gaps)

    action_l2 = jnp.mean(jnp.sum(jnp.square(actor_actions), axis=-1))
    total = maximize_score_loss + anchor_coef * anchor + algo.action_l2 * action_l2
    metrics = {
        "actor_loss": total,
        "actor_score_loss": maximize_score_loss,
        "actor_anchor_loss": anchor,
        "actor_anchor_coef": jnp.asarray(anchor_coef),
        "actor_anchor_mean_weight": anchor_mean_weight,
        "actor_anchor_weight_by_horizon": anchor_by_horizon,
        "actor_action_l2": action_l2,
        "actor_policy_score": jnp.mean(p),
        "actor_evidence_score": jnp.mean(e),
        "actor_policy_evidence_gap": jnp.mean(policy_for_actor - e),
        "actor_gap_penalty": jnp.mean(gap_penalty),
        "actor_replay_action_mse": jnp.mean(replay_action_delta),
    }
    return total, metrics
