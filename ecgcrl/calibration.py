"""Online calibration utilities."""

from __future__ import annotations

import time
from typing import Dict

import jax
import jax.numpy as jnp
import numpy as np

from .agent import ECGCRLAgent
from .config import CalibrationConfig, calibration_rollout_horizon
from .networks import actor_apply
from .replay_buffer import CalibrationBuffer, TrajectoryReplayBuffer


def select_calibration_targets(
    agent: ECGCRLAgent,
    replay: TrajectoryReplayBuffer,
    cfg: CalibrationConfig,
    k: int,
) -> Dict[str, np.ndarray]:
    """Pick high-risk targets for small-budget online probing.

    Risk is high when the current policy head is optimistic while evidence is
    weak or the policy/evidence gap is large.
    """
    if replay.num_transitions == 0:
        raise ValueError("Cannot select calibration targets from an empty replay buffer")
    cand = replay.sample_calibration_candidates(cfg.candidate_batch_size)
    scores = agent.score_current_policy(cand["obs"], cand["goals"])
    policy = np.asarray(scores["policy_mean"]).reshape(-1)
    evidence = np.asarray(scores["evidence_mean"]).reshape(-1)
    gap = policy - evidence
    uncertainty = np.asarray(scores.get("policy_std", np.zeros_like(policy))).reshape(-1)
    if cfg.calibration_target_selector == "random_control":
        risk = replay.rng.random(policy.shape[0])
        order = np.argsort(risk)[:k]
    elif cfg.calibration_target_selector == "uncertainty":
        risk = uncertainty
        order = np.argsort(-risk)[:k]
    elif cfg.calibration_target_selector == "high_score_low_evidence":
        risk = cfg.high_score_weight * policy - cfg.low_evidence_weight * evidence
        order = np.argsort(-risk)[:k]
    else:
        risk = (
            cfg.high_score_weight * policy
            - cfg.low_evidence_weight * evidence
            + cfg.gap_weight * gap
            + cfg.uncertainty_weight * uncertainty
        )
        order = np.argsort(-risk)[:k]
    actions = np.asarray(scores["actions"])[order]
    result = {
        "obs": cand["obs"][order],
        "goals": cand["goals"][order],
        "actions": actions,
        "risk": risk[order].astype(np.float32),
        "policy_score": policy[order].astype(np.float32),
        "evidence_score": evidence[order].astype(np.float32),
        "score_gap": gap[order].astype(np.float32),
        "uncertainty": uncertainty[order].astype(np.float32),
    }
    if "reset_states" in cand:
        result["reset_states"] = cand["reset_states"][order]
    return result


def probe_target(
    env,
    agent: ECGCRLAgent,
    start_obs: np.ndarray,
    goal: np.ndarray,
    horizon: int,
    reset_state: np.ndarray | None = None,
) -> dict[str, object]:
    """Roll out the current policy from a replay start state toward a target.

    The provided PointReachEnv supports reset_to. For environments that do not
    support arbitrary resets, use this function as a template and launch probes
    from the currently available simulator states.
    """
    if not hasattr(env, "reset_to"):
        raise AttributeError("Calibration requires an env.reset_to(state, goal) method in this standalone runner")
    if reset_state is not None:
        obs, _ = env.reset_to(start_obs, goal, reset_state=reset_state)
    else:
        obs, _ = env.reset_to(start_obs, goal)
    first_action = None
    score_before = float(agent.score_current_policy(obs[None, :], goal[None, :])["policy_mean"][0])
    success = False
    info = {"distance": float("inf")}
    steps = 0
    for t in range(horizon):
        action = agent.select_action(obs, goal, deterministic=True)
        if first_action is None:
            first_action = action.copy()
        obs, _, done, info = env.step(action)
        steps = t + 1
        if bool(info.get("success", False)):
            success = True
            break
        if done:
            break
    if first_action is None:
        first_action = np.zeros((agent.action_dim,), dtype=np.float32)
    return {
        "success": success,
        "steps": steps,
        "first_action": first_action,
        "score_before": score_before,
        "final_distance": float(info.get("distance", np.nan)),
    }


def probe_targets_batched(
    env,
    agent: ECGCRLAgent,
    goals: np.ndarray,
    horizon: int,
    reset_states: np.ndarray,
) -> dict[str, np.ndarray]:
    if not hasattr(env, "reset_to_batch"):
        raise AttributeError("Batched calibration requires env.reset_to_batch(reset_states, goals)")
    obs_batch, _ = env.reset_to_batch(reset_states, goals)
    goal_batch = np.asarray(goals, dtype=np.float32)
    score_before = np.asarray(agent.score_current_policy(obs_batch, goal_batch)["policy_mean"], dtype=np.float32).reshape(-1)
    if hasattr(env, "_batch_state") and hasattr(env, "_env") and hasattr(env, "goal_indices"):
        try:
            scan_fn = _calibration_scan_fn(env, horizon)
            out = scan_fn(agent.params["actor"], env._batch_state, jnp.asarray(goal_batch, dtype=jnp.float32))
            env._batch_state = out["state"]
            env.batch_t = np.asarray(jax.device_get(out["steps"]), dtype=np.int32)
            return {
                "successes": np.asarray(jax.device_get(out["successes"]), dtype=np.float32),
                "steps": np.asarray(jax.device_get(out["steps"]), dtype=np.int32),
                "first_actions": np.asarray(jax.device_get(out["first_actions"]), dtype=np.float32),
                "score_before": score_before,
                "final_distances": np.asarray(jax.device_get(out["distances"]), dtype=np.float32),
            }
        except Exception:
            pass
    first_actions = agent.select_actions(obs_batch, goal_batch, deterministic=True)
    actions = first_actions
    batch_size = int(goal_batch.shape[0])
    done_mask = np.zeros((batch_size,), dtype=bool)
    successes = np.zeros((batch_size,), dtype=np.float32)
    steps = np.zeros((batch_size,), dtype=np.int32)
    distances = np.full((batch_size,), np.inf, dtype=np.float32)
    for _ in range(horizon):
        active = ~done_mask
        if not np.any(active):
            break
        next_obs, _, done, info = env.step_batch(actions)
        step_success = np.asarray(info.get("success", np.zeros((batch_size,), dtype=np.float32)), dtype=np.float32).reshape(-1)
        step_distance = np.asarray(info.get("distance", distances), dtype=np.float32).reshape(-1)
        raw_done = np.asarray(done, dtype=bool).reshape(-1)
        steps[active] += 1
        distances[active] = step_distance[active]
        successes = np.where(active & (step_success >= 0.5), 1.0, successes)
        done_mask = done_mask | (active & (raw_done | (step_success >= 0.5)))
        obs_batch = next_obs
        if np.any(~done_mask):
            actions = agent.select_actions(obs_batch, goal_batch, deterministic=True)
    return {
        "successes": successes,
        "steps": steps,
        "first_actions": np.asarray(first_actions, dtype=np.float32),
        "score_before": score_before,
        "final_distances": distances,
    }


def _calibration_scan_fn(env, horizon: int):
    cache = getattr(env, "_ecgcrl_calibration_scan_cache", None)
    if cache is None:
        cache = {}
        setattr(env, "_ecgcrl_calibration_scan_cache", cache)
    horizon = int(horizon)
    if horizon in cache:
        return cache[horizon]
    state_dim = int(env.state_dim)
    goal_indices = jnp.asarray(env.goal_indices)
    action_dim = int(env.action_dim)
    success_threshold = float(env.success_threshold)
    step_fn = jax.vmap(env._env.step)

    @jax.jit
    def scan_fn(actor_params, batch_state, goals):
        batch_size = goals.shape[0]
        first_actions = jnp.zeros((batch_size, action_dim), dtype=jnp.float32)
        successes = jnp.zeros((batch_size,), dtype=jnp.float32)
        distances = jnp.full((batch_size,), jnp.inf, dtype=jnp.float32)
        steps = jnp.zeros((batch_size,), dtype=jnp.int32)
        done_mask = jnp.zeros((batch_size,), dtype=bool)

        def body(carry, unused):
            state, done_mask, successes, distances, steps, first_actions = carry
            obs = state.obs[..., :state_dim]
            actions = actor_apply(actor_params, obs, goals)
            first_actions = jnp.where((steps == 0)[:, None], actions, first_actions)
            next_state = step_fn(state, actions)
            achieved = next_state.obs[..., :state_dim][..., goal_indices]
            fallback_distance = jnp.linalg.norm(achieved - goals, axis=-1)
            step_distance = next_state.metrics.get("dist", fallback_distance)
            step_success = next_state.metrics.get("success", (step_distance <= success_threshold).astype(jnp.float32))
            raw_done = next_state.done > 0.5
            active = jnp.logical_not(done_mask)
            steps = steps + active.astype(jnp.int32)
            distances = jnp.where(active, step_distance, distances)
            successes = jnp.where(active & (step_success >= 0.5), 1.0, successes)
            done_mask = done_mask | (active & (raw_done | (step_success >= 0.5)))
            return (next_state, done_mask, successes, distances, steps, first_actions), ()

        (state, done_mask, successes, distances, steps, first_actions), _ = jax.lax.scan(
            body,
            (batch_state, done_mask, successes, distances, steps, first_actions),
            (),
            length=horizon,
        )
        return {
            "state": state,
            "successes": successes,
            "distances": distances,
            "steps": steps,
            "first_actions": first_actions,
            "done_mask": done_mask,
        }

    cache[horizon] = scan_fn
    return scan_fn


def _add_calibration_results(
    cal_buffer: CalibrationBuffer,
    cfg: CalibrationConfig,
    obs: np.ndarray,
    goals: np.ndarray,
    results: dict[str, np.ndarray],
) -> tuple[list[float], list[float], int]:
    successes: list[float] = []
    distances: list[float] = []
    env_steps_used = 0
    for idx, (start_obs, goal) in enumerate(zip(obs, goals)):
        cal_buffer.add(
            obs=start_obs,
            goal=goal,
            action=np.asarray(results["first_actions"][idx], dtype=np.float32),
            success=bool(results["successes"][idx] >= 0.5),
            steps=int(results["steps"][idx]),
            score_before=float(results["score_before"][idx]),
            success_bonus=float(cfg.calibration_success_bonus),
            failure_penalty=float(cfg.calibration_failure_penalty),
        )
        successes.append(float(results["successes"][idx]))
        distances.append(float(results["final_distances"][idx]))
        env_steps_used += int(results["steps"][idx])
    return successes, distances, env_steps_used


def run_calibration_round(
    env,
    agent: ECGCRLAgent,
    replay: TrajectoryReplayBuffer,
    cal_buffer: CalibrationBuffer,
    cfg: CalibrationConfig,
    num_probes: int,
    max_env_steps: int | None = None,
) -> dict[str, float]:
    wall_start = time.perf_counter()
    if num_probes <= 0 or replay.num_transitions == 0:
        return {"calibration/probes": 0.0, "calibration/env_steps_used": 0.0, "calibration/wall_time_sec": 0.0}
    targets = select_calibration_targets(agent, replay, cfg, k=num_probes)
    successes = []
    distances = []
    env_steps_used = 0
    max_steps = calibration_rollout_horizon(cfg)
    reset_states = targets.get("reset_states", None)
    if reset_states is not None and hasattr(env, "reset_to_batch") and hasattr(env, "step_batch"):
        idx = 0
        while idx < len(targets["obs"]):
            remaining = None if max_env_steps is None else max(0, int(max_env_steps - env_steps_used))
            if remaining is not None and remaining <= 0:
                break
            horizon = max_steps if remaining is None else min(max_steps, remaining)
            if horizon <= 0:
                break
            remaining_targets = len(targets["obs"]) - idx
            batch_size = remaining_targets
            if remaining is not None and remaining < remaining_targets * max_steps:
                # Keep compiled calibration shapes stable: full batches while
                # budget comfortably fits, then a single-probe tail.
                batch_size = 1
            batch_end = idx + batch_size
            results = probe_targets_batched(
                env,
                agent,
                goals=targets["goals"][idx:batch_end],
                horizon=horizon,
                reset_states=reset_states[idx:batch_end],
            )
            batch_successes, batch_distances, used = _add_calibration_results(
                cal_buffer,
                cfg,
                targets["obs"][idx:batch_end],
                targets["goals"][idx:batch_end],
                results,
            )
            successes.extend(batch_successes)
            distances.extend(batch_distances)
            env_steps_used += used
            idx = batch_end
        return {
            "calibration/probes": float(len(successes)),
            "calibration/env_steps_used": float(env_steps_used),
            "calibration/success_rate": float(np.mean(successes)) if successes else 0.0,
            "calibration/final_distance": float(np.mean(distances)) if distances else float("nan"),
            "calibration/buffer_size": float(len(cal_buffer)),
            "calibration/mean_selected_policy_score": float(np.mean(targets["policy_score"])),
            "calibration/mean_selected_evidence_score": float(np.mean(targets["evidence_score"])),
            "calibration/mean_selected_score_gap": float(np.mean(targets["score_gap"])),
            "calibration/mean_selected_uncertainty": float(np.mean(targets["uncertainty"])),
            "calibration/wall_time_sec": float(time.perf_counter() - wall_start),
        }
    for idx, (obs, goal) in enumerate(zip(targets["obs"], targets["goals"])):
        remaining = None if max_env_steps is None else max(0, int(max_env_steps - env_steps_used))
        if remaining is not None and remaining <= 0:
            break
        horizon = max_steps if remaining is None else min(max_steps, remaining)
        if horizon <= 0:
            break
        reset_state = None if reset_states is None else reset_states[idx]
        result = probe_target(env, agent, obs, goal, horizon, reset_state=reset_state)
        cal_buffer.add(
            obs=obs,
            goal=goal,
            action=np.asarray(result["first_action"], dtype=np.float32),
            success=bool(result["success"]),
            steps=int(result["steps"]),
            score_before=float(result["score_before"]),
            success_bonus=float(cfg.calibration_success_bonus),
            failure_penalty=float(cfg.calibration_failure_penalty),
        )
        successes.append(float(result["success"]))
        distances.append(float(result["final_distance"]))
        env_steps_used += int(result["steps"])
    return {
        "calibration/probes": float(len(successes)),
        "calibration/env_steps_used": float(env_steps_used),
        "calibration/success_rate": float(np.mean(successes)) if successes else 0.0,
        "calibration/final_distance": float(np.mean(distances)) if distances else float("nan"),
        "calibration/buffer_size": float(len(cal_buffer)),
        "calibration/mean_selected_policy_score": float(np.mean(targets["policy_score"])),
        "calibration/mean_selected_evidence_score": float(np.mean(targets["evidence_score"])),
        "calibration/mean_selected_score_gap": float(np.mean(targets["score_gap"])),
        "calibration/mean_selected_uncertainty": float(np.mean(targets["uncertainty"])),
        "calibration/wall_time_sec": float(time.perf_counter() - wall_start),
    }
