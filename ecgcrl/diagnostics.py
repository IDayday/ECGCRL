"""Evaluation and diagnostic metrics."""

from __future__ import annotations

from typing import Dict

import jax
import jax.numpy as jnp
import numpy as np

from .agent import ECGCRLAgent
from .losses import select_actor_score
from .networks import actor_apply
from .replay_buffer import TrajectoryReplayBuffer


def evaluate_policy(env, agent: ECGCRLAgent, episodes: int, max_steps: int | None = None) -> Dict[str, float]:
    if episodes > 1 and hasattr(env, "reset_batch") and hasattr(env, "step_batch"):
        return evaluate_policy_batched(env, agent, episodes, max_steps)
    successes = []
    distances = []
    lengths = []
    time_near_goal = []
    for _ in range(episodes):
        obs, goal = env.reset()
        done = False
        initial_distance = env.distance(obs, goal) if hasattr(env, "distance") else float(np.linalg.norm(obs[: env.goal_dim] - goal))
        info = {"success": 0.0, "distance": initial_distance}
        steps = max_steps or env.cfg.max_episode_steps
        near_goal_steps = 0
        for t in range(steps):
            action = agent.select_action(obs, goal, deterministic=True)
            obs, _, done, info = env.step(action)
            threshold = float(getattr(env, "success_threshold", env.cfg.goal_threshold))
            if float(info.get("distance", np.inf)) <= threshold:
                near_goal_steps += 1
            if done:
                lengths.append(t + 1)
                break
        else:
            lengths.append(steps)
        successes.append(float(info.get("success", 0.0)))
        distances.append(float(info.get("distance", np.nan)))
        time_near_goal.append(float(near_goal_steps) / max(1, steps))
    return {
        "eval/success_rate": float(np.mean(successes)) if successes else 0.0,
        "eval/final_distance": float(np.mean(distances)) if distances else float("nan"),
        "eval/episode_length": float(np.mean(lengths)) if lengths else 0.0,
        "eval/time_near_goal": float(np.mean(time_near_goal)) if time_near_goal else 0.0,
    }


def evaluate_policy_batched(env, agent: ECGCRLAgent, episodes: int, max_steps: int | None = None) -> Dict[str, float]:
    batch_size = int(episodes)
    obs, goal = env.reset_batch(batch_size)
    steps = max_steps or env.cfg.max_episode_steps
    if hasattr(env, "_batch_state") and hasattr(env, "_env") and hasattr(env, "goal_indices"):
        try:
            scan_fn = _jaxgcrl_rollout_scan_fn(env, int(steps))
            out = scan_fn(agent.params["actor"], env._batch_state)
            env._batch_state = out["state"]
            env.batch_t = np.asarray(jax.device_get(out["lengths"]), dtype=np.int32)
            successes = np.asarray(jax.device_get(out["successes"]), dtype=np.float32)
            distances = np.asarray(jax.device_get(out["distances"]), dtype=np.float32)
            lengths = np.asarray(jax.device_get(out["lengths"]), dtype=np.float32)
            near_goal_steps = np.asarray(jax.device_get(out["near_goal_steps"]), dtype=np.float32)
            return {
                "eval/success_rate": float(np.mean(successes)) if batch_size else 0.0,
                "eval/final_distance": float(np.mean(distances)) if batch_size else float("nan"),
                "eval/episode_length": float(np.mean(lengths)) if batch_size else 0.0,
                "eval/time_near_goal": float(np.mean(near_goal_steps / max(1, steps))) if batch_size else 0.0,
            }
        except Exception:
            pass
    done_mask = np.zeros((batch_size,), dtype=bool)
    lengths = np.full((batch_size,), steps, dtype=np.float32)
    successes = np.zeros((batch_size,), dtype=np.float32)
    distances = np.asarray(env.distance(obs, goal), dtype=np.float32).reshape(-1)
    near_goal_steps = np.zeros((batch_size,), dtype=np.float32)
    threshold = float(getattr(env, "success_threshold", env.cfg.goal_threshold))
    for t in range(steps):
        active_before = ~done_mask
        actions = agent.select_actions(obs, goal, deterministic=True)
        obs, _, done, info = env.step_batch(actions)
        step_distances = np.asarray(info.get("distance", np.full((batch_size,), np.nan)), dtype=np.float32).reshape(-1)
        step_successes = np.asarray(info.get("success", np.zeros((batch_size,), dtype=np.float32)), dtype=np.float32).reshape(-1)
        near_goal_steps += active_before & (step_distances <= threshold)
        newly_done = active_before & np.asarray(done, dtype=bool).reshape(-1)
        lengths[newly_done] = float(t + 1)
        successes[newly_done] = step_successes[newly_done]
        distances[newly_done] = step_distances[newly_done]
        still_active = active_before & ~newly_done
        distances[still_active] = step_distances[still_active]
        successes[still_active] = step_successes[still_active]
        done_mask |= newly_done
        if np.all(done_mask):
            break
    return {
        "eval/success_rate": float(np.mean(successes)) if batch_size else 0.0,
        "eval/final_distance": float(np.mean(distances)) if batch_size else float("nan"),
        "eval/episode_length": float(np.mean(lengths)) if batch_size else 0.0,
        "eval/time_near_goal": float(np.mean(near_goal_steps / max(1, steps))) if batch_size else 0.0,
    }


def _jaxgcrl_rollout_scan_fn(env, steps: int):
    cache = getattr(env, "_ecgcrl_eval_scan_cache", None)
    if cache is None:
        cache = {}
        setattr(env, "_ecgcrl_eval_scan_cache", cache)
    steps = int(steps)
    if steps in cache:
        return cache[steps]
    state_dim = int(env.state_dim)
    goal_dim = int(env.goal_dim)
    goal_indices = jnp.asarray(env.goal_indices)
    success_threshold = float(env.success_threshold)
    action_dim = int(env.action_dim)
    step_fn = jax.vmap(env._env.step)

    @jax.jit
    def scan_fn(actor_params, batch_state):
        batch_size = batch_state.obs.shape[0]
        done_mask = jnp.zeros((batch_size,), dtype=bool)
        successes = jnp.zeros((batch_size,), dtype=jnp.float32)
        initial_obs = batch_state.obs[..., :state_dim]
        initial_goal = batch_state.obs[..., state_dim : state_dim + goal_dim]
        initial_distance = jnp.linalg.norm(initial_obs[..., goal_indices] - initial_goal, axis=-1)
        distances = initial_distance.astype(jnp.float32)
        lengths = jnp.full((batch_size,), steps, dtype=jnp.int32)
        near_goal_steps = jnp.zeros((batch_size,), dtype=jnp.float32)
        zero_actions = jnp.zeros((batch_size, action_dim), dtype=jnp.float32)

        def body(carry, t):
            state, done_mask, successes, distances, lengths, near_goal_steps = carry
            raw_obs = state.obs
            obs = raw_obs[..., :state_dim]
            goals = raw_obs[..., state_dim : state_dim + goal_dim]
            actions = actor_apply(actor_params, obs, goals)
            actions = jnp.where(done_mask[:, None], zero_actions, actions)
            next_state = step_fn(state, actions)
            next_obs = next_state.obs[..., :state_dim]
            next_goals = next_state.obs[..., state_dim : state_dim + goal_dim]
            achieved = next_obs[..., goal_indices]
            fallback_distance = jnp.linalg.norm(achieved - next_goals, axis=-1)
            step_distance = next_state.metrics.get("dist", fallback_distance)
            step_success = next_state.metrics.get(
                "success",
                (step_distance <= success_threshold).astype(jnp.float32),
            )
            raw_done = next_state.done > 0.5
            active = jnp.logical_not(done_mask)
            near_goal_steps = near_goal_steps + (active & (step_distance <= success_threshold)).astype(jnp.float32)
            timed_out = (t + jnp.asarray(1, dtype=jnp.int32)) >= jnp.asarray(steps, dtype=jnp.int32)
            step_done = raw_done | (step_success >= 0.5) | timed_out
            newly_done = active & step_done
            lengths = jnp.where(newly_done, t + 1, lengths)
            successes = jnp.where(newly_done, step_success, successes)
            distances = jnp.where(active, step_distance, distances)
            done_mask = done_mask | newly_done
            return (next_state, done_mask, successes, distances, lengths, near_goal_steps), ()

        (state, done_mask, successes, distances, lengths, near_goal_steps), _ = jax.lax.scan(
            body,
            (batch_state, done_mask, successes, distances, lengths, near_goal_steps),
            jnp.arange(steps, dtype=jnp.int32),
        )
        return {
            "state": state,
            "done_mask": done_mask,
            "successes": successes,
            "distances": distances,
            "lengths": lengths,
            "near_goal_steps": near_goal_steps,
        }

    cache[steps] = scan_fn
    return scan_fn


def replay_score_diagnostics(agent: ECGCRLAgent, replay: TrajectoryReplayBuffer, batch_size: int = 512) -> Dict[str, float]:
    if not replay.can_sample(min(batch_size, max(1, replay.num_transitions))):
        return {}
    batch_size = min(batch_size, replay.num_transitions)
    batch = replay.sample(batch_size)
    replay_scores = agent.scores(batch["obs"], batch["actions"], batch["future_goals"])
    policy_scores = agent.score_current_policy(batch["obs"], batch["future_goals"])
    evidence_replay = np.asarray(replay_scores["evidence_mean"]).reshape(-1)
    policy_replay = np.asarray(replay_scores["policy_mean"]).reshape(-1)
    evidence_actor = np.asarray(policy_scores["evidence_mean"]).reshape(-1)
    policy_actor = np.asarray(policy_scores["policy_mean"]).reshape(-1)
    replay_action_score = np.asarray(
        select_actor_score(
            agent.algo_cfg,
            policy_score=policy_replay,
            evidence_score=evidence_replay,
        )
    ).reshape(-1)
    policy_action_score = np.asarray(
        select_actor_score(
            agent.algo_cfg,
            policy_score=policy_actor,
            evidence_score=evidence_actor,
        )
    ).reshape(-1)
    target = np.power(agent.algo_cfg.gamma, batch["future_gaps"])
    score_gap = replay_action_score - policy_action_score
    high_policy = policy_action_score > 0.8
    low_evidence = evidence_actor < 0.4
    high_score_low_evidence = float(np.mean(high_policy & low_evidence)) if batch_size > 0 else 0.0
    action_l2 = float(np.mean(np.sum((np.asarray(policy_scores["actions"]) - batch["actions"]) ** 2, axis=-1)))
    return {
        "diag/replay_evidence_score": float(np.mean(evidence_replay)),
        "diag/replay_policy_score": float(np.mean(policy_replay)),
        "diag/actor_evidence_score": float(np.mean(evidence_actor)),
        "diag/actor_policy_score": float(np.mean(policy_actor)),
        "diag/actor_policy_minus_evidence": float(np.mean(policy_actor - evidence_actor)),
        "diag/replay_action_score": float(np.mean(replay_action_score)),
        "diag/policy_action_score": float(np.mean(policy_action_score)),
        "diag/score_gap": float(np.mean(score_gap)),
        "diag/policy_action_l2_to_replay_action": action_l2,
        "diag/high_policy_low_evidence_rate": high_score_low_evidence,
        "diag/high_score_failure_rate": 0.0,
        "diag/future_target": float(np.mean(target)),
        "diag/replay_action_actor_action_mse": action_l2,
    }


def probe_high_score_failure_rate(
    env,
    agent: ECGCRLAgent,
    replay: TrajectoryReplayBuffer,
    *,
    batch_size: int = 64,
    probe_count: int = 8,
    score_threshold: float = 0.8,
) -> Dict[str, float]:
    if probe_count <= 0 or replay.num_transitions == 0 or not hasattr(env, "reset_to"):
        return {
            "diag/high_score_failure_rate": 0.0,
            "diag/high_score_failure_count": 0.0,
            "diag/high_score_probe_count": 0.0,
        }
    batch = replay.sample(min(batch_size, replay.num_transitions))
    policy_scores = agent.score_current_policy(batch["obs"], batch["future_goals"])
    action_scores = np.asarray(
        select_actor_score(
            agent.algo_cfg,
            policy_score=np.asarray(policy_scores["policy_mean"]).reshape(-1),
            evidence_score=np.asarray(policy_scores["evidence_mean"]).reshape(-1),
        )
    ).reshape(-1)
    candidate_indices = np.flatnonzero(action_scores >= score_threshold)
    if candidate_indices.size == 0:
        return {
            "diag/high_score_failure_rate": 0.0,
            "diag/high_score_failure_count": 0.0,
            "diag/high_score_probe_count": 0.0,
        }
    chosen = candidate_indices[:probe_count]
    reset_states = batch.get("reset_states", None)
    if reset_states is not None and hasattr(env, "reset_to_batch") and hasattr(env, "_batch_state"):
        try:
            env.reset_to_batch(reset_states[chosen], batch["future_goals"][chosen])
            scan_fn = _jaxgcrl_rollout_scan_fn(env, int(env.cfg.max_episode_steps))
            out = scan_fn(agent.params["actor"], env._batch_state)
            env._batch_state = out["state"]
            env.batch_t = np.asarray(jax.device_get(out["lengths"]), dtype=np.int32)
            successes = np.asarray(jax.device_get(out["successes"]), dtype=np.float32)
            failures = int(np.sum(successes < 0.5))
            return {
                "diag/high_score_failure_rate": float(failures / max(1, len(chosen))),
                "diag/high_score_failure_count": float(failures),
                "diag/high_score_probe_count": float(len(chosen)),
            }
        except Exception:
            pass
    failures = 0
    for idx in chosen:
        if reset_states is not None:
            obs, goal = env.reset_to(batch["obs"][idx], batch["future_goals"][idx], reset_state=reset_states[idx])
        else:
            obs, goal = env.reset_to(batch["obs"][idx], batch["future_goals"][idx])
        done = False
        info = {"success": 0.0}
        for _ in range(env.cfg.max_episode_steps):
            action = agent.select_action(obs, goal, deterministic=True)
            obs, _, done, info = env.step(action)
            if done:
                break
        if not bool(info.get("success", False)):
            failures += 1
    return {
        "diag/high_score_failure_rate": float(failures / max(1, len(chosen))),
        "diag/high_score_failure_count": float(failures),
        "diag/high_score_probe_count": float(len(chosen)),
    }
