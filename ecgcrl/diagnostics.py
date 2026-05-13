"""Evaluation and diagnostic metrics."""

from __future__ import annotations

from typing import Dict

import numpy as np

from .agent import ECGCRLAgent
from .replay_buffer import TrajectoryReplayBuffer


def evaluate_policy(env, agent: ECGCRLAgent, episodes: int, max_steps: int | None = None) -> Dict[str, float]:
    successes = []
    distances = []
    lengths = []
    for _ in range(episodes):
        obs, goal = env.reset()
        done = False
        info = {"success": 0.0, "distance": float(np.linalg.norm(obs[: env.goal_dim] - goal))}
        steps = max_steps or env.cfg.max_episode_steps
        for t in range(steps):
            action = agent.select_action(obs, goal, deterministic=True)
            obs, _, done, info = env.step(action)
            if done:
                lengths.append(t + 1)
                break
        else:
            lengths.append(steps)
        successes.append(float(info.get("success", 0.0)))
        distances.append(float(info.get("distance", np.nan)))
    return {
        "eval/success_rate": float(np.mean(successes)) if successes else 0.0,
        "eval/final_distance": float(np.mean(distances)) if distances else float("nan"),
        "eval/episode_length": float(np.mean(lengths)) if lengths else 0.0,
    }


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
    target = np.power(agent.algo_cfg.gamma, batch["future_gaps"])
    high_policy = policy_actor > 0.8
    low_evidence = evidence_actor < 0.4
    high_score_low_evidence = float(np.mean(high_policy & low_evidence)) if batch_size > 0 else 0.0
    return {
        "diag/replay_evidence_score": float(np.mean(evidence_replay)),
        "diag/replay_policy_score": float(np.mean(policy_replay)),
        "diag/actor_evidence_score": float(np.mean(evidence_actor)),
        "diag/actor_policy_score": float(np.mean(policy_actor)),
        "diag/actor_policy_minus_evidence": float(np.mean(policy_actor - evidence_actor)),
        "diag/high_policy_low_evidence_rate": high_score_low_evidence,
        "diag/future_target": float(np.mean(target)),
        "diag/replay_action_actor_action_mse": float(np.mean(np.sum((np.asarray(policy_scores["actions"]) - batch["actions"]) ** 2, axis=-1))),
    }
