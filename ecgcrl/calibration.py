"""Online calibration utilities."""

from __future__ import annotations

from typing import Dict

import numpy as np

from .agent import ECGCRLAgent
from .config import CalibrationConfig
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
    risk = (
        cfg.high_score_weight * policy
        - cfg.low_evidence_weight * evidence
        + cfg.gap_weight * gap
        + cfg.uncertainty_weight * uncertainty
    )
    order = np.argsort(-risk)[:k]
    actions = np.asarray(scores["actions"])[order]
    return {
        "obs": cand["obs"][order],
        "goals": cand["goals"][order],
        "actions": actions,
        "risk": risk[order].astype(np.float32),
        "policy_score": policy[order].astype(np.float32),
        "evidence_score": evidence[order].astype(np.float32),
    }


def probe_target(env, agent: ECGCRLAgent, start_obs: np.ndarray, goal: np.ndarray, horizon: int) -> dict[str, object]:
    """Roll out the current policy from a replay start state toward a target.

    The provided PointReachEnv supports reset_to. For environments that do not
    support arbitrary resets, use this function as a template and launch probes
    from the currently available simulator states.
    """
    if not hasattr(env, "reset_to"):
        raise AttributeError("Calibration requires an env.reset_to(state, goal) method in this standalone runner")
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


def run_calibration_round(
    env,
    agent: ECGCRLAgent,
    replay: TrajectoryReplayBuffer,
    cal_buffer: CalibrationBuffer,
    cfg: CalibrationConfig,
    num_probes: int,
) -> dict[str, float]:
    if num_probes <= 0 or replay.num_transitions == 0:
        return {"calibration/probes": 0.0}
    targets = select_calibration_targets(agent, replay, cfg, k=num_probes)
    successes = []
    distances = []
    for obs, goal in zip(targets["obs"], targets["goals"]):
        result = probe_target(env, agent, obs, goal, cfg.horizon)
        cal_buffer.add(
            obs=obs,
            goal=goal,
            action=np.asarray(result["first_action"], dtype=np.float32),
            success=bool(result["success"]),
            steps=int(result["steps"]),
            score_before=float(result["score_before"]),
        )
        successes.append(float(result["success"]))
        distances.append(float(result["final_distance"]))
    return {
        "calibration/probes": float(num_probes),
        "calibration/success_rate": float(np.mean(successes)) if successes else 0.0,
        "calibration/final_distance": float(np.mean(distances)) if distances else float("nan"),
        "calibration/buffer_size": float(len(cal_buffer)),
        "calibration/mean_selected_policy_score": float(np.mean(targets["policy_score"])),
        "calibration/mean_selected_evidence_score": float(np.mean(targets["evidence_score"])),
    }
