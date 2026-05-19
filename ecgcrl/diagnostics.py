"""Evaluation and diagnostic metrics."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Dict

import jax
import jax.numpy as jnp
import numpy as np

from .agent import ECGCRLAgent
from .losses import select_actor_score
from .networks import actor_apply
from .replay_buffer import TrajectoryReplayBuffer


def _finite_array(values: np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    return arr[np.isfinite(arr)]


def scalar_stats(prefix: str, values: np.ndarray) -> Dict[str, float]:
    arr = _finite_array(values)
    if arr.size == 0:
        return {
            f"{prefix}/mean": 0.0,
            f"{prefix}/std": 0.0,
            f"{prefix}/p50": 0.0,
            f"{prefix}/p90": 0.0,
            f"{prefix}/p95": 0.0,
        }
    return {
        f"{prefix}/mean": float(np.mean(arr)),
        f"{prefix}/std": float(np.std(arr)),
        f"{prefix}/p50": float(np.percentile(arr, 50)),
        f"{prefix}/p90": float(np.percentile(arr, 90)),
        f"{prefix}/p95": float(np.percentile(arr, 95)),
    }


def normalize_scores_for_ece(scores: np.ndarray) -> tuple[np.ndarray, str]:
    scores = np.asarray(scores, dtype=np.float64).reshape(-1)
    if scores.size == 0:
        return scores, "empty"
    finite = scores[np.isfinite(scores)]
    if finite.size == 0:
        return np.zeros_like(scores), "all_nonfinite"
    if np.min(finite) >= 0.0 and np.max(finite) <= 1.0:
        return np.clip(scores, 0.0, 1.0), "identity_probability"
    clipped = np.clip(scores, -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-clipped)), "sigmoid_from_logit_like_score"


def compute_score_bins(
    scores: np.ndarray,
    successes: np.ndarray,
    *,
    support_distances: np.ndarray | None = None,
    num_bins: int = 10,
) -> tuple[list[dict[str, float | int | str]], dict[str, float | str | int]]:
    """Bins score-success pairs and computes expected calibration error."""
    score_arr, calibration = normalize_scores_for_ece(scores)
    success_arr = np.asarray(successes, dtype=np.float64).reshape(-1)
    if support_distances is None:
        support_arr = np.full_like(score_arr, np.nan, dtype=np.float64)
    else:
        support_arr = np.asarray(support_distances, dtype=np.float64).reshape(-1)
    n = min(score_arr.size, success_arr.size, support_arr.size)
    if n <= 0:
        return [], {
            "ece": 0.0,
            "ece_raw": 0.0,
            "num_examples": 0,
            "ece_num_probe_rows": 0,
            "num_nonempty_bins": 0,
            "ece_num_nonempty_bins": 0,
            "ece_reliable": False,
            "score_calibration": calibration,
        }
    score_arr = score_arr[:n]
    success_arr = success_arr[:n]
    support_arr = support_arr[:n]
    valid = np.isfinite(score_arr) & np.isfinite(success_arr)
    score_arr = score_arr[valid]
    success_arr = success_arr[valid]
    support_arr = support_arr[valid]
    n = int(score_arr.size)
    if n == 0:
        return [], {
            "ece": 0.0,
            "ece_raw": 0.0,
            "num_examples": 0,
            "ece_num_probe_rows": 0,
            "num_nonempty_bins": 0,
            "ece_num_nonempty_bins": 0,
            "ece_reliable": False,
            "score_calibration": calibration,
        }
    num_bins = max(1, int(num_bins))
    edges = np.linspace(0.0, 1.0, num_bins + 1)
    rows: list[dict[str, float | int | str]] = []
    ece = 0.0
    nonempty_bins = 0
    for bin_idx in range(num_bins):
        lo = edges[bin_idx]
        hi = edges[bin_idx + 1]
        if bin_idx == num_bins - 1:
            mask = (score_arr >= lo) & (score_arr <= hi)
        else:
            mask = (score_arr >= lo) & (score_arr < hi)
        count = int(np.sum(mask))
        if count > 0:
            nonempty_bins += 1
            avg_score = float(np.mean(score_arr[mask]))
            success_rate = float(np.mean(success_arr[mask]))
            finite_support = support_arr[mask][np.isfinite(support_arr[mask])]
            avg_support = float(np.mean(finite_support)) if finite_support.size else float("nan")
            ece += count / n * abs(avg_score - success_rate)
        else:
            avg_score = float("nan")
            success_rate = float("nan")
            avg_support = float("nan")
        rows.append(
            {
                "bin": bin_idx,
                "bin_lower": float(lo),
                "bin_upper": float(hi),
                "count": count,
                "avg_score": avg_score,
                "success_rate": success_rate,
                "failure_rate": float(1.0 - success_rate) if count > 0 else float("nan"),
                "avg_action_support_distance": avg_support,
                "score_calibration": calibration,
            }
        )
    return rows, {
        "ece": float(ece),
        "ece_raw": float(ece),
        "num_examples": n,
        "ece_num_probe_rows": n,
        "num_nonempty_bins": int(nonempty_bins),
        "ece_num_nonempty_bins": int(nonempty_bins),
        "ece_reliable": bool(n >= 100 and nonempty_bins >= 3),
        "score_calibration": calibration,
        "num_bins": num_bins,
    }


def _rankdata(values: np.ndarray) -> np.ndarray:
    """Average-rank implementation for small diagnostic arrays."""
    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    order = np.argsort(arr, kind="mergesort")
    ranks = np.empty(arr.shape[0], dtype=np.float64)
    sorted_values = arr[order]
    start = 0
    while start < arr.shape[0]:
        end = start + 1
        while end < arr.shape[0] and sorted_values[end] == sorted_values[start]:
            end += 1
        ranks[order[start:end]] = 0.5 * (start + end - 1) + 1.0
        start = end
    return ranks


def _safe_corr(x: np.ndarray, y: np.ndarray) -> float:
    x_arr = np.asarray(x, dtype=np.float64).reshape(-1)
    y_arr = np.asarray(y, dtype=np.float64).reshape(-1)
    n = min(x_arr.size, y_arr.size)
    if n < 3:
        return float("nan")
    x_arr = x_arr[:n]
    y_arr = y_arr[:n]
    valid = np.isfinite(x_arr) & np.isfinite(y_arr)
    if int(np.sum(valid)) < 3:
        return float("nan")
    x_arr = x_arr[valid]
    y_arr = y_arr[valid]
    if float(np.std(x_arr)) <= 1e-12 or float(np.std(y_arr)) <= 1e-12:
        return float("nan")
    return float(np.corrcoef(x_arr, y_arr)[0, 1])


def _binary_auc(scores: np.ndarray, labels: np.ndarray) -> float:
    score_arr = np.asarray(scores, dtype=np.float64).reshape(-1)
    label_arr = np.asarray(labels, dtype=np.float64).reshape(-1)
    n = min(score_arr.size, label_arr.size)
    if n <= 0:
        return float("nan")
    score_arr = score_arr[:n]
    label_arr = label_arr[:n]
    valid = np.isfinite(score_arr) & np.isfinite(label_arr)
    score_arr = score_arr[valid]
    label_arr = label_arr[valid] >= 0.5
    positives = int(np.sum(label_arr))
    negatives = int(label_arr.size - positives)
    if positives == 0 or negatives == 0:
        return float("nan")
    ranks = _rankdata(score_arr)
    pos_rank_sum = float(np.sum(ranks[label_arr]))
    return float((pos_rank_sum - positives * (positives + 1) / 2.0) / (positives * negatives))


def compute_score_quantile_bins(
    scores: np.ndarray,
    successes: np.ndarray,
    *,
    support_distances: np.ndarray | None = None,
    num_bins: int = 10,
) -> list[dict[str, float | int]]:
    """Computes score-success calibration over rank/quantile bins."""
    score_arr, _ = normalize_scores_for_ece(scores)
    success_arr = np.asarray(successes, dtype=np.float64).reshape(-1)
    if support_distances is None:
        support_arr = np.full_like(score_arr, np.nan, dtype=np.float64)
    else:
        support_arr = np.asarray(support_distances, dtype=np.float64).reshape(-1)
    n = min(score_arr.size, success_arr.size, support_arr.size)
    if n <= 0:
        return []
    score_arr = score_arr[:n]
    success_arr = success_arr[:n]
    support_arr = support_arr[:n]
    valid = np.isfinite(score_arr) & np.isfinite(success_arr)
    score_arr = score_arr[valid]
    success_arr = success_arr[valid]
    support_arr = support_arr[valid]
    n = int(score_arr.size)
    if n <= 0:
        return []
    num_bins = max(1, min(int(num_bins), n))
    order = np.argsort(score_arr)
    splits = np.array_split(order, num_bins)
    rows: list[dict[str, float | int]] = []
    for bin_idx, idx in enumerate(splits):
        if idx.size == 0:
            continue
        finite_support = support_arr[idx][np.isfinite(support_arr[idx])]
        rows.append(
            {
                "score_quantile_bin": int(bin_idx),
                "count": int(idx.size),
                "avg_score": float(np.mean(score_arr[idx])),
                "success_rate": float(np.mean(success_arr[idx])),
                "failure_rate": float(1.0 - np.mean(success_arr[idx])),
                "avg_support_distance": float(np.mean(finite_support)) if finite_support.size else float("nan"),
            }
        )
    return rows


def compute_score_rank_metrics(
    scores: np.ndarray,
    successes: np.ndarray,
    *,
    support_distances: np.ndarray | None = None,
    high_score_mask: np.ndarray | None = None,
) -> dict[str, float | int]:
    """Computes ordering diagnostics for score-success reliability."""
    score_arr, _ = normalize_scores_for_ece(scores)
    success_arr = np.asarray(successes, dtype=np.float64).reshape(-1)
    if support_distances is None:
        support_arr = np.full_like(score_arr, np.nan, dtype=np.float64)
    else:
        support_arr = np.asarray(support_distances, dtype=np.float64).reshape(-1)
    n = min(score_arr.size, success_arr.size, support_arr.size)
    if n <= 0:
        return {
            "rank_num_rows": 0,
            "success_top_10pct_score": float("nan"),
            "success_mid_10pct_score": float("nan"),
            "success_bottom_10pct_score": float("nan"),
            "high_score_failure_rate_filtered": float("nan"),
            "spearman_score_success": float("nan"),
            "score_auc_for_success": float("nan"),
        }
    score_arr = score_arr[:n]
    success_arr = success_arr[:n]
    support_arr = support_arr[:n]
    valid = np.isfinite(score_arr) & np.isfinite(success_arr)
    score_arr = score_arr[valid]
    success_arr = success_arr[valid]
    support_arr = support_arr[valid]
    n = int(score_arr.size)
    if n <= 0:
        return {"rank_num_rows": 0}
    order = np.argsort(score_arr)
    width = max(1, int(np.ceil(0.10 * n)))
    bottom_idx = order[:width]
    top_idx = order[-width:]
    mid_start = max(0, int(np.floor(0.45 * n)))
    mid_idx = order[mid_start : min(n, mid_start + width)]
    if high_score_mask is not None:
        mask_arr = np.asarray(high_score_mask, dtype=bool).reshape(-1)[: len(valid)]
        mask_arr = mask_arr[valid]
        filtered = mask_arr
    else:
        cutoff = float(np.percentile(score_arr, 90))
        filtered = score_arr >= cutoff
    filtered_count = int(np.sum(filtered))
    metrics: dict[str, float | int] = {
        "rank_num_rows": n,
        "success_top_10pct_score": float(np.mean(success_arr[top_idx])) if top_idx.size else float("nan"),
        "success_mid_10pct_score": float(np.mean(success_arr[mid_idx])) if mid_idx.size else float("nan"),
        "success_bottom_10pct_score": float(np.mean(success_arr[bottom_idx])) if bottom_idx.size else float("nan"),
        "high_score_failure_rate_filtered": float(np.mean(1.0 - success_arr[filtered])) if filtered_count else float("nan"),
        "high_score_filtered_count": filtered_count,
        "spearman_score_success": _safe_corr(_rankdata(score_arr), _rankdata(success_arr)) if n >= 3 else float("nan"),
        "score_auc_for_success": _binary_auc(score_arr, success_arr) if n >= 3 else float("nan"),
        "avg_support_distance_top_10pct_score": float(np.nanmean(support_arr[top_idx])) if top_idx.size else float("nan"),
    }
    return metrics


def compute_batch_support_distances(
    obs: np.ndarray,
    goals: np.ndarray,
    replay_actions: np.ndarray,
    actor_actions: np.ndarray,
    *,
    mode: str = "none",
    knn_k: int = 5,
) -> np.ndarray:
    """Computes a simple in-batch action support distance.

    `batch_l2` compares each actor action to its paired replay action. `batch_knn`
    first finds nearest in-batch state-goal neighbors and then measures distance
    to their replay actions.
    """
    replay_actions = np.asarray(replay_actions, dtype=np.float32)
    actor_actions = np.asarray(actor_actions, dtype=np.float32)
    if actor_actions.shape != replay_actions.shape:
        raise ValueError(f"actor_actions shape {actor_actions.shape} != replay_actions shape {replay_actions.shape}")
    if mode == "none":
        return np.zeros((actor_actions.shape[0],), dtype=np.float32)
    if mode == "batch_l2":
        return np.sum(np.square(actor_actions - replay_actions), axis=-1).astype(np.float32)
    if mode != "batch_knn":
        raise ValueError("diag_support_mode must be one of none, batch_l2, batch_knn")
    obs = np.asarray(obs, dtype=np.float32)
    goals = np.asarray(goals, dtype=np.float32)
    state_goal = np.concatenate([obs.reshape((obs.shape[0], -1)), goals.reshape((goals.shape[0], -1))], axis=-1)
    sg_dist = np.sum(np.square(state_goal[:, None, :] - state_goal[None, :, :]), axis=-1)
    k = max(1, min(int(knn_k), replay_actions.shape[0]))
    nn_idx = np.argpartition(sg_dist, kth=k - 1, axis=1)[:, :k]
    candidate_actions = replay_actions[nn_idx]
    action_dist = np.sum(np.square(actor_actions[:, None, :] - candidate_actions), axis=-1)
    return np.min(action_dist, axis=1).astype(np.float32)


def e2e_action_gap_diagnostics(
    agent: ECGCRLAgent,
    batch: dict[str, np.ndarray],
    *,
    support_mode: str = "none",
    knn_k: int = 5,
    support_violation_threshold: float = 1.0,
) -> tuple[Dict[str, float], dict[str, np.ndarray]]:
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
    actor_actions = np.asarray(policy_scores["actions"], dtype=np.float32)
    support_distances = compute_batch_support_distances(
        batch["obs"],
        batch["future_goals"],
        batch["actions"],
        actor_actions,
        mode=support_mode,
        knn_k=knn_k,
    )
    action_l2 = np.sum(np.square(actor_actions - batch["actions"]), axis=-1)
    gap = replay_action_score - policy_action_score
    metrics: Dict[str, float] = {
        "diag/score_replay_action_proxy": float(np.mean(replay_action_score)),
        "diag/score_policy_action_proxy": float(np.mean(policy_action_score)),
        "diag/score_action_proxy_gap": float(np.mean(gap)),
        "diag/abs_score_action_proxy_gap": float(np.mean(np.abs(gap))),
        # Backward-compatible score names. These are action-conditioned score
        # proxies, not Bellman Q values.
        "diag/score_action_gap": float(np.mean(gap)),
        "diag/abs_score_action_gap": float(np.mean(np.abs(gap))),
        "diag/policy_action_l2_to_replay_action": float(np.mean(action_l2)),
        "diag/action_support_distance": float(np.mean(support_distances)),
        "diag/support_violation_rate": float(np.mean(support_distances > float(support_violation_threshold))),
        "diag/support_violation_threshold": float(support_violation_threshold),
        "diag/critic_action_conditioned": 1.0,
        "diag/action_q_semantics_verified": 0.0,
    }
    metrics.update(scalar_stats("diag/score_action_proxy_gap", gap))
    metrics.update(scalar_stats("diag/abs_score_action_proxy_gap", np.abs(gap)))
    metrics.update(scalar_stats("diag/score_action_gap", gap))
    metrics.update(scalar_stats("diag/abs_score_action_gap", np.abs(gap)))
    metrics.update(scalar_stats("diag/policy_action_l2_to_replay_action", action_l2))
    metrics.update(scalar_stats("diag/action_support_distance", support_distances))
    arrays = {
        "replay_action_score": replay_action_score.astype(np.float32),
        "policy_action_score": policy_action_score.astype(np.float32),
        "score_replay_action_proxy": replay_action_score.astype(np.float32),
        "score_policy_action_proxy": policy_action_score.astype(np.float32),
        "score_action_proxy_gap": gap.astype(np.float32),
        "score_action_gap": gap.astype(np.float32),
        "actor_actions": actor_actions.astype(np.float32),
        "support_distances": support_distances.astype(np.float32),
        "future_successes": np.asarray(batch.get("future_successes", np.zeros_like(gap)), dtype=np.float32).reshape(-1),
    }
    return metrics, arrays


def append_csv_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    fieldnames: list[str] = []
    old_rows: list[dict[str, Any]] = []
    if exists:
        with open(path, "r", newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            fieldnames = list(reader.fieldnames or [])
            old_rows = list(reader)
    original_fieldnames = list(fieldnames)
    for row in rows:
        for key in row.keys():
            if key not in fieldnames:
                fieldnames.append(key)
    schema_changed = fieldnames != original_fieldnames
    mode = "w" if old_rows or not exists or schema_changed else "a"
    with open(path, mode, newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if mode == "w":
            writer.writeheader()
            for old in old_rows:
                writer.writerow({key: old.get(key, "") for key in fieldnames})
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fieldnames})


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)


def extract_arm_push_object_state(obs: np.ndarray, goal: np.ndarray) -> dict[str, np.ndarray] | None:
    obs_arr = np.asarray(obs, dtype=np.float32).reshape(-1)
    goal_arr = np.asarray(goal, dtype=np.float32).reshape(-1)
    if obs_arr.shape[0] < 13 or goal_arr.shape[0] < 3:
        return None
    return {
        "object_pos": obs_arr[:3],
        "goal_pos": goal_arr[:3],
        "ee_pos": obs_arr[10:13],
    }


def arm_push_object_metrics_from_trace(
    observations: list[np.ndarray],
    goal: np.ndarray,
    *,
    near_threshold: float = 0.10,
) -> dict[str, float] | None:
    if not observations:
        return None
    first = extract_arm_push_object_state(observations[0], goal)
    last = extract_arm_push_object_state(observations[-1], goal)
    if first is None or last is None:
        return None
    near_steps = 0
    ee_distances = []
    for obs in observations:
        state = extract_arm_push_object_state(obs, goal)
        if state is None:
            continue
        dist = float(np.linalg.norm(state["ee_pos"] - state["object_pos"]))
        ee_distances.append(dist)
        near_steps += int(dist <= near_threshold)
    init_obj = first["object_pos"]
    final_obj = last["object_pos"]
    goal_pos = first["goal_pos"]
    to_goal = goal_pos - init_obj
    to_goal_norm = float(np.linalg.norm(to_goal))
    direction = to_goal / max(to_goal_norm, 1e-6)
    displacement = final_obj - init_obj
    displacement_toward_goal = float(np.dot(displacement, direction))
    initial_goal_distance = float(np.linalg.norm(init_obj - goal_pos))
    final_goal_distance = float(np.linalg.norm(final_obj - goal_pos))
    improvement = initial_goal_distance - final_goal_distance
    return {
        "ee_object_distance": float(np.mean(ee_distances)) if ee_distances else float("nan"),
        "near_object_time": float(near_steps / max(1, len(observations))),
        "proxy_contact_frequency": float(near_steps / max(1, len(observations))),
        "initial_object_goal_distance": initial_goal_distance,
        "object_goal_distance_initial": initial_goal_distance,
        "object_goal_distance_final": final_goal_distance,
        "object_goal_distance_improvement": float(improvement),
        "object_displacement_toward_goal": displacement_toward_goal,
        "wrong_direction_push_rate": float(displacement_toward_goal < -1e-4 or improvement < -1e-4),
    }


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


def run_high_score_probe_evaluator(
    env,
    agent: ECGCRLAgent,
    replay: TrajectoryReplayBuffer,
    *,
    env_step: int,
    batch_size: int = 64,
    horizon: int = 64,
    top_score_fraction: float = 0.10,
    support_mode: str = "none",
    knn_k: int = 5,
    include_object_metrics: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any], list[dict[str, Any]]]:
    """Rolls out high-score and random replay candidates with the current actor."""
    if replay.num_transitions <= 0 or batch_size <= 0:
        return [], {
            "diag/high_score_failure_rate": 0.0,
            "diag/high_score_failure_count": 0.0,
            "diag/high_score_probe_count": 0.0,
            "diag/probe_warning": "empty_replay_or_zero_batch",
        }, []
    n = min(int(batch_size), int(replay.num_transitions))
    batch = replay.sample(n)
    metrics, arrays = e2e_action_gap_diagnostics(
        agent,
        batch,
        support_mode=support_mode,
        knn_k=knn_k,
    )
    del metrics
    scores = arrays["policy_action_score"]
    support_distances = arrays["support_distances"]
    candidate_count = max(1, int(np.ceil(n * float(top_score_fraction))))
    candidate_count = min(candidate_count, n)
    order = np.argsort(-scores)
    high_indices = order[:candidate_count]
    low_indices = order[-candidate_count:]
    rng = getattr(agent, "np_rng", np.random.default_rng(0))
    random_indices = rng.choice(np.arange(n), size=candidate_count, replace=False if candidate_count <= n else True)
    groups = [
        ("high_score", high_indices),
        ("random_score", np.asarray(random_indices, dtype=np.int64)),
        ("low_score", low_indices),
    ]
    reset_states = batch.get("reset_states")
    supports_replay_reset = reset_states is not None and hasattr(env, "reset_to")
    rows: list[dict[str, Any]] = []
    object_rows: list[dict[str, Any]] = []
    warning = "" if supports_replay_reset else "replay_reset_unavailable_using_eval_start_state"
    max_steps = max(1, int(horizon))
    success_threshold = float(getattr(env, "success_threshold", getattr(getattr(env, "cfg", object()), "goal_threshold", 0.0)))
    env_name = str(getattr(env, "name", getattr(getattr(env, "cfg", object()), "name", "")))
    for probe_type, indices in groups:
        for rank, idx_raw in enumerate(indices.tolist()):
            idx = int(idx_raw)
            goal = np.asarray(batch["future_goals"][idx], dtype=np.float32)
            used_replay_reset = False
            reset_mode = "unknown"
            if supports_replay_reset:
                try:
                    obs, rollout_goal = env.reset_to(batch["obs"][idx], goal, reset_state=reset_states[idx])
                    used_replay_reset = True
                    reset_mode = "replay_state"
                except TypeError:
                    obs, rollout_goal = env.reset_to(batch["obs"][idx], goal)
                    used_replay_reset = True
                    reset_mode = "replay_state"
                except Exception as exc:
                    warning = f"replay_reset_failed_using_eval_start_state:{type(exc).__name__}"
                    try:
                        obs, rollout_goal = env.reset(goal=goal)
                        reset_mode = "eval_start"
                    except TypeError:
                        obs, rollout_goal = env.reset()
                        goal = rollout_goal
                        reset_mode = "eval_start"
            else:
                try:
                    obs, rollout_goal = env.reset(goal=goal)
                    reset_mode = "eval_start"
                except TypeError:
                    obs, rollout_goal = env.reset()
                    goal = rollout_goal
                    reset_mode = "eval_start"
            observations = [np.asarray(obs, dtype=np.float32)]
            success = 0.0
            initial_goal_distance = float(env.distance(obs, rollout_goal)) if hasattr(env, "distance") else float("nan")
            initial_object_goal_distance = float("nan")
            if env_name.startswith("arm_push"):
                object_state = extract_arm_push_object_state(obs, rollout_goal)
                if object_state is not None:
                    initial_object_goal_distance = float(np.linalg.norm(object_state["object_pos"] - object_state["goal_pos"]))
            near_goal_initial = bool(
                np.isfinite(initial_goal_distance)
                and initial_goal_distance <= success_threshold
                or (np.isfinite(initial_object_goal_distance) and initial_object_goal_distance <= success_threshold)
            )
            nontrivial_probe = bool(not near_goal_initial)
            final_distance = initial_goal_distance
            steps_taken = 0
            for step_idx in range(max_steps):
                action = agent.select_action(obs, rollout_goal, deterministic=True)
                obs, _, done, info = env.step(action)
                observations.append(np.asarray(obs, dtype=np.float32))
                steps_taken = step_idx + 1
                success = float(info.get("success", 0.0))
                final_distance = float(info.get("distance", final_distance))
                if done:
                    break
            probe_valid_for_h1 = bool(probe_type == "high_score" and nontrivial_probe and used_replay_reset)
            probe_valid_for_h4 = bool(
                env_name.startswith("arm_push") and nontrivial_probe and np.isfinite(initial_object_goal_distance)
            )
            row = {
                "env_step": int(env_step),
                "probe_type": probe_type,
                "candidate_rank": rank,
                "score": float(scores[idx]),
                "score_replay_action_proxy": float(arrays["score_replay_action_proxy"][idx]),
                "score_policy_action_proxy": float(arrays["score_policy_action_proxy"][idx]),
                "score_action_proxy_gap": float(arrays["score_action_proxy_gap"][idx]),
                "score_action_gap": float(arrays["score_action_gap"][idx]),
                "success": float(success),
                "failure": float(success < 0.5),
                "horizon": max_steps,
                "steps_taken": steps_taken,
                "action_support_distance": float(support_distances[idx]),
                "initial_goal_distance": initial_goal_distance,
                "initial_object_goal_distance": initial_object_goal_distance,
                "near_goal_initial": near_goal_initial,
                "nontrivial_probe": nontrivial_probe,
                "final_goal_distance": final_distance,
                "used_replay_reset": used_replay_reset,
                "reset_mode": reset_mode,
                "probe_valid_for_h1": probe_valid_for_h1,
                "probe_valid_for_h4": probe_valid_for_h4,
                "warning": warning,
            }
            if include_object_metrics and env_name.startswith("arm_push"):
                obj = arm_push_object_metrics_from_trace(observations, rollout_goal)
                if obj is None:
                    row["object_metrics_warning"] = "arm_push_observation_fields_unavailable"
                else:
                    row.update(obj)
                    if nontrivial_probe:
                        object_rows.append({**row, **obj})
            rows.append(row)
    high_rows = [row for row in rows if row["probe_type"] == "high_score"]
    valid_h1_rows = [row for row in high_rows if bool(row.get("probe_valid_for_h1", False))]
    valid_h4_rows = [row for row in rows if bool(row.get("probe_valid_for_h4", False))]
    raw_high_failures = float(sum(float(row["failure"]) for row in high_rows))
    filtered_high_failures = float(sum(float(row["failure"]) for row in valid_h1_rows))
    summary: dict[str, Any] = {
        "diag/raw_high_score_failure_rate": raw_high_failures / max(1, len(high_rows)),
        "diag/filtered_high_score_failure_rate": filtered_high_failures / max(1, len(valid_h1_rows)),
        "diag/high_score_failure_rate_for_h1": filtered_high_failures / max(1, len(valid_h1_rows)),
        "diag/high_score_failure_rate": filtered_high_failures / max(1, len(valid_h1_rows)),
        "diag/high_score_failure_count": filtered_high_failures,
        "diag/high_score_probe_count": float(len(valid_h1_rows)),
        "diag/raw_high_score_probe_count": float(len(high_rows)),
        "diag/num_raw_probe_rows": float(len(rows)),
        "diag/num_valid_h1_probe_rows": float(len(valid_h1_rows)),
        "diag/num_valid_h4_probe_rows": float(len(valid_h4_rows)),
        "diag/near_goal_initial_fraction": float(np.mean([row["near_goal_initial"] for row in rows])) if rows else 0.0,
        "diag/probe_count": float(len(rows)),
        "diag/probe_success_rate": float(np.mean([row["success"] for row in rows])) if rows else 0.0,
        "diag/probe_warning": warning,
    }
    for probe_type in ("high_score", "random_score", "low_score"):
        probe_rows = [row for row in rows if row["probe_type"] == probe_type]
        if probe_rows:
            summary[f"diag/{probe_type}_success_rate"] = float(np.mean([row["success"] for row in probe_rows]))
            summary[f"diag/{probe_type}_avg_score"] = float(np.mean([row["score"] for row in probe_rows]))
            summary[f"diag/{probe_type}_avg_support_distance"] = float(
                np.mean([row["action_support_distance"] for row in probe_rows])
            )
    if object_rows:
        valid_object_rows = [row for row in object_rows if bool(row.get("probe_valid_for_h4", False))]
        for key in [
            "ee_object_distance",
            "near_object_time",
            "proxy_contact_frequency",
            "initial_object_goal_distance",
            "object_goal_distance_improvement",
            "object_displacement_toward_goal",
            "wrong_direction_push_rate",
        ]:
            rows_for_key = [float(row[key]) for row in valid_object_rows if key in row]
            if rows_for_key:
                summary[f"diag/object/{key}"] = float(np.mean(rows_for_key))
    return rows, summary, object_rows


def _sample_rows(arr: np.ndarray, sample_size: int, rng: np.random.Generator) -> np.ndarray:
    arr = np.asarray(arr, dtype=np.float32)
    if arr.shape[0] <= int(sample_size):
        return arr
    idx = rng.choice(np.arange(arr.shape[0]), size=int(sample_size), replace=False)
    return arr[idx]


def _knn_distances(query: np.ndarray, reference: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    query_arr = np.asarray(query, dtype=np.float32)
    ref_arr = np.asarray(reference, dtype=np.float32)
    if query_arr.ndim == 1:
        query_arr = query_arr[None, :]
    if ref_arr.ndim == 1:
        ref_arr = ref_arr[None, :]
    n = min(query_arr.shape[-1], ref_arr.shape[-1])
    if query_arr.shape[0] == 0 or ref_arr.shape[0] == 0 or n == 0:
        empty = np.full((query_arr.shape[0],), np.nan, dtype=np.float32)
        return empty, empty
    query_arr = query_arr[:, :n]
    ref_arr = ref_arr[:, :n]
    distances = np.linalg.norm(query_arr[:, None, :] - ref_arr[None, :, :], axis=-1)
    k = max(1, min(int(k), ref_arr.shape[0]))
    nearest = np.partition(distances, kth=k - 1, axis=1)[:, :k]
    return nearest[:, 0].astype(np.float32), np.mean(nearest, axis=1).astype(np.float32)


def _xy(values: np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[None, :]
    if arr.shape[-1] >= 2:
        return arr[..., :2]
    if arr.shape[-1] == 1:
        return np.concatenate([arr, np.zeros_like(arr)], axis=-1)
    return np.zeros((arr.shape[0], 2), dtype=np.float32)


def run_coverage_diagnostics(
    env,
    agent: ECGCRLAgent,
    replay: TrajectoryReplayBuffer,
    *,
    env_step: int,
    knn_k: int = 5,
    eval_goal_sample_size: int = 256,
    replay_goal_sample_size: int = 1024,
    candidate_batch_size: int = 256,
    support_mode: str = "none",
    support_knn_k: int = 5,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Compares eval-goal samples against replay achieved-goal coverage."""
    rng = getattr(agent, "np_rng", np.random.default_rng(0))
    if replay.goal_pool.shape[0] == 0:
        return [], [], {
            "env_step": int(env_step),
            "warning": "empty_replay_goal_pool",
            "eval_goal_covered_fraction": 0.0,
        }
    replay_goals = _sample_rows(replay.goal_pool, max(1, int(replay_goal_sample_size)), rng)
    eval_goals = []
    for _ in range(max(1, int(eval_goal_sample_size))):
        if hasattr(env, "sample_goal"):
            eval_goals.append(np.asarray(env.sample_goal(), dtype=np.float32).reshape(-1))
        else:
            eval_goals.append(replay_goals[int(rng.integers(0, replay_goals.shape[0]))])
    eval_goal_arr = np.stack(eval_goals, axis=0).astype(np.float32)
    k1, kk = _knn_distances(eval_goal_arr, replay_goals, knn_k)
    threshold = float(getattr(env, "success_threshold", getattr(getattr(env, "cfg", object()), "goal_threshold", 0.0)))
    eval_rows = [
        {
            "env_step": int(env_step),
            "eval_goal_index": int(i),
            "eval_goal_to_replay_knn_distance_k1": float(k1[i]),
            f"eval_goal_to_replay_knn_distance_k{max(1, int(knn_k))}_mean": float(kk[i]),
            "covered": bool(np.isfinite(k1[i]) and k1[i] <= threshold),
        }
        for i in range(eval_goal_arr.shape[0])
    ]
    candidate_rows: list[dict[str, Any]] = []
    high_score_knn = float("nan")
    corr_score_knn = float("nan")
    if replay.num_transitions > 0:
        n = min(max(1, int(candidate_batch_size)), int(replay.num_transitions))
        batch = replay.sample(n)
        _, arrays = e2e_action_gap_diagnostics(
            agent,
            batch,
            support_mode=support_mode,
            knn_k=support_knn_k,
        )
        candidate_goals = np.asarray(batch["future_goals"], dtype=np.float32)
        candidate_k1, _ = _knn_distances(candidate_goals, replay_goals, knn_k)
        scores = np.asarray(arrays["policy_action_score"], dtype=np.float32).reshape(-1)
        successes = np.asarray(batch.get("future_successes", np.zeros_like(scores)), dtype=np.float32).reshape(-1)
        order = np.argsort(-scores)
        high_count = max(1, int(np.ceil(0.10 * len(scores))))
        high_score_knn = float(np.nanmean(candidate_k1[order[:high_count]]))
        corr_score_knn = _safe_corr(scores, candidate_k1)
        for i in range(len(scores)):
            candidate_rows.append(
                {
                    "env_step": int(env_step),
                    "candidate_index": int(i),
                    "score": float(scores[i]),
                    "success": float(successes[i]) if i < len(successes) else float("nan"),
                    "replay_goal_knn_distance_k1": float(candidate_k1[i]),
                    "action_support_distance": float(arrays["support_distances"][i]),
                    "score_vs_replay_goal_knn_distance": float(candidate_k1[i]),
                    "high_score_candidate_replay_goal_knn_distance": float(candidate_k1[i]) if i in set(order[:high_count].tolist()) else float("nan"),
                }
            )
    finite_k1 = k1[np.isfinite(k1)]
    finite_kk = kk[np.isfinite(kk)]
    summary = {
        "env_step": int(env_step),
        "eval_goal_sample_size": int(eval_goal_arr.shape[0]),
        "replay_goal_sample_size": int(replay_goals.shape[0]),
        "diag_coverage_knn_k": int(knn_k),
        "eval_goal_to_replay_knn_distance_k1": float(np.mean(finite_k1)) if finite_k1.size else float("nan"),
        "eval_goal_to_replay_knn_distance_k5_mean": float(np.mean(finite_kk)) if finite_kk.size else float("nan"),
        "eval_goal_to_replay_knn_distance_p50": float(np.percentile(finite_k1, 50)) if finite_k1.size else float("nan"),
        "eval_goal_to_replay_knn_distance_p90": float(np.percentile(finite_k1, 90)) if finite_k1.size else float("nan"),
        "eval_goal_to_replay_knn_distance_p95": float(np.percentile(finite_k1, 95)) if finite_k1.size else float("nan"),
        "eval_goal_covered_fraction": float(np.mean(finite_k1 <= threshold)) if finite_k1.size else 0.0,
        "high_score_candidate_replay_goal_knn_distance": high_score_knn,
        "score_vs_replay_goal_knn_distance": corr_score_knn,
        "coverage_conclusion_allowed": bool(int(env_step) >= 100_000),
        "warning": "" if int(env_step) >= 100_000 else "debug_run_no_coverage_conclusion",
    }
    return eval_rows, candidate_rows, summary


def run_topology_diagnostics(
    env,
    agent: ECGCRLAgent,
    replay: TrajectoryReplayBuffer,
    *,
    env_step: int,
    candidate_count: int = 128,
    horizon: int | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Lightweight ant maze topology/stitching diagnostic over replay starts/goals."""
    env_name = str(getattr(env, "name", getattr(getattr(env, "cfg", object()), "name", "")))
    warnings: list[str] = []
    if "ant_big_maze" not in env_name:
        warnings.append(f"topology_requested_for_non_ant_big_maze:{env_name}")
    if replay.num_transitions <= 0:
        return [], {
            "env_step": int(env_step),
            "warning": "empty_replay",
            "corr_score_negative_euclidean_distance": float("nan"),
            "corr_score_rollout_success": float("nan"),
            "corr_euclidean_distance_rollout_success": float("nan"),
        }
    n = min(max(1, int(candidate_count)), int(replay.num_transitions))
    batch = replay.sample(n)
    policy_scores = agent.score_current_policy(batch["obs"], batch["future_goals"])
    scores = np.asarray(
        select_actor_score(
            agent.algo_cfg,
            policy_score=np.asarray(policy_scores["policy_mean"]).reshape(-1),
            evidence_score=np.asarray(policy_scores["evidence_mean"]).reshape(-1),
        )
    ).reshape(-1)
    starts = _xy(replay.achieved_goal(batch["obs"]))
    goals = _xy(batch["future_goals"])
    euclidean = np.linalg.norm(starts - goals, axis=-1)
    reset_states = batch.get("reset_states")
    can_probe = reset_states is not None and hasattr(env, "reset_to")
    if not can_probe:
        warnings.append("rollout_probe_unavailable_no_replay_reset")
    warnings.append("wall_or_map_geometry_not_available")
    warnings.append("replay_graph_distance_not_computed")
    max_steps = int(horizon or getattr(getattr(env, "cfg", object()), "max_episode_steps", 0) or 1)
    rows: list[dict[str, Any]] = []
    rollout_successes: list[float] = []
    final_distances: list[float] = []
    for i in range(n):
        rollout_success = float("nan")
        final_goal_distance = float("nan")
        if can_probe:
            try:
                obs, goal = env.reset_to(batch["obs"][i], batch["future_goals"][i], reset_state=reset_states[i])
                final_goal_distance = float(env.distance(obs, goal)) if hasattr(env, "distance") else float("nan")
                success = 0.0
                for _ in range(max(1, max_steps)):
                    action = agent.select_action(obs, goal, deterministic=True)
                    obs, _, done, info = env.step(action)
                    success = float(info.get("success", 0.0))
                    final_goal_distance = float(info.get("distance", final_goal_distance))
                    if done:
                        break
                rollout_success = float(success)
            except Exception as exc:
                if len(warnings) < 8:
                    warnings.append(f"rollout_probe_failed:{type(exc).__name__}")
        rollout_successes.append(rollout_success)
        final_distances.append(final_goal_distance)
        rows.append(
            {
                "env_step": int(env_step),
                "candidate_index": int(i),
                "start_xy": f"{float(starts[i, 0]):.6g}|{float(starts[i, 1]):.6g}",
                "goal_xy": f"{float(goals[i, 0]):.6g}|{float(goals[i, 1]):.6g}",
                "start_x": float(starts[i, 0]),
                "start_y": float(starts[i, 1]),
                "goal_x": float(goals[i, 0]),
                "goal_y": float(goals[i, 1]),
                "euclidean_distance": float(euclidean[i]),
                "score": float(scores[i]),
                "rollout_success": rollout_success,
                "final_goal_distance": final_goal_distance,
                "warning": "|".join(warnings),
            }
        )
    rollout_arr = np.asarray(rollout_successes, dtype=np.float64)
    finite_rollout = np.isfinite(rollout_arr)
    summary = {
        "env_step": int(env_step),
        "candidate_count": int(n),
        "corr_score_negative_euclidean_distance": _safe_corr(scores, -euclidean),
        "corr_score_rollout_success": _safe_corr(scores[finite_rollout], rollout_arr[finite_rollout]) if np.sum(finite_rollout) >= 3 else float("nan"),
        "corr_euclidean_distance_rollout_success": _safe_corr(euclidean[finite_rollout], rollout_arr[finite_rollout])
        if np.sum(finite_rollout) >= 3
        else float("nan"),
        "disconnected_fraction": float("nan"),
        "corr_score_negative_graph_distance": float("nan"),
        "topology_conclusion_allowed": bool(int(env_step) >= 100_000 and "ant_big_maze" in env_name),
        "warning": "|".join(dict.fromkeys(warnings)),
    }
    return rows, summary
