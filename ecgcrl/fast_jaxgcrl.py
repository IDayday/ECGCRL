"""Native JaxGCRL-style fast training path for ECGCRL.

This module keeps ECGCRL's actor, critic, losses, and optimizer, while moving
the expensive online loop into JAX: vectorized env rollout, JAX replay insert
and sample, future-goal relabeling, and scanned gradient updates.
"""

from __future__ import annotations

import csv
import hashlib
import importlib.util
import inspect
import json
import math
import os
from pathlib import Path
import pickle
import socket
import time
from typing import Any, NamedTuple

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
_ENABLE_XLA_CACHE = os.environ.get("ECGCRL_ENABLE_XLA_CACHE", "").lower() in {"1", "true", "yes"}
_ENABLE_XLA_CACHE = _ENABLE_XLA_CACHE or bool(os.environ.get("JAX_COMPILATION_CACHE_DIR"))
if _ENABLE_XLA_CACHE:
    os.environ.setdefault("JAX_COMPILATION_CACHE_DIR", str((Path.cwd() / ".jax_cache" / "ecgcrl_v2").resolve()))
    os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS", "1")

from brax import envs
from brax.envs import PipelineEnv, State, Wrapper
import jax
import jax.numpy as jnp
import numpy as np
import yaml

try:
    if _ENABLE_XLA_CACHE:
        Path(os.environ["JAX_COMPILATION_CACHE_DIR"]).mkdir(parents=True, exist_ok=True)
        jax.config.update("jax_enable_compilation_cache", True)
        jax.config.update("jax_compilation_cache_dir", os.environ["JAX_COMPILATION_CACHE_DIR"])
        jax.config.update(
            "jax_persistent_cache_min_compile_time_secs",
            float(os.environ.get("JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS", "1")),
        )
except Exception:
    pass

from .config import (
    ExperimentConfig,
    calibration_budget_ratio,
    calibration_enabled,
    calibration_interval_steps,
    calibration_rollout_horizon,
    calibration_start_step,
    dataclass_to_dict,
    save_config,
)
from .diagnostics import (
    append_csv_rows,
    arm_push_object_metrics_from_trace,
    compute_batch_support_distances,
    compute_score_bins,
    compute_score_quantile_bins,
    compute_score_rank_metrics,
    write_json,
)
from .envs.jaxgcrl_adapter import (
    _ENV_SPECS,
    _load_env_module,
    _temporary_cwd,
    canonical_jaxgcrl_name,
    env_runtime_cwd,
    find_jaxgcrl_root,
)
from .jax_utils import adam_init, adam_update
from .losses import actor_loss, evidence_policy_critic_loss, select_actor_score
from .networks import actor_apply, critic_score_dict, init_agent_params


class TrajectoryIdWrapper(Wrapper):
    def __init__(self, env: PipelineEnv):
        super().__init__(env)

    def reset(self, rng: jax.Array) -> State:
        state = self.env.reset(rng)
        state.info["traj_id"] = jnp.zeros(rng.shape[:-1])
        return state

    def step(self, state: State, action: jax.Array) -> State:
        if "steps" in state.info:
            traj_id = state.info["traj_id"] + jnp.where(state.info["steps"], 0, 1)
        else:
            traj_id = state.info["traj_id"]
        state = self.env.step(state, action)
        state.info["traj_id"] = traj_id
        return state


class Transition(NamedTuple):
    observation: jnp.ndarray
    action: jnp.ndarray
    reward: jnp.ndarray
    discount: jnp.ndarray
    extras: dict[str, Any] = {}


class FastTrainingState(NamedTuple):
    env_steps: jnp.ndarray
    online_env_steps: jnp.ndarray
    calibration_env_steps: jnp.ndarray
    next_calibration_step: jnp.ndarray
    gradient_steps: jnp.ndarray
    params: dict[str, Any]
    actor_opt: Any
    critic_opt: Any


class FastCalibrationBuffer(NamedTuple):
    obs: jnp.ndarray
    goals: jnp.ndarray
    actions: jnp.ndarray
    successes: jnp.ndarray
    steps: jnp.ndarray
    score_before: jnp.ndarray
    success_bonus: jnp.ndarray
    failure_penalty: jnp.ndarray
    insert_position: jnp.ndarray
    size: jnp.ndarray


def _csv_append(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    if not exists:
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(row.keys()))
            writer.writeheader()
            writer.writerow(row)
        return
    with open(path, "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fieldnames = list(reader.fieldnames or [])
        rows = list(reader)
    new_keys = [k for k in row if k not in fieldnames]
    if new_keys:
        fieldnames.extend(new_keys)
        rows.append({k: row.get(k, "") for k in fieldnames})
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
    else:
        with open(path, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writerow({k: row.get(k, "") for k in fieldnames})


def _jsonl_append(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _sanitize_value(value: Any) -> Any:
    if isinstance(value, (np.floating, float)):
        value = float(value)
        return value if np.isfinite(value) else 0.0
    if isinstance(value, (np.integer, int)):
        return int(value)
    return value


def _sanitize_row(row: dict[str, Any]) -> dict[str, Any]:
    return {k: _sanitize_value(v) for k, v in row.items()}


def _as_float_dict(metrics: dict[str, Any]) -> dict[str, float]:
    out: dict[str, float] = {}
    for key, value in metrics.items():
        try:
            scalar = float(np.asarray(jax.device_get(value)))
        except Exception:
            continue
        out[key] = scalar if math.isfinite(scalar) else 0.0
    return out


def _fast_knn_distances(query: np.ndarray, reference: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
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


def _arm_push_object_candidate_diagnostics(
    cfg: ExperimentConfig,
    env_step: int,
    arrays: dict[str, np.ndarray],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    obs = np.asarray(arrays.get("obs", []), dtype=np.float32)
    goals = np.asarray(arrays.get("future_goals", []), dtype=np.float32)
    scores = np.asarray(arrays.get("policy_action_score", []), dtype=np.float32).reshape(-1)
    support = np.asarray(arrays.get("support_distances", []), dtype=np.float32).reshape(-1)
    successes = np.asarray(arrays.get("future_successes", []), dtype=np.float32).reshape(-1)
    if obs.ndim != 2 or obs.shape[1] < 13 or goals.ndim != 2 or goals.shape[1] < 3 or scores.size == 0:
        return [], {
            "env_step": env_step,
            "warning": "arm_push_object_candidate_fields_unavailable",
            "candidate_count": int(scores.size),
        }

    count = min(obs.shape[0], goals.shape[0], scores.size)
    obs = obs[:count]
    goals = goals[:count]
    scores = scores[:count]
    object_pos = obs[:, :3]
    ee_pos = obs[:, 10:13]
    object_future_goal_distance = np.linalg.norm(object_pos - goals[:, :3], axis=-1)
    ee_object_distance = np.linalg.norm(ee_pos - object_pos, axis=-1)
    support = support[:count] if support.size >= count else np.full((count,), np.nan, dtype=np.float32)
    successes = successes[:count] if successes.size >= count else np.full((count,), np.nan, dtype=np.float32)
    success_threshold = float(cfg.env.goal_threshold)
    contact_threshold = 0.10
    high_count = max(1, int(math.ceil(0.10 * count)))
    order = np.argsort(-scores)
    high_mask = np.zeros((count,), dtype=bool)
    high_mask[order[:high_count]] = True
    nontrivial = object_future_goal_distance > success_threshold
    near_object = ee_object_distance <= contact_threshold

    def percentile(values: np.ndarray, q: float) -> float:
        finite_values = values[np.isfinite(values)]
        return float(np.percentile(finite_values, q)) if finite_values.size else float("nan")

    def corr(a: np.ndarray, b: np.ndarray) -> float:
        mask = np.isfinite(a) & np.isfinite(b)
        if np.sum(mask) < 3 or np.std(a[mask]) <= 1e-12 or np.std(b[mask]) <= 1e-12:
            return float("nan")
        return float(np.corrcoef(a[mask], b[mask])[0, 1])

    rows = [
        {
            "env_step": env_step,
            "candidate_index": int(i),
            "score": float(scores[i]),
            "future_success": float(successes[i]) if i < successes.size else float("nan"),
            "object_future_goal_distance": float(object_future_goal_distance[i]),
            "object_nontrivial_candidate": bool(nontrivial[i]),
            "ee_object_distance": float(ee_object_distance[i]),
            "near_object": bool(near_object[i]),
            "high_score_candidate": bool(high_mask[i]),
            "action_support_distance": float(support[i]) if i < support.size else float("nan"),
        }
        for i in range(count)
    ]
    summary = {
        "env_step": env_step,
        "candidate_count": int(count),
        "success_threshold": success_threshold,
        "contact_threshold": contact_threshold,
        "object_future_goal_distance_p50": percentile(object_future_goal_distance, 50),
        "object_future_goal_distance_p90": percentile(object_future_goal_distance, 90),
        "object_future_goal_distance_p95": percentile(object_future_goal_distance, 95),
        "object_future_goal_distance_max": float(np.max(object_future_goal_distance)) if count else float("nan"),
        "object_nontrivial_candidate_fraction": float(np.mean(nontrivial)) if count else 0.0,
        "object_nontrivial_candidate_count": int(np.sum(nontrivial)),
        "near_object_fraction": float(np.mean(near_object)) if count else 0.0,
        "ee_object_distance_p10": percentile(ee_object_distance, 10),
        "ee_object_distance_p50": percentile(ee_object_distance, 50),
        "ee_object_distance_p90": percentile(ee_object_distance, 90),
        "high_score_object_nontrivial_fraction": float(np.mean(nontrivial[high_mask])) if high_count else 0.0,
        "high_score_near_object_fraction": float(np.mean(near_object[high_mask])) if high_count else 0.0,
        "score_vs_object_future_goal_distance_corr": corr(scores, object_future_goal_distance),
        "score_vs_ee_object_distance_corr": corr(scores, ee_object_distance),
        "future_success_rate": float(np.nanmean(successes)) if np.any(np.isfinite(successes)) else float("nan"),
        "future_success_nontrivial_fraction": float(np.mean(nontrivial[successes >= 0.5]))
        if np.any(successes >= 0.5)
        else 0.0,
        "diagnostic_conclusion_allowed": bool(int(env_step) >= 100_000),
        "warning": "object diagnostics are replay/hindsight candidate diagnostics; they do not train losses",
    }
    return rows, summary


def _connected_component_sizes(points: np.ndarray, threshold: float) -> list[int]:
    pts = np.asarray(points, dtype=np.float32)
    if pts.ndim != 2 or pts.shape[0] == 0:
        return []
    n = int(pts.shape[0])
    parent = list(range(n))
    size = [1] * n

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i: int, j: int) -> None:
        ri, rj = find(i), find(j)
        if ri == rj:
            return
        if size[ri] < size[rj]:
            ri, rj = rj, ri
        parent[rj] = ri
        size[ri] += size[rj]

    for i in range(n):
        distances = np.linalg.norm(pts[i + 1 :] - pts[i], axis=-1)
        for offset in np.flatnonzero(distances <= threshold):
            union(i, i + 1 + int(offset))
    counts: dict[int, int] = {}
    for i in range(n):
        root = find(i)
        counts[root] = counts.get(root, 0) + 1
    return sorted(counts.values(), reverse=True)


def _arm_push_frontier_diagnostics(
    cfg: ExperimentConfig,
    env_step: int,
    arrays: dict[str, np.ndarray],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    obs = np.asarray(arrays.get("obs", []), dtype=np.float32)
    future_goals = np.asarray(arrays.get("future_goals", []), dtype=np.float32)
    desired_goals = np.asarray(arrays.get("original_goals", []), dtype=np.float32)
    scores = np.asarray(arrays.get("policy_action_score", []), dtype=np.float32).reshape(-1)
    support = np.asarray(arrays.get("support_distances", []), dtype=np.float32).reshape(-1)
    if (
        obs.ndim != 2
        or obs.shape[1] < 13
        or future_goals.ndim != 2
        or future_goals.shape[1] < 3
        or desired_goals.ndim != 2
        or desired_goals.shape[1] < 3
        or scores.size == 0
    ):
        return [], {
            "env_step": env_step,
            "warning": "arm_push_frontier_fields_unavailable",
            "candidate_count": int(scores.size),
        }

    count = min(obs.shape[0], future_goals.shape[0], desired_goals.shape[0], scores.size)
    obs = obs[:count]
    future_goals = future_goals[:count, :3]
    desired_goals = desired_goals[:count, :3]
    scores = scores[:count]
    support = support[:count] if support.size >= count else np.full((count,), np.nan, dtype=np.float32)

    object_pos = obs[:count, :3]
    ee_pos = obs[:count, 10:13]
    success_threshold = float(cfg.env.goal_threshold)
    contact_threshold = 0.10
    graph_threshold = success_threshold

    object_displacement = np.linalg.norm(object_pos - future_goals, axis=-1)
    ee_object_distance = np.linalg.norm(ee_pos - object_pos, axis=-1)
    desired_k1, desired_k5 = _fast_knn_distances(desired_goals, object_pos, 5)
    future_k1, _ = _fast_knn_distances(future_goals, object_pos, 5)
    nontrivial = object_displacement > success_threshold
    near_object = ee_object_distance <= contact_threshold
    desired_covered = desired_k1 <= success_threshold
    frontier_candidate = (~desired_covered) & near_object
    high_count = max(1, int(math.ceil(0.10 * count)))
    order = np.argsort(-scores)
    high_mask = np.zeros((count,), dtype=bool)
    high_mask[order[:high_count]] = True
    component_sizes = _connected_component_sizes(object_pos, graph_threshold)

    def percentile(values: np.ndarray, q: float) -> float:
        finite_values = values[np.isfinite(values)]
        return float(np.percentile(finite_values, q)) if finite_values.size else float("nan")

    def corr(a: np.ndarray, b: np.ndarray) -> float:
        mask = np.isfinite(a) & np.isfinite(b)
        if np.sum(mask) < 3 or np.std(a[mask]) <= 1e-12 or np.std(b[mask]) <= 1e-12:
            return float("nan")
        return float(np.corrcoef(a[mask], b[mask])[0, 1])

    rows = [
        {
            "env_step": env_step,
            "candidate_index": int(i),
            "score": float(scores[i]),
            "object_x": float(object_pos[i, 0]),
            "object_y": float(object_pos[i, 1]),
            "object_z": float(object_pos[i, 2]),
            "desired_goal_x": float(desired_goals[i, 0]),
            "desired_goal_y": float(desired_goals[i, 1]),
            "desired_goal_z": float(desired_goals[i, 2]),
            "future_goal_x": float(future_goals[i, 0]),
            "future_goal_y": float(future_goals[i, 1]),
            "future_goal_z": float(future_goals[i, 2]),
            "object_future_goal_distance": float(object_displacement[i]),
            "object_nontrivial_candidate": bool(nontrivial[i]),
            "desired_goal_to_replay_object_knn_k1": float(desired_k1[i]),
            "desired_goal_to_replay_object_knn_k5_mean": float(desired_k5[i]),
            "desired_goal_covered": bool(desired_covered[i]),
            "ee_object_distance": float(ee_object_distance[i]),
            "near_object": bool(near_object[i]),
            "frontier_candidate": bool(frontier_candidate[i]),
            "high_score_candidate": bool(high_mask[i]),
            "action_support_distance": float(support[i]) if i < support.size else float("nan"),
            "future_goal_to_replay_object_knn_k1": float(future_k1[i]),
        }
        for i in range(count)
    ]
    summary = {
        "env_step": env_step,
        "candidate_count": int(count),
        "success_threshold": success_threshold,
        "contact_threshold": contact_threshold,
        "graph_threshold": graph_threshold,
        "object_displacement_p50": percentile(object_displacement, 50),
        "object_displacement_p90": percentile(object_displacement, 90),
        "object_displacement_p95": percentile(object_displacement, 95),
        "object_displacement_max": float(np.max(object_displacement)) if count else float("nan"),
        "replay_object_nontrivial_displacement_fraction": float(np.mean(nontrivial)) if count else 0.0,
        "desired_goal_to_replay_object_knn_p50": percentile(desired_k1, 50),
        "desired_goal_to_replay_object_knn_p90": percentile(desired_k1, 90),
        "desired_goal_to_replay_object_knn_p95": percentile(desired_k1, 95),
        "desired_goal_covered_fraction": float(np.mean(desired_covered)) if count else 0.0,
        "desired_goal_uncovered_fraction": float(np.mean(~desired_covered)) if count else 0.0,
        "future_goal_to_replay_object_knn_p95": percentile(future_k1, 95),
        "contact_ready_fraction": float(np.mean(near_object)) if count else 0.0,
        "frontier_candidate_fraction": float(np.mean(frontier_candidate)) if count else 0.0,
        "high_score_frontier_fraction": float(np.mean(frontier_candidate[high_mask])) if high_count else 0.0,
        "high_score_object_nontrivial_fraction": float(np.mean(nontrivial[high_mask])) if high_count else 0.0,
        "wasted_probe_candidate_ratio": float(np.mean(~nontrivial)) if count else 1.0,
        "replay_graph_component_count": int(len(component_sizes)),
        "replay_graph_largest_component_fraction": float(component_sizes[0] / count) if component_sizes else 0.0,
        "score_vs_desired_goal_knn_corr": corr(scores, desired_k1),
        "score_vs_object_displacement_corr": corr(scores, object_displacement),
        "diagnostic_conclusion_allowed": bool(int(env_step) >= 100_000),
        "warning": "frontier diagnostics use sampled replay desired goals as eval-goal relevance proxy",
    }
    return rows, summary


def _fast_action_diagnostics(
    cfg: ExperimentConfig,
    params: dict[str, Any],
    diag_batch: dict[str, jnp.ndarray],
) -> tuple[dict[str, float], dict[str, np.ndarray]]:
    obs_j = diag_batch["obs"]
    actions_j = diag_batch["actions"]
    goals_j = diag_batch["future_goals"]
    actor_actions_j = actor_apply(params["actor"], obs_j, goals_j)
    replay_scores = critic_score_dict(params["critic"], obs_j, actions_j, goals_j)
    policy_scores = critic_score_dict(params["critic"], obs_j, actor_actions_j, goals_j)
    replay_action_score_j = select_actor_score(
        cfg.algo,
        policy_score=replay_scores["policy_mean"],
        evidence_score=replay_scores["evidence_mean"],
    )
    policy_action_score_j = select_actor_score(
        cfg.algo,
        policy_score=policy_scores["policy_mean"],
        evidence_score=policy_scores["evidence_mean"],
    )
    obs = np.asarray(jax.device_get(obs_j), dtype=np.float32)
    actions = np.asarray(jax.device_get(actions_j), dtype=np.float32)
    goals = np.asarray(jax.device_get(goals_j), dtype=np.float32)
    actor_actions = np.asarray(jax.device_get(actor_actions_j), dtype=np.float32)
    replay_action_score = np.asarray(jax.device_get(replay_action_score_j), dtype=np.float32).reshape(-1)
    policy_action_score = np.asarray(jax.device_get(policy_action_score_j), dtype=np.float32).reshape(-1)
    successes = np.asarray(jax.device_get(diag_batch.get("future_successes", jnp.zeros_like(policy_action_score_j))), dtype=np.float32).reshape(-1)
    support_distances = compute_batch_support_distances(
        obs,
        goals,
        actions,
        actor_actions,
        mode=cfg.diagnostics.diag_support_mode,
        knn_k=cfg.diagnostics.diag_knn_k,
    )
    action_l2 = np.sum(np.square(actor_actions - actions), axis=-1)
    gap = replay_action_score - policy_action_score
    metrics = {
        "diag/score_replay_action_proxy": float(np.mean(replay_action_score)),
        "diag/score_policy_action_proxy": float(np.mean(policy_action_score)),
        "diag/score_action_proxy_gap": float(np.mean(gap)),
        "diag/abs_score_action_proxy_gap": float(np.mean(np.abs(gap))),
        "diag/policy_action_l2_to_replay_action": float(np.mean(action_l2)),
        "diag/action_support_distance": float(np.mean(support_distances)),
        "diag/support_violation_rate": float(
            np.mean(support_distances > float(cfg.diagnostics.diag_support_violation_threshold))
        ),
        "diag/support_violation_threshold": float(cfg.diagnostics.diag_support_violation_threshold),
        "diag/critic_action_conditioned": 1.0,
        "diag/action_q_semantics_verified": 0.0,
        "diag/fast_diagnostics_hook": 1.0,
    }
    arrays = {
        "obs": obs,
        "actions": actions,
        "future_goals": goals,
        "original_goals": np.asarray(
            jax.device_get(diag_batch.get("original_goals", goals_j)),
            dtype=np.float32,
        ),
        "actor_actions": actor_actions,
        "policy_action_score": policy_action_score,
        "replay_action_score": replay_action_score,
        "score_action_proxy_gap": gap.astype(np.float32),
        "support_distances": support_distances.astype(np.float32),
        "future_successes": successes.astype(np.float32),
    }
    return metrics, arrays


def _write_fast_diag_artifacts(
    cfg: ExperimentConfig,
    diag_dir: Path,
    env_step: int,
    metrics: dict[str, float],
    arrays: dict[str, np.ndarray],
) -> None:
    score_bin_rows, ece_payload = compute_score_bins(
        arrays["policy_action_score"],
        arrays["future_successes"],
        support_distances=arrays["support_distances"],
        num_bins=cfg.diagnostics.diag_num_score_bins,
    )
    quantile_rows = compute_score_quantile_bins(
        arrays["policy_action_score"],
        arrays["future_successes"],
        support_distances=arrays["support_distances"],
        num_bins=cfg.diagnostics.diag_num_score_bins,
    )
    rank_metrics = compute_score_rank_metrics(
        arrays["policy_action_score"],
        arrays["future_successes"],
        support_distances=arrays["support_distances"],
    )
    enriched_bins = [{"env_step": env_step, "source": "fast_diagnostic_batch_future_success", **row} for row in score_bin_rows]
    append_csv_rows(diag_dir / "score_bins.csv", enriched_bins)
    append_csv_rows(diag_dir / "score_bins_fixed.csv", enriched_bins)
    append_csv_rows(diag_dir / "diagnostics_score_bins.csv", enriched_bins)
    quantile_enriched = [{"env_step": env_step, "source": "fast_diagnostic_batch_future_success", **row} for row in quantile_rows]
    append_csv_rows(diag_dir / "score_quantile_bins.csv", quantile_enriched)
    append_csv_rows(diag_dir / "score_bins_quantile.csv", quantile_enriched)
    _jsonl_append(
        diag_dir / "support_metrics.jsonl",
        {
            "env_step": env_step,
            "score_replay_action_proxy": metrics.get("diag/score_replay_action_proxy", 0.0),
            "score_policy_action_proxy": metrics.get("diag/score_policy_action_proxy", 0.0),
            "score_action_proxy_gap": metrics.get("diag/score_action_proxy_gap", 0.0),
            "abs_score_action_proxy_gap": metrics.get("diag/abs_score_action_proxy_gap", 0.0),
            "policy_action_l2_to_replay_action": metrics.get("diag/policy_action_l2_to_replay_action", 0.0),
            "action_support_distance": metrics.get("diag/action_support_distance", 0.0),
            "support_violation_rate": metrics.get("diag/support_violation_rate", 0.0),
        },
    )
    write_json(diag_dir / "diagnostics_ece.json", {"env_step": env_step, **ece_payload})
    write_json(diag_dir / "score_rank_metrics.json", {"env_step": env_step, **rank_metrics})
    write_json(
        diag_dir / "diagnostics_summary.json",
        {
            "env_step": env_step,
            "fast_diagnostics_hook": True,
            "latest_metrics": metrics,
            "probe_warning": "fast_path_probe_evaluator_not_enabled_no_safe_replay_reset_adapter",
        },
    )
    if cfg.diagnostics.diag_coverage_enable:
        replay_goals = np.asarray(arrays["future_goals"], dtype=np.float32)
        eval_goals = replay_goals
        k1, kk = _fast_knn_distances(eval_goals, replay_goals, cfg.diagnostics.diag_coverage_knn_k)
        threshold = float(cfg.env.goal_threshold)
        eval_rows = [
            {
                "env_step": env_step,
                "eval_goal_index": int(i),
                "eval_goal_to_replay_knn_distance_k1": float(k1[i]),
                f"eval_goal_to_replay_knn_distance_k{max(1, int(cfg.diagnostics.diag_coverage_knn_k))}_mean": float(kk[i]),
                "covered": bool(np.isfinite(k1[i]) and k1[i] <= threshold),
            }
            for i in range(len(k1))
        ]
        candidate_k1, _ = _fast_knn_distances(replay_goals, replay_goals, cfg.diagnostics.diag_coverage_knn_k)
        scores = arrays["policy_action_score"]
        order = np.argsort(-scores)
        high_count = max(1, int(np.ceil(0.10 * len(scores)))) if len(scores) else 0
        high_set = set(order[:high_count].tolist())
        candidate_rows = [
            {
                "env_step": env_step,
                "candidate_index": int(i),
                "score": float(scores[i]),
                "success": float(arrays["future_successes"][i]) if i < len(arrays["future_successes"]) else float("nan"),
                "replay_goal_knn_distance_k1": float(candidate_k1[i]),
                "action_support_distance": float(arrays["support_distances"][i]),
                "score_vs_replay_goal_knn_distance": float(candidate_k1[i]),
                "high_score_candidate_replay_goal_knn_distance": float(candidate_k1[i]) if i in high_set else float("nan"),
            }
            for i in range(len(scores))
        ]
        finite_k1 = k1[np.isfinite(k1)]
        finite_kk = kk[np.isfinite(kk)]
        summary = {
            "env_step": env_step,
            "eval_goal_sample_size": int(len(k1)),
            "replay_goal_sample_size": int(replay_goals.shape[0]),
            "diag_coverage_knn_k": int(cfg.diagnostics.diag_coverage_knn_k),
            "eval_goal_to_replay_knn_distance_k1": float(np.mean(finite_k1)) if finite_k1.size else float("nan"),
            "eval_goal_to_replay_knn_distance_k5_mean": float(np.mean(finite_kk)) if finite_kk.size else float("nan"),
            "eval_goal_to_replay_knn_distance_p50": float(np.percentile(finite_k1, 50)) if finite_k1.size else float("nan"),
            "eval_goal_to_replay_knn_distance_p90": float(np.percentile(finite_k1, 90)) if finite_k1.size else float("nan"),
            "eval_goal_to_replay_knn_distance_p95": float(np.percentile(finite_k1, 95)) if finite_k1.size else float("nan"),
            "eval_goal_covered_fraction": float(np.mean(finite_k1 <= threshold)) if finite_k1.size else 0.0,
            "high_score_candidate_replay_goal_knn_distance": float(np.nanmean(candidate_k1[order[:high_count]])) if high_count else float("nan"),
            "score_vs_replay_goal_knn_distance": float(np.corrcoef(scores, candidate_k1)[0, 1])
            if len(scores) >= 3 and np.std(scores) > 1e-12 and np.std(candidate_k1) > 1e-12
            else float("nan"),
            "coverage_conclusion_allowed": bool(int(env_step) >= 100_000),
            "warning": "fast_path_coverage_uses_replay_goal_sample_only",
        }
        append_csv_rows(diag_dir / "eval_goal_to_replay_knn.csv", eval_rows)
        append_csv_rows(diag_dir / "candidate_score_support_success.csv", candidate_rows)
        write_json(diag_dir / "coverage_summary.json", summary)
    if cfg.diagnostics.diag_object_metrics_enable and cfg.env.name.startswith("arm_push"):
        object_candidate_rows, object_candidate_summary = _arm_push_object_candidate_diagnostics(cfg, env_step, arrays)
        if object_candidate_rows:
            append_csv_rows(diag_dir / "object_candidate_metrics.csv", object_candidate_rows)
        write_json(diag_dir / "object_candidate_summary.json", object_candidate_summary)
    if cfg.diagnostics.diag_coverage_enable and cfg.env.name.startswith("arm_push"):
        frontier_rows, frontier_summary = _arm_push_frontier_diagnostics(cfg, env_step, arrays)
        if frontier_rows:
            append_csv_rows(diag_dir / "frontier_candidates.csv", frontier_rows)
        write_json(diag_dir / "frontier_summary.json", frontier_summary)


def _normalized_auc(eval_steps: list[int], values: list[float], horizon: int) -> float:
    if not eval_steps or horizon <= 0:
        return 0.0
    xs = np.asarray(eval_steps, dtype=np.float64)
    ys = np.asarray(values, dtype=np.float64)
    mask = np.isfinite(xs) & np.isfinite(ys)
    if not np.any(mask):
        return 0.0
    xs = xs[mask]
    ys = ys[mask]
    order = np.argsort(xs)
    xs = np.clip(xs[order], 0.0, float(horizon))
    ys = ys[order]
    if xs[0] > 0.0:
        xs = np.concatenate(([0.0], xs))
        ys = np.concatenate(([ys[0]], ys))
    if xs[-1] < horizon:
        xs = np.concatenate((xs, [float(horizon)]))
        ys = np.concatenate((ys, [ys[-1]]))
    area = np.trapezoid(ys, x=xs) if hasattr(np, "trapezoid") else np.trapz(ys, x=xs)
    return float(area / float(horizon))


def _config_hash(cfg: ExperimentConfig) -> str:
    payload = yaml.safe_dump(dataclass_to_dict(cfg, drop_legacy_aliases=True), sort_keys=True, allow_unicode=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]


def _load_replay_queue_class(root: Path):
    path = root / "jaxgcrl" / "utils" / "replay_buffer.py"
    if not path.exists():
        path = root / "buffer.py"
    spec = importlib.util.spec_from_file_location("_ecgcrl_jaxgcrl_replay_buffer", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load JaxGCRL/scaling-crl replay buffer from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.TrajectoryUniformSamplingQueue


def _make_native_env(cfg: ExperimentConfig):
    root = find_jaxgcrl_root(cfg.env)
    if root is None:
        raise RuntimeError("JaxGCRL source checkout not found; cannot use train.fast_mode=true")
    name = canonical_jaxgcrl_name(cfg.env.name)
    filename, class_name, kwargs = _ENV_SPECS[name]
    kwargs = dict(kwargs)
    if cfg.env.jaxgcrl_backend:
        kwargs["backend"] = cfg.env.jaxgcrl_backend
    module = _load_env_module(root, filename)
    env_cls = getattr(module, class_name)
    with _temporary_cwd(env_runtime_cwd(root)):
        return env_cls(**kwargs), root


def _split_raw_obs(raw_obs: jnp.ndarray, state_dim: int, goal_dim: int) -> tuple[jnp.ndarray, jnp.ndarray]:
    return raw_obs[..., :state_dim], raw_obs[..., state_dim : state_dim + goal_dim]


def _flatten_ecg_sequence(buffer_config, transition: Transition, sample_key) -> dict[str, jnp.ndarray]:
    gamma, state_dim, goal_indices = buffer_config
    del gamma
    seq_len = transition.observation.shape[0]
    steps = jnp.arange(seq_len)
    future_mask = steps[:, None] < steps[None, :]
    traj_ids = transition.extras["state_extras"]["traj_id"]
    same_traj = traj_ids[:, None] == traj_ids[None, :]
    valid = future_mask & same_traj
    logits = jnp.where(valid, 0.0, -1.0e9) + jnp.eye(seq_len) * 1.0e-5
    goal_index = jax.random.categorical(sample_key, logits)
    t_index = steps[:-1]
    future_index = goal_index[:-1]
    raw_obs = transition.observation
    state = raw_obs[:-1, :state_dim]
    original_goals = raw_obs[:-1, state_dim:]
    future_state = jnp.take(raw_obs, future_index, axis=0)[:, :state_dim]
    future_goals = future_state[:, jnp.asarray(goal_indices)]
    gaps = jnp.maximum(1, future_index - t_index).astype(jnp.float32)
    successes = jnp.take(
        transition.extras["state_extras"].get("success", jnp.zeros_like(transition.reward)),
        future_index,
        axis=0,
    )
    return {
        "obs": state,
        "actions": transition.action[:-1],
        "future_goals": future_goals,
        "original_goals": original_goals,
        "neg_goals": future_goals,
        "future_gaps": gaps,
        "dones": 1.0 - transition.discount[:-1],
        "future_successes": successes,
        "reset_q": transition.extras["state_extras"]["q"][:-1],
        "reset_qd": transition.extras["state_extras"]["qd"][:-1],
    }


def _empty_calibration_buffer(capacity: int, obs_dim: int, goal_dim: int, action_dim: int) -> FastCalibrationBuffer:
    capacity = max(1, int(capacity))
    return FastCalibrationBuffer(
        obs=jnp.zeros((capacity, obs_dim), dtype=jnp.float32),
        goals=jnp.zeros((capacity, goal_dim), dtype=jnp.float32),
        actions=jnp.zeros((capacity, action_dim), dtype=jnp.float32),
        successes=jnp.zeros((capacity,), dtype=jnp.float32),
        steps=jnp.zeros((capacity,), dtype=jnp.float32),
        score_before=jnp.zeros((capacity,), dtype=jnp.float32),
        success_bonus=jnp.zeros((capacity,), dtype=jnp.float32),
        failure_penalty=jnp.zeros((capacity,), dtype=jnp.float32),
        insert_position=jnp.asarray(0, dtype=jnp.int32),
        size=jnp.asarray(0, dtype=jnp.int32),
    )


def _insert_calibration_batch(
    buffer: FastCalibrationBuffer,
    batch: dict[str, jnp.ndarray],
) -> FastCalibrationBuffer:
    capacity = buffer.obs.shape[0]
    n = batch["obs"].shape[0]
    idx = (buffer.insert_position + jnp.arange(n, dtype=jnp.int32)) % capacity
    return FastCalibrationBuffer(
        obs=buffer.obs.at[idx].set(batch["obs"]),
        goals=buffer.goals.at[idx].set(batch["goals"]),
        actions=buffer.actions.at[idx].set(batch["actions"]),
        successes=buffer.successes.at[idx].set(batch["successes"]),
        steps=buffer.steps.at[idx].set(batch["steps"].astype(jnp.float32)),
        score_before=buffer.score_before.at[idx].set(batch["score_before"]),
        success_bonus=buffer.success_bonus.at[idx].set(batch["success_bonus"]),
        failure_penalty=buffer.failure_penalty.at[idx].set(batch["failure_penalty"]),
        insert_position=(buffer.insert_position + jnp.asarray(n, dtype=jnp.int32)) % capacity,
        size=jnp.minimum(buffer.size + jnp.asarray(n, dtype=jnp.int32), jnp.asarray(capacity, dtype=jnp.int32)),
    )


def _sample_calibration_buffer(
    buffer: FastCalibrationBuffer,
    key: jax.Array,
    batch_size: int,
) -> dict[str, jnp.ndarray]:
    valid_size = jnp.maximum(buffer.size, jnp.asarray(1, dtype=jnp.int32))
    idx = jax.random.randint(key, (int(batch_size),), minval=0, maxval=valid_size)
    return {
        "obs": buffer.obs[idx],
        "goals": buffer.goals[idx],
        "actions": buffer.actions[idx],
        "successes": buffer.successes[idx],
        "steps": buffer.steps[idx],
        "score_before": buffer.score_before[idx],
        "success_bonus": buffer.success_bonus[idx],
        "failure_penalty": buffer.failure_penalty[idx],
    }


def _set_goal_in_q(q: jnp.ndarray, goals: jnp.ndarray) -> jnp.ndarray:
    goal_xy = goals[..., :2]
    return q.at[..., -2:].set(goal_xy)


def _maybe_set_goal_in_q(q: jnp.ndarray, goals: jnp.ndarray, get_obs_arity: int) -> jnp.ndarray:
    if int(get_obs_arity) >= 3:
        return q
    return _set_goal_in_q(q, goals)


def _make_update_fn(cfg: ExperimentConfig):
    algo_cfg = cfg.algo
    optim_cfg = cfg.optim
    closure_cfg = cfg.closure
    use_calibration = calibration_enabled(cfg.calibration)

    def update_one(
        training_state: FastTrainingState,
        replay_batch: dict[str, jnp.ndarray],
        calibration_batch: dict[str, jnp.ndarray] | None = None,
    ):
        def critic_objective(critic_params):
            return evidence_policy_critic_loss(
                critic_params,
                training_state.params["actor"],
                replay_batch,
                algo_cfg,
                calibration_batch=calibration_batch if use_calibration else None,
                closure_batch=None,
                closure_cfg=closure_cfg,
            )

        (critic_value, critic_metrics), critic_grads = jax.value_and_grad(critic_objective, has_aux=True)(
            training_state.params["critic"]
        )
        new_critic, new_critic_opt, critic_opt_metrics = adam_update(
            training_state.params["critic"],
            critic_grads,
            training_state.critic_opt,
            lr=optim_cfg.critic_lr,
            beta1=optim_cfg.beta1,
            beta2=optim_cfg.beta2,
            eps=optim_cfg.eps,
            grad_clip_norm=optim_cfg.grad_clip_norm,
        )

        step = training_state.gradient_steps + jnp.asarray(1, dtype=jnp.int32)

        def actor_objective(actor_params):
            return actor_loss(actor_params, new_critic, replay_batch, algo_cfg, step=step)

        (actor_value, actor_metrics), actor_grads = jax.value_and_grad(actor_objective, has_aux=True)(
            training_state.params["actor"]
        )
        new_actor, new_actor_opt, actor_opt_metrics = adam_update(
            training_state.params["actor"],
            actor_grads,
            training_state.actor_opt,
            lr=optim_cfg.actor_lr,
            beta1=optim_cfg.beta1,
            beta2=optim_cfg.beta2,
            eps=optim_cfg.eps,
            grad_clip_norm=optim_cfg.grad_clip_norm,
        )
        metrics = {}
        metrics.update(critic_metrics)
        metrics.update(actor_metrics)
        metrics["critic_grad_norm"] = critic_opt_metrics["grad_norm"]
        metrics["actor_grad_norm"] = actor_opt_metrics["grad_norm"]
        metrics["critic_value"] = critic_value
        metrics["actor_value"] = actor_value
        metrics["update_step"] = step
        return FastTrainingState(
            env_steps=training_state.env_steps,
            online_env_steps=training_state.online_env_steps,
            calibration_env_steps=training_state.calibration_env_steps,
            next_calibration_step=training_state.next_calibration_step,
            gradient_steps=step,
            params={"actor": new_actor, "critic": new_critic},
            actor_opt=new_actor_opt,
            critic_opt=new_critic_opt,
        ), metrics

    return update_one


def train_fast_jaxgcrl(cfg: ExperimentConfig, config_path: str | None = None) -> Path:
    use_fast_calibration = calibration_enabled(cfg.calibration)
    if cfg.calibration.calibration_loss_weight != 1.0 or cfg.algo.calibration_loss_weight == 1.0:
        cfg.algo.calibration_loss_weight = cfg.calibration.calibration_loss_weight
    raw_train_env, root = _make_native_env(cfg)
    raw_eval_env, _ = _make_native_env(cfg)
    raw_cal_env, _ = _make_native_env(cfg)
    out_dir = Path(cfg.train.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    save_config(cfg, out_dir / "config.resolved.yaml")
    resolved_hash = _config_hash(cfg)
    diagnostics_active = bool(getattr(cfg, "diagnostics", None) and cfg.diagnostics.enable_e2e_diagnostics)
    diag_dir: Path | None = None
    if diagnostics_active:
        diag_dir = Path(cfg.diagnostics.diag_output_dir) if cfg.diagnostics.diag_output_dir else out_dir / "diagnostics"
        diag_dir.mkdir(parents=True, exist_ok=True)
        save_config(cfg, diag_dir / "run_config.yaml")
        write_json(diag_dir / "run_config.json", dataclass_to_dict(cfg, drop_legacy_aliases=True))
        write_json(
            diag_dir / "args.json",
            {
                "train_output_dir": str(out_dir),
                "diagnostics_output_dir": str(diag_dir),
                "enable_e2e_diagnostics": True,
                "fast_diagnostics_hook": True,
                "diag_interval": cfg.diagnostics.diag_interval,
                "diag_probe_enable": bool(cfg.diagnostics.diag_probe_enable),
                "diag_probe_supported": True,
                "diag_run_tag": cfg.diagnostics.diag_run_tag,
            },
        )
        write_json(
            diag_dir / "artifact_status.json",
            {
                "status": "initialized",
                "env_name": cfg.env.name,
                "method_name": cfg.train.method_name,
                "seed": cfg.train.seed,
                "diagnostics_enabled": True,
                "fast_path": True,
                "probe_supported": True,
                "object_candidate_diagnostics_enabled": bool(
                    cfg.diagnostics.diag_object_metrics_enable and cfg.env.name.startswith("arm_push")
                ),
                "frontier_diagnostics_enabled": bool(
                    cfg.diagnostics.diag_coverage_enable and cfg.env.name.startswith("arm_push")
                ),
            },
        )

    train_env = TrajectoryIdWrapper(raw_train_env)
    train_env = envs.training.wrap(
        train_env,
        episode_length=int(cfg.env.max_episode_steps),
        action_repeat=int(cfg.env.action_repeat),
    )
    eval_env = TrajectoryIdWrapper(raw_eval_env)
    eval_env = envs.training.wrap(
        eval_env,
        episode_length=int(cfg.env.max_episode_steps),
        action_repeat=int(cfg.env.action_repeat),
    )
    eval_env = envs.training.EvalWrapper(eval_env)

    num_envs = int(cfg.env.parallel_envs or cfg.env.num_envs or 1)
    num_envs = max(1, num_envs)
    num_eval_envs = max(1, int(cfg.train.fast_num_eval_envs or cfg.train.eval_episodes))
    unroll_length = max(1, int(cfg.train.fast_unroll_length))
    sequence_length = max(2, int(cfg.train.fast_replay_sequence_length))
    steps_per_call = max(1, int(cfg.train.fast_steps_per_call))
    action_dim = int(train_env.action_size)
    state_dim = int(train_env.state_dim)
    goal_indices = tuple(int(x) for x in np.asarray(jax.device_get(train_env.goal_indices)).tolist())
    goal_dim = len(goal_indices)
    raw_obs_dim = int(train_env.observation_size)
    q_dim = int(raw_train_env.sys.q_size())
    qd_dim = int(raw_train_env.sys.qd_size())
    get_obs_arity = len(inspect.signature(raw_cal_env._get_obs).parameters)
    if raw_obs_dim != state_dim + goal_dim:
        raise RuntimeError(
            f"Unexpected native obs shape: observation_size={raw_obs_dim}, state_dim={state_dim}, goal_dim={goal_dim}"
        )

    if get_obs_arity == 1:
        def raw_obs_from_pipeline(pipeline_state, goal):
            del goal
            return raw_cal_env._get_obs(pipeline_state)
    elif get_obs_arity == 2:
        def raw_obs_from_pipeline(pipeline_state, goal):
            del goal
            zero_action = jnp.zeros((action_dim,), dtype=jnp.float32)
            return raw_cal_env._get_obs(pipeline_state, zero_action)
    else:
        def raw_obs_from_pipeline(pipeline_state, goal):
            return raw_cal_env._get_obs(pipeline_state, goal, jnp.asarray(0.0, dtype=jnp.float32))

    reset_cal_env = jax.jit(jax.vmap(raw_cal_env.reset))
    pipeline_init_cal = jax.jit(jax.vmap(raw_cal_env.pipeline_init))
    raw_obs_cal = jax.jit(jax.vmap(raw_obs_from_pipeline))
    step_cal = jax.jit(jax.vmap(raw_cal_env.step))

    key = jax.random.PRNGKey(int(cfg.train.seed))
    key, init_key, buffer_key, env_key, eval_key = jax.random.split(key, 5)
    params = init_agent_params(
        init_key,
        obs_dim=state_dim,
        goal_dim=goal_dim,
        action_dim=action_dim,
        hidden_dims=cfg.network.hidden_dims,
        twin_critics=cfg.network.twin_critics,
        actor_final_scale=cfg.network.actor_final_scale,
        critic_final_scale=cfg.network.critic_final_scale,
    )
    training_state = FastTrainingState(
        env_steps=jnp.asarray(0, dtype=jnp.int32),
        online_env_steps=jnp.asarray(0, dtype=jnp.int32),
        calibration_env_steps=jnp.asarray(0, dtype=jnp.int32),
        next_calibration_step=jnp.asarray(max(1, calibration_start_step(cfg.calibration)), dtype=jnp.int32),
        gradient_steps=jnp.asarray(0, dtype=jnp.int32),
        params=params,
        actor_opt=adam_init(params["actor"]),
        critic_opt=adam_init(params["critic"]),
    )
    env_state = jax.jit(train_env.reset)(jax.random.split(env_key, num_envs))
    train_env.step = jax.jit(train_env.step)

    replay_queue_cls = _load_replay_queue_class(root)
    dummy_transition = Transition(
        observation=jnp.zeros((raw_obs_dim,), dtype=jnp.float32),
        action=jnp.zeros((action_dim,), dtype=jnp.float32),
        reward=jnp.asarray(0.0, dtype=jnp.float32),
        discount=jnp.asarray(0.0, dtype=jnp.float32),
        extras={
            "state_extras": {
                "truncation": jnp.asarray(0.0, dtype=jnp.float32),
                "traj_id": jnp.asarray(0.0, dtype=jnp.float32),
                "success": jnp.asarray(0.0, dtype=jnp.float32),
                "q": jnp.zeros((q_dim,), dtype=jnp.float32),
                "qd": jnp.zeros((qd_dim,), dtype=jnp.float32),
            }
        },
    )
    replay_time_size = max(
        sequence_length + unroll_length + 1,
        int(math.ceil(cfg.train.replay_capacity / max(1, num_envs))),
    )
    replay_buffer = replay_queue_cls(
        max_replay_size=replay_time_size,
        dummy_data_sample=dummy_transition,
        sample_batch_size=int(cfg.train.batch_size),
        num_envs=num_envs,
        episode_length=sequence_length,
    )
    replay_buffer.insert_internal = jax.jit(replay_buffer.insert_internal)
    replay_buffer.sample_internal = jax.jit(replay_buffer.sample_internal)
    buffer_state = jax.jit(replay_buffer.init)(buffer_key)
    update_one = _make_update_fn(cfg)
    cal_buffer_capacity = min(int(cfg.calibration.max_buffer_size), max(1, int(cfg.train.fast_calibration_buffer_size)))
    cal_buffer = _empty_calibration_buffer(cal_buffer_capacity, state_dim, goal_dim, action_dim)
    max_calibration_steps = int(cfg.train.total_env_steps * calibration_budget_ratio(cfg.calibration))
    calibration_interval = max(1, calibration_interval_steps(cfg.calibration))
    calibration_horizon = max(1, calibration_rollout_horizon(cfg.calibration))
    calibration_probes = min(max(1, int(cfg.calibration.probes_per_interval)), max(1, num_envs * (sequence_length - 1)))
    calibration_round_steps = int(calibration_horizon * calibration_probes)
    calibration_batch_size = min(int(cfg.train.batch_size), max(1, int(cfg.train.fast_calibration_batch_size)))

    def actor_step(params, env_state, step_key, random_actions: bool):
        obs, goal = _split_raw_obs(env_state.obs, state_dim, goal_dim)
        policy_actions = actor_apply(params["actor"], obs, goal)
        noise = float(cfg.algo.exploration_noise)
        noisy_actions = jnp.clip(
            policy_actions + noise * jax.random.normal(step_key, policy_actions.shape),
            -1.0,
            1.0,
        )
        random_a = jax.random.uniform(step_key, policy_actions.shape, minval=-1.0, maxval=1.0)
        actions = jnp.where(random_actions, random_a, noisy_actions)
        next_state = train_env.step(env_state, actions)
        state_extras = {
            "truncation": next_state.info.get("truncation", jnp.zeros_like(next_state.done)),
            "traj_id": next_state.info.get("traj_id", jnp.zeros_like(next_state.done)),
            "success": next_state.metrics.get("success", jnp.zeros_like(next_state.done)),
            "q": env_state.pipeline_state.q,
            "qd": env_state.pipeline_state.qd,
        }
        transition = Transition(
            observation=env_state.obs,
            action=actions,
            reward=next_state.reward,
            discount=1.0 - next_state.done,
            extras={"state_extras": state_extras},
        )
        return next_state, transition

    @jax.jit
    def collect_experience(training_state, env_state, buffer_state, collect_key, random_actions: bool):
        def body(carry, unused):
            state, key = carry
            key, step_key = jax.random.split(key)
            state, transition = actor_step(training_state.params, state, step_key, random_actions)
            return (state, key), transition

        (env_state, _), data = jax.lax.scan(body, (env_state, collect_key), (), length=unroll_length)
        buffer_state = replay_buffer.insert(buffer_state, data)
        collected_steps = jnp.asarray(num_envs * unroll_length, dtype=jnp.int32)
        training_state = training_state._replace(
            env_steps=training_state.env_steps + collected_steps,
            online_env_steps=training_state.online_env_steps + collected_steps,
        )
        return training_state, env_state, buffer_state

    def select_calibration_targets(
        flat_batches: dict[str, jnp.ndarray],
        params: dict[str, Any],
        key: jax.Array,
    ) -> dict[str, jnp.ndarray]:
        obs = flat_batches["obs"]
        goals = flat_batches["neg_goals"]
        actions = actor_apply(params["actor"], obs, goals)
        scores = critic_score_dict(params["critic"], obs, actions, goals)
        policy = scores["policy_mean"]
        evidence = scores["evidence_mean"]
        gap = policy - evidence
        uncertainty = scores.get("policy_std", jnp.zeros_like(policy))
        selector = cfg.calibration.calibration_target_selector
        if selector == "random_control":
            risk = jax.random.uniform(key, policy.shape)
        elif selector == "uncertainty":
            risk = uncertainty
        elif selector == "high_score_low_evidence":
            risk = float(cfg.calibration.high_score_weight) * policy - float(cfg.calibration.low_evidence_weight) * evidence
        else:
            risk = (
                float(cfg.calibration.high_score_weight) * policy
                - float(cfg.calibration.low_evidence_weight) * evidence
                + float(cfg.calibration.gap_weight) * gap
                + float(cfg.calibration.uncertainty_weight) * uncertainty
            )
        values, idx = jax.lax.top_k(risk, calibration_probes)
        del values
        return {
            "obs": obs[idx],
            "goals": goals[idx],
            "actions": actions[idx],
            "reset_q": flat_batches["reset_q"][idx],
            "reset_qd": flat_batches["reset_qd"][idx],
            "policy_score": policy[idx],
            "evidence_score": evidence[idx],
            "score_gap": gap[idx],
            "uncertainty": uncertainty[idx],
        }

    def probe_calibration_targets(targets: dict[str, jnp.ndarray], params: dict[str, Any], key: jax.Array) -> dict[str, jnp.ndarray]:
        q = _maybe_set_goal_in_q(targets["reset_q"], targets["goals"], get_obs_arity)
        qd = targets["reset_qd"]
        pipeline_state = pipeline_init_cal(q, qd)
        raw_obs = raw_obs_cal(pipeline_state, targets["goals"])
        base_state = reset_cal_env(jax.random.split(key, calibration_probes))
        state = base_state.replace(
            pipeline_state=pipeline_state,
            obs=raw_obs,
            reward=jnp.zeros((calibration_probes,), dtype=jnp.float32),
            done=jnp.zeros((calibration_probes,), dtype=jnp.float32),
        )
        first_actions = jnp.zeros((calibration_probes, action_dim), dtype=jnp.float32)
        successes = jnp.zeros((calibration_probes,), dtype=jnp.float32)
        distances = jnp.full((calibration_probes,), jnp.inf, dtype=jnp.float32)
        steps = jnp.zeros((calibration_probes,), dtype=jnp.int32)
        done_mask = jnp.zeros((calibration_probes,), dtype=bool)
        goal_arr = targets["goals"]
        goal_index_arr = jnp.asarray(goal_indices)
        success_threshold = float(getattr(raw_cal_env, "goal_reach_thresh", cfg.env.goal_threshold))

        def body(carry, unused):
            state, done_mask, successes, distances, steps, first_actions = carry
            obs = state.obs[..., :state_dim]
            actions = actor_apply(params["actor"], obs, goal_arr)
            first_actions = jnp.where((steps == 0)[:, None], actions, first_actions)
            actions = jnp.where(done_mask[:, None], jnp.zeros_like(actions), actions)
            next_state = step_cal(state, actions)
            next_obs = next_state.obs[..., :state_dim]
            achieved = next_obs[..., goal_index_arr]
            fallback_distance = jnp.linalg.norm(achieved - goal_arr, axis=-1)
            step_distance = next_state.metrics.get("dist", fallback_distance)
            step_success = next_state.metrics.get(
                "success",
                (step_distance <= success_threshold).astype(jnp.float32),
            )
            raw_done = next_state.done > 0.5
            active = jnp.logical_not(done_mask)
            steps = steps + active.astype(jnp.int32)
            distances = jnp.where(active, step_distance, distances)
            successes = jnp.where(active & (step_success >= 0.5), 1.0, successes)
            done_mask = done_mask | (active & (raw_done | (step_success >= 0.5)))
            return (next_state, done_mask, successes, distances, steps, first_actions), ()

        (_, done_mask, successes, distances, steps, first_actions), _ = jax.lax.scan(
            body,
            (state, done_mask, successes, distances, steps, first_actions),
            (),
            length=calibration_horizon,
        )
        del done_mask
        return {
            "obs": targets["obs"],
            "goals": targets["goals"],
            "actions": first_actions,
            "successes": successes,
            "steps": steps.astype(jnp.float32),
            "score_before": targets["policy_score"],
            "success_bonus": jnp.full((calibration_probes,), float(cfg.calibration.calibration_success_bonus), dtype=jnp.float32),
            "failure_penalty": jnp.full((calibration_probes,), float(cfg.calibration.calibration_failure_penalty), dtype=jnp.float32),
            "final_distances": distances,
            "policy_score": targets["policy_score"],
            "evidence_score": targets["evidence_score"],
            "score_gap": targets["score_gap"],
            "uncertainty": targets["uncertainty"],
        }

    def maybe_run_calibration(
        training_state: FastTrainingState,
        cal_buffer: FastCalibrationBuffer,
        flat_batches: dict[str, jnp.ndarray],
        key: jax.Array,
    ) -> tuple[FastTrainingState, FastCalibrationBuffer, dict[str, jnp.ndarray]]:
        can_spend = (
            (training_state.env_steps >= training_state.next_calibration_step)
            & (training_state.calibration_env_steps + jnp.asarray(calibration_round_steps, dtype=jnp.int32) <= jnp.asarray(max_calibration_steps, dtype=jnp.int32))
            & (training_state.env_steps + jnp.asarray(calibration_round_steps, dtype=jnp.int32) <= jnp.asarray(cfg.train.total_env_steps, dtype=jnp.int32))
        )

        zero_metrics = {
            "calibration/probes": jnp.asarray(0.0, dtype=jnp.float32),
            "calibration/env_steps_used": jnp.asarray(0.0, dtype=jnp.float32),
            "calibration/success_rate": jnp.asarray(0.0, dtype=jnp.float32),
            "calibration/final_distance": jnp.asarray(0.0, dtype=jnp.float32),
            "calibration/buffer_size": cal_buffer.size.astype(jnp.float32),
            "calibration/mean_selected_policy_score": jnp.asarray(0.0, dtype=jnp.float32),
            "calibration/mean_selected_evidence_score": jnp.asarray(0.0, dtype=jnp.float32),
            "calibration/mean_selected_score_gap": jnp.asarray(0.0, dtype=jnp.float32),
            "calibration/mean_selected_uncertainty": jnp.asarray(0.0, dtype=jnp.float32),
            "calibration/wall_time_sec": jnp.asarray(0.0, dtype=jnp.float32),
        }

        def do_calibrate(args):
            training_state, cal_buffer, flat_batches, key = args
            select_key, probe_key = jax.random.split(key)
            targets = select_calibration_targets(flat_batches, training_state.params, select_key)
            results = probe_calibration_targets(targets, training_state.params, probe_key)
            insert_batch = {
                "obs": results["obs"],
                "goals": results["goals"],
                "actions": results["actions"],
                "successes": results["successes"],
                "steps": results["steps"],
                "score_before": results["score_before"],
                "success_bonus": results["success_bonus"],
                "failure_penalty": results["failure_penalty"],
            }
            cal_buffer = _insert_calibration_batch(cal_buffer, insert_batch)
            used = jnp.asarray(calibration_round_steps, dtype=jnp.int32)
            training_state = training_state._replace(
                env_steps=training_state.env_steps + used,
                calibration_env_steps=training_state.calibration_env_steps + used,
                next_calibration_step=training_state.next_calibration_step + jnp.asarray(calibration_interval, dtype=jnp.int32),
            )
            metrics = {
                "calibration/probes": jnp.asarray(float(calibration_probes), dtype=jnp.float32),
                "calibration/env_steps_used": used.astype(jnp.float32),
                "calibration/success_rate": jnp.mean(results["successes"]),
                "calibration/final_distance": jnp.mean(results["final_distances"]),
                "calibration/buffer_size": cal_buffer.size.astype(jnp.float32),
                "calibration/mean_selected_policy_score": jnp.mean(results["policy_score"]),
                "calibration/mean_selected_evidence_score": jnp.mean(results["evidence_score"]),
                "calibration/mean_selected_score_gap": jnp.mean(results["score_gap"]),
                "calibration/mean_selected_uncertainty": jnp.mean(results["uncertainty"]),
                "calibration/wall_time_sec": jnp.asarray(0.0, dtype=jnp.float32),
            }
            return training_state, cal_buffer, metrics

        def skip_calibrate(args):
            training_state, cal_buffer, flat_batches, key = args
            del flat_batches, key
            return training_state, cal_buffer, zero_metrics

        return jax.lax.cond(
            can_spend,
            do_calibrate,
            skip_calibrate,
            (training_state, cal_buffer, flat_batches, key),
        )

    @jax.jit
    def training_step(training_state, env_state, buffer_state, cal_buffer, step_key):
        collect_key, sampling_key, perm_key, update_key, cal_sample_key, cal_probe_key = jax.random.split(step_key, 6)
        training_state, env_state, buffer_state = collect_experience(
            training_state,
            env_state,
            buffer_state,
            collect_key,
            False,
        )
        buffer_state, transitions = replay_buffer.sample(buffer_state)
        batch_keys = jax.random.split(sampling_key, transitions.observation.shape[0])
        batches = jax.vmap(_flatten_ecg_sequence, in_axes=(None, 0, 0))(
            (float(cfg.algo.gamma), state_dim, goal_indices),
            transitions,
            batch_keys,
        )
        batches = jax.tree_util.tree_map(lambda x: jnp.reshape(x, (-1,) + x.shape[2:], order="F"), batches)
        perm = jax.random.permutation(perm_key, batches["obs"].shape[0])
        batches = jax.tree_util.tree_map(lambda x: x[perm], batches)
        neg_perm = jax.random.permutation(update_key, batches["future_goals"].shape[0])
        batches["neg_goals"] = batches["future_goals"][neg_perm]
        flat_batches = batches
        if diagnostics_active:
            diag_limit = min(int(cfg.train.diagnostic_batch_size), int(flat_batches["obs"].shape[0]))
            diag_batches = {
                "obs": flat_batches["obs"][:diag_limit],
                "actions": flat_batches["actions"][:diag_limit],
                "future_goals": flat_batches["future_goals"][:diag_limit],
                "original_goals": flat_batches["original_goals"][:diag_limit],
                "future_successes": flat_batches["future_successes"][:diag_limit],
                "reset_q": flat_batches["reset_q"][:diag_limit],
                "reset_qd": flat_batches["reset_qd"][:diag_limit],
            }
        cal_batch = None
        if use_fast_calibration:
            cal_batch = _sample_calibration_buffer(cal_buffer, cal_sample_key, calibration_batch_size)
        replay_batches = {k: v for k, v in flat_batches.items() if k not in {"reset_q", "reset_qd"}}
        effective_batch_size = max(1, min(int(cfg.train.batch_size), int(replay_batches["obs"].shape[0])))
        num_complete = (replay_batches["obs"].shape[0] // effective_batch_size) * effective_batch_size
        replay_batches = jax.tree_util.tree_map(lambda x: x[:num_complete], replay_batches)
        replay_batches = jax.tree_util.tree_map(
            lambda x: jnp.reshape(x, (-1, effective_batch_size) + x.shape[1:]),
            replay_batches,
        )

        def update_body(ts, replay_batch):
            return update_one(ts, replay_batch, cal_batch)

        training_state, metrics = jax.lax.scan(update_body, training_state, replay_batches)
        metrics = jax.tree_util.tree_map(lambda x: x[-1], metrics)
        if use_fast_calibration:
            training_state, cal_buffer, cal_metrics = maybe_run_calibration(
                training_state,
                cal_buffer,
                flat_batches,
                cal_probe_key,
            )
            metrics.update(cal_metrics)
        metrics["buffer_current_size"] = replay_buffer.size(buffer_state)
        if diagnostics_active:
            return training_state, env_state, buffer_state, cal_buffer, metrics, diag_batches
        return training_state, env_state, buffer_state, cal_buffer, metrics

    @jax.jit
    def training_epoch(training_state, env_state, buffer_state, cal_buffer, epoch_key):
        def body(carry, unused):
            ts, es, bs, cb, key = carry
            key, step_key = jax.random.split(key)
            if diagnostics_active:
                ts, es, bs, cb, metrics, diag_batches = training_step(ts, es, bs, cb, step_key)
                return (ts, es, bs, cb, key), (metrics, diag_batches)
            ts, es, bs, cb, metrics = training_step(ts, es, bs, cb, step_key)
            return (ts, es, bs, cb, key), metrics

        (training_state, env_state, buffer_state, cal_buffer, _), metrics = jax.lax.scan(
            body,
            (training_state, env_state, buffer_state, cal_buffer, epoch_key),
            (),
            length=steps_per_call,
        )
        if diagnostics_active:
            metrics, diag_batches = metrics
            metrics = jax.tree_util.tree_map(lambda x: x[-1], metrics)
            diag_batches = jax.tree_util.tree_map(lambda x: x[-1], diag_batches)
            return training_state, env_state, buffer_state, cal_buffer, metrics, diag_batches
        metrics = jax.tree_util.tree_map(lambda x: x[-1], metrics)
        return training_state, env_state, buffer_state, cal_buffer, metrics

    def deterministic_eval_step(training_state, env_state):
        obs, goal = _split_raw_obs(env_state.obs, state_dim, goal_dim)
        actions = actor_apply(training_state.params["actor"], obs, goal)
        next_state = eval_env.step(env_state, actions)
        return next_state

    @jax.jit
    def run_eval(training_state, eval_key):
        first_state = eval_env.reset(jax.random.split(eval_key, num_eval_envs))

        def body(state, unused):
            return deterministic_eval_step(training_state, state), ()

        final_state, _ = jax.lax.scan(body, first_state, (), length=int(cfg.env.max_episode_steps))
        obs, goal = _split_raw_obs(final_state.obs, state_dim, goal_dim)
        achieved = obs[:, jnp.asarray(goal_indices)]
        final_distance = jnp.linalg.norm(achieved - goal, axis=-1)
        eval_metrics = final_state.info["eval_metrics"].episode_metrics
        success_sum = eval_metrics.get("success", jnp.zeros((num_eval_envs,), dtype=jnp.float32))
        success_rate = jnp.mean(success_sum > 0.0)
        time_near_goal = jnp.mean(success_sum / float(max(1, int(cfg.env.max_episode_steps))))
        return {
            "eval/success_rate": success_rate,
            "eval/final_distance": jnp.mean(final_distance),
            "eval/episode_length": jnp.mean(final_state.info["eval_metrics"].episode_steps),
            "eval/time_near_goal": time_near_goal,
        }

    def run_fast_diagnostic_probe(
        params: dict[str, Any],
        diag_batches: dict[str, jnp.ndarray],
        diag_arrays: dict[str, np.ndarray],
        env_step: int,
        probe_key: jax.Array,
    ) -> tuple[list[dict[str, Any]], dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
        scores = np.asarray(diag_arrays["policy_action_score"], dtype=np.float32).reshape(-1)
        if scores.size == 0 or "reset_q" not in diag_batches or "reset_qd" not in diag_batches:
            return [], {"diag/probe_count": 0, "diag/probe_warning": "missing_reset_state"}, [], []
        count = min(int(cfg.diagnostics.diag_probe_batch_size), scores.size)
        success_threshold = float(getattr(raw_cal_env, "goal_reach_thresh", cfg.env.goal_threshold))
        obs_np_all = np.asarray(diag_arrays["obs"], dtype=np.float32)
        goals_np_all = np.asarray(diag_arrays["future_goals"], dtype=np.float32)
        batch_initial_distance_all = np.linalg.norm(
            obs_np_all[:, np.asarray(goal_indices, dtype=np.int32)] - goals_np_all,
            axis=-1,
        )
        nontrivial_pool = np.flatnonzero(batch_initial_distance_all > success_threshold)
        candidate_pool = nontrivial_pool if nontrivial_pool.size > 0 else np.arange(scores.size)
        top_count = max(
            1,
            min(
                candidate_pool.size,
                max(count, int(math.ceil(float(cfg.diagnostics.diag_probe_top_score_fraction) * candidate_pool.size))),
            ),
        )
        top_order = candidate_pool[np.argsort(-scores[candidate_pool])[:top_count]]
        selected = top_order[:count]
        if selected.size == 0:
            return [], {"diag/probe_count": 0, "diag/probe_warning": "no_candidates"}, [], []
        selected_set = set(int(i) for i in selected.tolist())
        support_all = np.asarray(diag_arrays["support_distances"], dtype=np.float32).reshape(-1)
        future_success_all = np.asarray(diag_arrays.get("future_successes", np.zeros_like(scores)), dtype=np.float32).reshape(-1)
        candidate_rows = [
            {
                "env_step": env_step,
                "candidate_index": int(i),
                "score": float(scores[i]),
                "batch_initial_goal_distance": float(batch_initial_distance_all[i]),
                "nontrivial_candidate": bool(batch_initial_distance_all[i] > success_threshold),
                "selected_for_probe": bool(i in selected_set),
                "action_support_distance": float(support_all[i]) if i < support_all.size else float("nan"),
                "future_success": float(future_success_all[i]) if i < future_success_all.size else float("nan"),
            }
            for i in range(scores.size)
        ]
        reset_q = jnp.asarray(np.asarray(jax.device_get(diag_batches["reset_q"]))[selected], dtype=jnp.float32)
        reset_qd = jnp.asarray(np.asarray(jax.device_get(diag_batches["reset_qd"]))[selected], dtype=jnp.float32)
        goals = jnp.asarray(np.asarray(diag_arrays["future_goals"], dtype=np.float32)[selected], dtype=jnp.float32)
        selected_scores = scores[selected]
        selected_support = support_all[selected]
        selected_batch_initial_distance = batch_initial_distance_all[selected]
        horizon = max(1, int(cfg.diagnostics.diag_probe_horizon))
        n = int(selected.size)
        goal_index_arr = jnp.asarray(goal_indices)
        zero_actions = jnp.zeros((n, action_dim), dtype=jnp.float32)

        @jax.jit
        def rollout_probe(actor_params, q, qd, probe_goals, key):
            q = _maybe_set_goal_in_q(q, probe_goals, get_obs_arity)
            pipeline_state = pipeline_init_cal(q, qd)
            raw_obs = raw_obs_cal(pipeline_state, probe_goals)
            base_state = reset_cal_env(jax.random.split(key, n))
            state = base_state.replace(
                pipeline_state=pipeline_state,
                obs=raw_obs,
                reward=jnp.zeros((n,), dtype=jnp.float32),
                done=jnp.zeros((n,), dtype=jnp.float32),
            )
            initial_obs = raw_obs[..., :state_dim]
            initial_distance = jnp.linalg.norm(initial_obs[..., goal_index_arr] - probe_goals, axis=-1)
            successes = jnp.zeros((n,), dtype=jnp.float32)
            distances = initial_distance.astype(jnp.float32)
            done_mask = jnp.zeros((n,), dtype=bool)
            first_actions = jnp.zeros((n, action_dim), dtype=jnp.float32)
            lengths = jnp.full((n,), horizon, dtype=jnp.int32)

            def body(carry, t):
                state, successes, distances, done_mask, first_actions, lengths = carry
                obs = state.obs[..., :state_dim]
                actions = actor_apply(actor_params, obs, probe_goals)
                first_actions = jnp.where((t == 0), actions, first_actions)
                actions = jnp.where(done_mask[:, None], zero_actions, actions)
                next_state = step_cal(state, actions)
                next_obs = next_state.obs[..., :state_dim]
                achieved = next_obs[..., goal_index_arr]
                fallback_distance = jnp.linalg.norm(achieved - probe_goals, axis=-1)
                step_distance = next_state.metrics.get("dist", fallback_distance)
                step_success = next_state.metrics.get(
                    "success",
                    (step_distance <= success_threshold).astype(jnp.float32),
                )
                active = jnp.logical_not(done_mask)
                raw_done = next_state.done > 0.5
                step_done = raw_done | (step_success >= 0.5)
                newly_done = active & step_done
                successes = jnp.where(newly_done, step_success, successes)
                distances = jnp.where(active, step_distance, distances)
                lengths = jnp.where(newly_done, t + 1, lengths)
                done_mask = done_mask | newly_done
                return (next_state, successes, distances, done_mask, first_actions, lengths), ()

            (state, successes, distances, done_mask, first_actions, lengths), _ = jax.lax.scan(
                body,
                (state, successes, distances, done_mask, first_actions, lengths),
                jnp.arange(horizon, dtype=jnp.int32),
            )
            final_obs = state.obs[..., :state_dim]
            return {
                "initial_obs": initial_obs,
                "final_obs": final_obs,
                "initial_distance": initial_distance,
                "final_distance": distances,
                "successes": successes,
                "first_actions": first_actions,
                "lengths": lengths,
            }

        out = jax.device_get(rollout_probe(params["actor"], reset_q, reset_qd, goals, probe_key))
        goals_np = np.asarray(jax.device_get(goals), dtype=np.float32)
        initial_obs_np = np.asarray(out["initial_obs"], dtype=np.float32)
        final_obs_np = np.asarray(out["final_obs"], dtype=np.float32)
        rollout_initial_distance = np.asarray(out["initial_distance"], dtype=np.float32).reshape(-1)
        initial_distance = np.asarray(selected_batch_initial_distance, dtype=np.float32).reshape(-1)
        final_distance = np.asarray(out["final_distance"], dtype=np.float32).reshape(-1)
        successes = np.asarray(out["successes"], dtype=np.float32).reshape(-1)
        first_actions = np.asarray(out["first_actions"], dtype=np.float32)
        near_goal = initial_distance <= success_threshold
        nontrivial = ~near_goal
        rows: list[dict[str, Any]] = []
        object_rows: list[dict[str, Any]] = []
        for i in range(n):
            object_metrics = None
            if cfg.diagnostics.diag_object_metrics_enable and cfg.env.name.startswith("arm_push"):
                object_metrics = arm_push_object_metrics_from_trace(
                    [initial_obs_np[i], final_obs_np[i]],
                    goals_np[i],
                )
                if object_metrics is not None:
                    object_rows.append({"env_step": env_step, "probe_index": i, **object_metrics})
            row = {
                "env_step": env_step,
                "probe_type": "fast_replay_reset_rollout",
                "candidate_source": "fast_replay_batch_top_score",
                "score": float(selected_scores[i]),
                "success": float(successes[i]),
                "failure": float(1.0 - successes[i]),
                "horizon": horizon,
                "final_goal_distance": float(final_distance[i]),
                "initial_goal_distance": float(initial_distance[i]),
                "rollout_initial_goal_distance": float(rollout_initial_distance[i]),
                "near_goal_initial": bool(near_goal[i]),
                "nontrivial_probe": bool(nontrivial[i]),
                "used_replay_reset": True,
                "reset_mode": "reset_q_qd",
                "action_support_distance": float(selected_support[i]),
                "probe_valid_for_h1": bool(nontrivial[i]),
                "probe_valid_for_h4": bool(nontrivial[i] and cfg.env.name.startswith("arm_push")),
                "first_action_l2": float(np.sum(np.square(first_actions[i]))),
            }
            if object_metrics is not None:
                row.update(
                    {
                        "object_goal_distance_initial": object_metrics.get("object_goal_distance_initial", float("nan")),
                        "object_goal_distance_final": object_metrics.get("object_goal_distance_final", float("nan")),
                        "object_goal_distance_improvement": object_metrics.get(
                            "object_goal_distance_improvement", float("nan")
                        ),
                    }
                )
            rows.append(row)
        valid_h1 = [r for r in rows if r["probe_valid_for_h1"]]
        valid_h4 = [r for r in rows if r["probe_valid_for_h4"]]
        summary = {
            "diag/probe_count": len(rows),
            "diag/high_score_failure_rate": float(np.mean([r["failure"] for r in valid_h1])) if valid_h1 else 0.0,
            "diag/raw_high_score_failure_rate": float(np.mean([r["failure"] for r in rows])) if rows else 0.0,
            "diag/filtered_high_score_failure_rate": float(np.mean([r["failure"] for r in valid_h1])) if valid_h1 else 0.0,
            "diag/num_valid_h1_probe_rows": len(valid_h1),
            "diag/num_valid_h4_probe_rows": len(valid_h4),
            "diag/near_goal_initial_fraction": float(np.mean(near_goal)) if len(near_goal) else 0.0,
            "diag/probe_supported": 1.0,
            "diag/nontrivial_candidate_fraction": float(np.mean(batch_initial_distance_all > success_threshold)),
            "diag/nontrivial_candidate_count": int(np.sum(batch_initial_distance_all > success_threshold)),
            "diag/candidate_initial_distance_p50": float(np.percentile(batch_initial_distance_all, 50)),
            "diag/candidate_initial_distance_p90": float(np.percentile(batch_initial_distance_all, 90)),
            "diag/candidate_initial_distance_p95": float(np.percentile(batch_initial_distance_all, 95)),
        }
        if object_rows:
            summary["diag/object/object_goal_distance_improvement"] = float(
                np.nanmean([r.get("object_goal_distance_improvement", float("nan")) for r in object_rows])
            )
            summary["diag/object/proxy_contact_frequency"] = float(
                np.nanmean([r.get("proxy_contact_frequency", float("nan")) for r in object_rows])
            )
            summary["diag/object/wrong_direction_push_rate"] = float(
                np.nanmean([r.get("wrong_direction_push_rate", float("nan")) for r in object_rows])
            )
        return rows, summary, object_rows, candidate_rows

    start_time = time.perf_counter()
    csv_path = out_dir / "metrics.csv"
    jsonl_path = out_dir / "metrics.jsonl"
    summary_path = out_dir / "summary.csv"
    env_steps_per_actor_step = num_envs * unroll_length
    prefill_steps = max(1, math.ceil(cfg.train.min_replay_size / max(1, env_steps_per_actor_step)))
    for _ in range(prefill_steps):
        key, prefill_key = jax.random.split(key)
        training_state, env_state, buffer_state = collect_experience(
            training_state,
            env_state,
            buffer_state,
            prefill_key,
            True,
        )
    training_state.env_steps.block_until_ready()

    latest_row: dict[str, Any] = {}
    eval_steps: list[int] = []
    eval_successes: list[float] = []
    eval_time_near_goal: list[float] = []
    next_eval_step = max(1, int(cfg.train.eval_interval))
    next_log_step = max(1, int(cfg.train.log_interval))
    next_diag_step = max(1, int(cfg.diagnostics.diag_interval)) if diagnostics_active else None
    best_success = -float("inf")
    best_distance = float("inf")
    best_step = 0
    while int(jax.device_get(training_state.env_steps)) < int(cfg.train.total_env_steps):
        key, train_key = jax.random.split(key)
        remaining_actor_steps = math.ceil(
            max(0, int(cfg.train.total_env_steps) - int(jax.device_get(training_state.env_steps)))
            / max(1, env_steps_per_actor_step)
        )
        if remaining_actor_steps >= steps_per_call:
            if diagnostics_active:
                training_state, env_state, buffer_state, cal_buffer, metrics, diag_batches = training_epoch(
                    training_state,
                    env_state,
                    buffer_state,
                    cal_buffer,
                    train_key,
                )
            else:
                training_state, env_state, buffer_state, cal_buffer, metrics = training_epoch(
                    training_state,
                    env_state,
                    buffer_state,
                    cal_buffer,
                    train_key,
                )
        else:
            if diagnostics_active:
                training_state, env_state, buffer_state, cal_buffer, metrics, diag_batches = training_step(
                    training_state,
                    env_state,
                    buffer_state,
                    cal_buffer,
                    train_key,
                )
            else:
                training_state, env_state, buffer_state, cal_buffer, metrics = training_step(
                    training_state,
                    env_state,
                    buffer_state,
                    cal_buffer,
                    train_key,
                )
        current_step = int(jax.device_get(training_state.env_steps))
        should_eval = current_step >= next_eval_step or current_step >= int(cfg.train.total_env_steps)
        should_diag = bool(diagnostics_active and next_diag_step is not None and current_step >= next_diag_step)
        should_log = current_step >= next_log_step or should_eval or should_diag
        if should_log:
            metrics = jax.tree_util.tree_map(lambda x: jnp.mean(x).block_until_ready(), metrics)
            elapsed = time.perf_counter() - start_time
            online_steps = int(jax.device_get(training_state.online_env_steps))
            calibration_steps = int(jax.device_get(training_state.calibration_env_steps))
            budgeted_online_steps = min(online_steps, max(0, int(cfg.train.total_env_steps) - calibration_steps))
            row = {
                "env_step": min(current_step, int(cfg.train.total_env_steps)),
                "online_env_steps": budgeted_online_steps,
                "replay_size": int(jax.device_get(replay_buffer.size(buffer_state))) * num_envs,
                "episodes": 0,
                "calibration_env_steps": calibration_steps,
                "seed": cfg.train.seed,
                "method_name": cfg.train.method_name,
                "env_name": cfg.env.name,
                "config_hash": resolved_hash,
                "config_path": config_path or "",
                "time/elapsed_sec": elapsed,
                "time/env_steps_per_sec": min(current_step, int(cfg.train.total_env_steps)) / max(elapsed, 1e-6),
                "time/updates_per_sec": int(jax.device_get(training_state.gradient_steps)) / max(elapsed, 1e-6),
                "meta/cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
                "meta/assigned_gpu": os.environ.get("ECGCRL_ASSIGNED_GPU", ""),
                "rollout_envs": num_envs,
                "train/fast_mode": True,
                "train/fast_unroll_length": unroll_length,
                "train/fast_replay_sequence_length": sequence_length,
                "train/fast_steps_per_call": steps_per_call,
                "train/fast_calibration_buffer_size": cal_buffer_capacity if use_fast_calibration else 0,
                "train/fast_calibration_batch_size": calibration_batch_size if use_fast_calibration else 0,
            }
            row.update(_as_float_dict(metrics))
            if should_diag and diag_dir is not None:
                diag_metrics, diag_arrays = _fast_action_diagnostics(cfg, jax.device_get(training_state.params), diag_batches)
                score_bin_rows, ece_payload = compute_score_bins(
                    diag_arrays["policy_action_score"],
                    diag_arrays["future_successes"],
                    support_distances=diag_arrays["support_distances"],
                    num_bins=cfg.diagnostics.diag_num_score_bins,
                )
                row.update(diag_metrics)
                row["diag/ece"] = float(ece_payload.get("ece", 0.0))
                row["diag/ece_raw"] = float(ece_payload.get("ece_raw", row["diag/ece"]))
                row["diag/ece_num_probe_rows"] = float(ece_payload.get("ece_num_probe_rows", 0))
                row["diag/ece_num_nonempty_bins"] = float(ece_payload.get("ece_num_nonempty_bins", 0))
                row["diag/ece_reliable"] = bool(ece_payload.get("ece_reliable", False))
                _write_fast_diag_artifacts(cfg, diag_dir, min(current_step, int(cfg.train.total_env_steps)), diag_metrics, diag_arrays)
                if cfg.diagnostics.diag_probe_enable and diag_dir is not None:
                    key, probe_run_key = jax.random.split(key)
                    try:
                        probe_rows, probe_summary, object_rows, candidate_pool_rows = run_fast_diagnostic_probe(
                            jax.device_get(training_state.params),
                            diag_batches,
                            diag_arrays,
                            min(current_step, int(cfg.train.total_env_steps)),
                            probe_run_key,
                        )
                        row.update(
                            {
                                k: v
                                for k, v in probe_summary.items()
                                if isinstance(v, (int, float, np.integer, np.floating))
                            }
                        )
                        append_csv_rows(diag_dir / "probe_results.csv", probe_rows)
                        append_csv_rows(diag_dir / "probe_candidate_pool.csv", candidate_pool_rows)
                        if object_rows:
                            append_csv_rows(diag_dir / "object_metrics.csv", object_rows)
                        if probe_rows:
                            probe_scores = np.asarray([r["score"] for r in probe_rows], dtype=np.float32)
                            probe_successes = np.asarray([r["success"] for r in probe_rows], dtype=np.float32)
                            probe_support = np.asarray([r["action_support_distance"] for r in probe_rows], dtype=np.float32)
                            probe_bins, probe_ece = compute_score_bins(
                                probe_scores,
                                probe_successes,
                                support_distances=probe_support,
                                num_bins=cfg.diagnostics.diag_num_score_bins,
                            )
                            probe_quantile_bins = compute_score_quantile_bins(
                                probe_scores,
                                probe_successes,
                                support_distances=probe_support,
                                num_bins=cfg.diagnostics.diag_num_score_bins,
                            )
                            probe_rank_metrics = compute_score_rank_metrics(
                                probe_scores,
                                probe_successes,
                                support_distances=probe_support,
                                high_score_mask=np.asarray(
                                    [bool(r.get("probe_valid_for_h1", False)) for r in probe_rows],
                                    dtype=bool,
                                ),
                            )
                            append_csv_rows(
                                diag_dir / "score_bins.csv",
                                [
                                    {
                                        "env_step": min(current_step, int(cfg.train.total_env_steps)),
                                        "source": "probe_rollout_success",
                                        **bin_row,
                                    }
                                    for bin_row in probe_bins
                                ],
                            )
                            append_csv_rows(
                                diag_dir / "score_bins_fixed.csv",
                                [
                                    {
                                        "env_step": min(current_step, int(cfg.train.total_env_steps)),
                                        "source": "probe_rollout_success",
                                        **bin_row,
                                    }
                                    for bin_row in probe_bins
                                ],
                            )
                            append_csv_rows(
                                diag_dir / "score_quantile_bins.csv",
                                [
                                    {
                                        "env_step": min(current_step, int(cfg.train.total_env_steps)),
                                        "source": "probe_rollout_success",
                                        **bin_row,
                                    }
                                    for bin_row in probe_quantile_bins
                                ],
                            )
                            append_csv_rows(
                                diag_dir / "score_bins_quantile.csv",
                                [
                                    {
                                        "env_step": min(current_step, int(cfg.train.total_env_steps)),
                                        "source": "probe_rollout_success",
                                        **bin_row,
                                    }
                                    for bin_row in probe_quantile_bins
                                ],
                            )
                            write_json(
                                diag_dir / "diagnostics_ece.json",
                                {"env_step": min(current_step, int(cfg.train.total_env_steps)), **probe_ece},
                            )
                            write_json(
                                diag_dir / "score_rank_metrics.json",
                                {"env_step": min(current_step, int(cfg.train.total_env_steps)), **probe_rank_metrics},
                            )
                            for metric_key, value in probe_rank_metrics.items():
                                if isinstance(value, (int, float, np.integer, np.floating)):
                                    row[f"diag/rank/{metric_key}"] = value
                            row["diag/ece"] = float(probe_ece.get("ece", row.get("diag/ece", 0.0)))
                            row["diag/ece_raw"] = float(probe_ece.get("ece_raw", row.get("diag/ece", 0.0)))
                            row["diag/ece_num_probe_rows"] = float(probe_ece.get("ece_num_probe_rows", 0))
                            row["diag/ece_num_nonempty_bins"] = float(probe_ece.get("ece_num_nonempty_bins", 0))
                            row["diag/ece_reliable"] = bool(probe_ece.get("ece_reliable", False))
                        write_json(
                            diag_dir / "probe_summary.json",
                            {"env_step": min(current_step, int(cfg.train.total_env_steps)), **probe_summary},
                        )
                    except Exception as exc:
                        write_json(
                            diag_dir / "probe_summary.json",
                            {
                                "env_step": min(current_step, int(cfg.train.total_env_steps)),
                                "diag/probe_count": 0,
                                "probe_error": f"{type(exc).__name__}: {exc}",
                            },
                        )
                        row["diag/probe_count"] = 0.0
                del score_bin_rows
            if should_eval:
                key, eval_run_key = jax.random.split(key)
                eval_metrics = _as_float_dict(run_eval(training_state, eval_run_key))
                row.update(eval_metrics)
                eval_success = float(eval_metrics.get("eval/success_rate", 0.0))
                eval_distance = float(eval_metrics.get("eval/final_distance", 0.0))
                eval_steps.append(int(row["env_step"]))
                eval_successes.append(eval_success)
                eval_time_near_goal.append(float(eval_metrics.get("eval/time_near_goal", 0.0)))
                if eval_success > best_success or (eval_success == best_success and eval_distance < best_distance):
                    best_success = eval_success
                    best_distance = eval_distance
                    best_step = int(row["env_step"])
            row["best_eval/success_rate"] = best_success if best_success > -float("inf") else 0.0
            row["best_eval/final_distance"] = best_distance if best_step else 0.0
            row["best_eval/step"] = best_step
            latest_row = _sanitize_row(row)
            if cfg.train.csv_log:
                _csv_append(csv_path, latest_row)
            if cfg.train.json_log:
                _jsonl_append(jsonl_path, latest_row)
                if diag_dir is not None:
                    _jsonl_append(diag_dir / "metrics.jsonl", latest_row)
            compact = {
                k: latest_row[k]
                for k in latest_row
                if k in {"env_step", "eval/success_rate", "eval/final_distance", "critic_loss", "actor_loss"}
            }
            print(json.dumps(compact, ensure_ascii=False))
            while next_log_step <= current_step:
                next_log_step += max(1, int(cfg.train.log_interval))
            while next_eval_step <= current_step:
                next_eval_step += max(1, int(cfg.train.eval_interval))
            if next_diag_step is not None:
                while next_diag_step <= current_step:
                    next_diag_step += max(1, int(cfg.diagnostics.diag_interval))

    final_elapsed = time.perf_counter() - start_time
    update_steps = int(jax.device_get(training_state.gradient_steps))
    completed_steps = int(cfg.train.total_env_steps)
    calibration_steps = int(jax.device_get(training_state.calibration_env_steps))
    online_steps = min(int(jax.device_get(training_state.online_env_steps)), max(0, completed_steps - calibration_steps))
    final_success_last_n = float(np.mean(eval_successes[-cfg.train.summary_last_n_evals :])) if eval_successes else 0.0
    final_time_last_n = float(np.mean(eval_time_near_goal[-cfg.train.summary_last_n_evals :])) if eval_time_near_goal else 0.0
    summary_row = {
        "config_path": config_path or "",
        "config_name": Path(config_path).stem if config_path else "",
        "config_hash": resolved_hash,
        "output_dir": str(out_dir),
        "method_name": cfg.train.method_name,
        "env_name": cfg.env.name,
        "seed": cfg.train.seed,
        "total_env_steps": cfg.train.total_env_steps,
        "completed_env_steps": completed_steps,
        "online_env_steps": online_steps,
        "update_steps": update_steps,
        "episodes": latest_row.get("episodes", 0),
        "replay_size": latest_row.get("replay_size", 0),
        "calibration_env_steps": calibration_steps,
        "elapsed_sec": final_elapsed,
        "wall_clock_sec": final_elapsed,
        "env_steps_per_sec": completed_steps / max(final_elapsed, 1e-6),
        "updates_per_sec": update_steps / max(final_elapsed, 1e-6),
        "best_eval/success_rate": best_success if best_success > -float("inf") else 0.0,
        "best_eval/final_distance": best_distance if best_step else 0.0,
        "best_eval/step": best_step,
        "summary/final_success_rate_last_n": final_success_last_n,
        "summary/auc_success_rate": _normalized_auc(eval_steps, eval_successes, completed_steps),
        "summary/final_time_near_goal_last_n": final_time_last_n,
        "summary/final_high_score_failure_rate_last_n": 0.0,
        "summary/calibration_budget_consumed_ratio": calibration_steps / max(1, cfg.train.total_env_steps),
        "meta/hostname": socket.gethostname(),
        "meta/pid": os.getpid(),
        "meta/cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
        "meta/assigned_gpu": os.environ.get("ECGCRL_ASSIGNED_GPU", ""),
        "meta/device_count": len(jax.devices()),
        "meta/devices": "|".join(str(d) for d in jax.devices()),
        "train/fast_mode": True,
        "train/fast_unroll_length": unroll_length,
        "train/fast_replay_sequence_length": sequence_length,
        "train/fast_steps_per_call": steps_per_call,
        "train/fast_calibration_buffer_size": cal_buffer_capacity if use_fast_calibration else 0,
        "train/fast_calibration_batch_size": calibration_batch_size if use_fast_calibration else 0,
    }
    summary_row.update(latest_row)
    summary_row = _sanitize_row(summary_row)
    _csv_append(summary_path, summary_row)
    with open(out_dir / "checkpoint_final.pkl", "wb") as f:
        pickle.dump(
            {
                "params": jax.device_get(training_state.params),
                "actor_opt": jax.device_get(training_state.actor_opt),
                "critic_opt": jax.device_get(training_state.critic_opt),
                "update_step": update_steps,
                "dims": {"obs_dim": state_dim, "goal_dim": goal_dim, "action_dim": action_dim},
                "config": dataclass_to_dict(cfg, drop_legacy_aliases=True),
            },
            f,
        )
    if diag_dir is not None:
        write_json(
            diag_dir / "artifact_status.json",
            {
                "status": "completed",
                "env_name": cfg.env.name,
                "method_name": cfg.train.method_name,
                "seed": cfg.train.seed,
                "completed_env_steps": completed_steps,
                "diagnostics_enabled": True,
                "fast_path": True,
                "probe_supported": True,
                "object_candidate_metrics": (diag_dir / "object_candidate_metrics.csv").exists(),
                "object_candidate_summary": (diag_dir / "object_candidate_summary.json").exists(),
                "frontier_candidates": (diag_dir / "frontier_candidates.csv").exists(),
                "frontier_summary": (diag_dir / "frontier_summary.json").exists(),
            },
        )
    return out_dir
