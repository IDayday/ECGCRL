"""Train ECG-CRL on the standalone PointReach environment.

Example:
    python -m ecgcrl.train --config configs/base_point.yaml --set train.total_env_steps=20000
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import socket
import time
from typing import Any, Dict

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
_ENABLE_XLA_CACHE = os.environ.get("ECGCRL_ENABLE_XLA_CACHE", "").lower() in {"1", "true", "yes"}
_ENABLE_XLA_CACHE = _ENABLE_XLA_CACHE or bool(os.environ.get("JAX_COMPILATION_CACHE_DIR"))
if _ENABLE_XLA_CACHE:
    os.environ.setdefault("JAX_COMPILATION_CACHE_DIR", str((Path.cwd() / ".jax_cache" / "ecgcrl_v2").resolve()))
    os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS", "1")

import jax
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

from .agent import ECGCRLAgent
from .calibration import run_calibration_round
from .config import (
    ExperimentConfig,
    calibration_budget_ratio,
    calibration_enabled,
    calibration_interval_steps,
    calibration_rollout_horizon,
    calibration_start_step,
    dataclass_to_dict,
    load_config,
    save_config,
)
from .diagnostics import (
    append_csv_rows,
    compute_score_bins,
    compute_score_quantile_bins,
    compute_score_rank_metrics,
    e2e_action_gap_diagnostics,
    evaluate_policy,
    replay_score_diagnostics,
    run_coverage_diagnostics,
    run_high_score_probe_evaluator,
    run_topology_diagnostics,
    write_json,
)
from .envs import make_env
from .replay_buffer import CalibrationBuffer, EpisodeBuilder, TrajectoryReplayBuffer


def _parse_value(value: str) -> Any:
    # yaml.safe_load handles ints, floats, booleans, null and list syntax such as [64,64].
    try:
        parsed = yaml.safe_load(value)
        return value if parsed is None and value.lower() not in {"none", "null"} else parsed
    except Exception:
        return value


def parse_overrides(items: list[str]) -> Dict[str, Any]:
    root: Dict[str, Any] = {}
    for item in items:
        if "=" not in item:
            raise ValueError(f"Override must be key=value, got {item!r}")
        key, raw = item.split("=", 1)
        cur = root
        parts = key.split(".")
        for p in parts[:-1]:
            cur = cur.setdefault(p, {})
        cur[parts[-1]] = _parse_value(raw)
    return root


def csv_append(path: Path, row: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    # Keep a stable superset field order by rewriting when new keys appear.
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
    new_keys = [k for k in row.keys() if k not in fieldnames]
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


def jsonl_append(path: Path, row: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _sanitize_value(value: Any) -> Any:
    if isinstance(value, float):
        return value if np.isfinite(value) else 0.0
    if isinstance(value, np.floating):
        value = float(value)
        return value if np.isfinite(value) else 0.0
    if isinstance(value, np.integer):
        return int(value)
    return value


def sanitize_row(row: Dict[str, Any]) -> Dict[str, Any]:
    return {k: _sanitize_value(v) for k, v in row.items()}


def config_hash(cfg: ExperimentConfig) -> str:
    payload = yaml.safe_dump(dataclass_to_dict(cfg, drop_legacy_aliases=True), sort_keys=True, allow_unicode=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]


def normalized_auc(eval_steps: list[int], values: list[float], horizon: int) -> float:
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
    unique_xs: list[float] = []
    unique_ys: list[float] = []
    for x, y in zip(xs.tolist(), ys.tolist()):
        if unique_xs and x == unique_xs[-1]:
            unique_ys[-1] = y
        else:
            unique_xs.append(x)
            unique_ys.append(y)
    xs = np.asarray(unique_xs, dtype=np.float64)
    ys = np.asarray(unique_ys, dtype=np.float64)
    if xs[0] > 0.0:
        xs = np.concatenate(([0.0], xs))
        ys = np.concatenate(([ys[0]], ys))
    if xs[-1] < float(horizon):
        xs = np.concatenate((xs, [float(horizon)]))
        ys = np.concatenate((ys, [ys[-1]]))
    area = np.trapezoid(ys, x=xs) if hasattr(np, "trapezoid") else np.trapz(ys, x=xs)
    return float(area / float(horizon))


def make_agent_and_buffers(cfg: ExperimentConfig) -> tuple[Any, Any, Any, ECGCRLAgent, TrajectoryReplayBuffer, CalibrationBuffer]:
    env = make_env(cfg.env, seed=cfg.train.seed)
    eval_env = make_env(cfg.env, seed=cfg.train.seed + int(cfg.env.seed_offset_eval))
    cal_env = make_env(cfg.env, seed=cfg.train.seed + int(cfg.env.seed_offset_calibration))
    agent = ECGCRLAgent(
        obs_dim=env.obs_dim,
        goal_dim=env.goal_dim,
        action_dim=env.action_dim,
        network_cfg=cfg.network,
        algo_cfg=cfg.algo,
        optim_cfg=cfg.optim,
        closure_cfg=cfg.closure,
        seed=cfg.train.seed,
    )
    replay = TrajectoryReplayBuffer(
        capacity=cfg.train.replay_capacity,
        goal_dim=env.goal_dim,
        seed=cfg.train.seed,
        goal_indices=getattr(env, "goal_indices", None),
    )
    cal_buffer = CalibrationBuffer(max_size=cfg.calibration.max_buffer_size, seed=cfg.train.seed + 1)
    return env, eval_env, cal_env, agent, replay, cal_buffer


def diagnostics_enabled(cfg: ExperimentConfig) -> bool:
    return bool(getattr(cfg, "diagnostics", None) and cfg.diagnostics.enable_e2e_diagnostics)


def make_diagnostics_dir(cfg: ExperimentConfig, out_dir: Path) -> Path | None:
    if not diagnostics_enabled(cfg):
        return None
    if cfg.diagnostics.diag_output_dir:
        diag_dir = Path(cfg.diagnostics.diag_output_dir)
    else:
        stamp = time.strftime("%Y%m%d_%H%M%S")
        run_id = f"{stamp}_{cfg.env.name}_{cfg.train.method_name}_seed{cfg.train.seed}"
        diag_dir = Path("outputs") / "e2e_gap" / run_id
    diag_dir.mkdir(parents=True, exist_ok=True)
    save_config(cfg, diag_dir / "run_config.yaml")
    write_json(diag_dir / "run_config.json", dataclass_to_dict(cfg, drop_legacy_aliases=True))
    write_json(
        diag_dir / "args.json",
        {
            "train_output_dir": str(out_dir),
            "diagnostics_output_dir": str(diag_dir),
            "enable_e2e_diagnostics": True,
            "diag_interval": cfg.diagnostics.diag_interval,
            "diag_probe_enable": cfg.diagnostics.diag_probe_enable,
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
        },
    )
    return diag_dir


def effective_rollout_envs(cfg: ExperimentConfig, env: Any) -> int:
    requested = int(cfg.env.parallel_envs or cfg.env.num_envs or 1)
    requested = max(1, min(requested, cfg.train.total_env_steps))
    if requested <= 1 or not hasattr(env, "reset_batch") or not hasattr(env, "step_batch"):
        return 1
    return requested


def update_repeats_for_rollout(cfg: ExperimentConfig, active_envs: int) -> int:
    schedule = str(cfg.train.update_schedule)
    updates_per_step = max(1, int(cfg.train.updates_per_step))
    active_envs = max(1, int(active_envs))
    if schedule == "per_vector_step":
        repeats = updates_per_step
    elif schedule == "jaxgcrl":
        repeats = max(1, math.ceil(active_envs / max(1, int(cfg.train.batch_size)))) * updates_per_step
    elif schedule == "per_env_step":
        repeats = active_envs * updates_per_step
    else:
        raise ValueError(
            "train.update_schedule must be one of per_env_step, per_vector_step, jaxgcrl; "
            f"got {cfg.train.update_schedule!r}"
        )
    if cfg.train.max_updates_per_step > 0:
        repeats = min(repeats, int(cfg.train.max_updates_per_step))
    return int(repeats)


def maybe_flush_episode_chunk(replay: TrajectoryReplayBuffer, episode: EpisodeBuilder, flush_interval: int) -> EpisodeBuilder:
    if flush_interval > 0 and len(episode.actions) >= flush_interval:
        replay.add_episode(episode.build())
        return EpisodeBuilder()
    return episode


def flush_batched_episode_chunks(
    replay: TrajectoryReplayBuffer,
    episodes: list[EpisodeBuilder],
    indices: range,
    done_batch: np.ndarray,
    flush_interval: int,
) -> None:
    ready = []
    ready_indices = []
    for env_idx in indices:
        if not episodes[env_idx].actions:
            continue
        should_flush = bool(done_batch[env_idx]) or (flush_interval > 0 and len(episodes[env_idx].actions) >= flush_interval)
        if should_flush:
            ready.append(episodes[env_idx].build())
            ready_indices.append(env_idx)
    if ready:
        replay.add_episodes(ready)
        for env_idx in ready_indices:
            episodes[env_idx] = EpisodeBuilder()


def stack_replay_batches(batch: dict[str, np.ndarray], num_batches: int, batch_size: int) -> dict[str, np.ndarray]:
    stacked: dict[str, np.ndarray] = {}
    for key, value in batch.items():
        arr = np.asarray(value)
        stacked[key] = arr.reshape((num_batches, batch_size) + arr.shape[1:])
    return stacked


def summary_row_from_latest(
    latest_row: Dict[str, Any],
    *,
    cfg: ExperimentConfig,
    config_path: str | None,
    resolved_config_hash: str,
    out_dir: Path,
    elapsed_sec: float,
    best_eval_success_rate: float,
    best_eval_final_distance: float,
    best_eval_step: int,
    calibration_env_steps: int,
    online_env_steps: int,
    replay: TrajectoryReplayBuffer,
    agent: ECGCRLAgent,
    final_success_rate_last_n: float,
    auc_success_rate: float,
    final_time_near_goal_last_n: float,
    final_high_score_failure_rate_last_n: float,
    metric_fieldnames: list[str],
) -> Dict[str, Any]:
    devices = jax.devices()
    summary = {
        "config_path": config_path or "",
        "config_name": Path(config_path).stem if config_path else "",
        "config_hash": resolved_config_hash,
        "output_dir": str(out_dir),
        "method_name": cfg.train.method_name,
        "env_name": cfg.env.name,
        "seed": cfg.train.seed,
        "total_env_steps": cfg.train.total_env_steps,
        "completed_env_steps": latest_row.get("env_step", 0),
        "online_env_steps": online_env_steps,
        "update_steps": agent.update_step,
        "episodes": replay.num_episodes,
        "replay_size": replay.num_transitions,
        "calibration_env_steps": calibration_env_steps,
        "elapsed_sec": elapsed_sec,
        "wall_clock_sec": elapsed_sec,
        "env_steps_per_sec": latest_row.get("time/env_steps_per_sec", 0.0),
        "updates_per_sec": latest_row.get("time/updates_per_sec", 0.0),
        "best_eval/success_rate": best_eval_success_rate if best_eval_success_rate > -float("inf") else float("nan"),
        "best_eval/final_distance": best_eval_final_distance if best_eval_step > 0 else float("nan"),
        "best_eval/step": best_eval_step,
        "summary/final_success_rate_last_n": final_success_rate_last_n,
        "summary/auc_success_rate": auc_success_rate,
        "summary/final_time_near_goal_last_n": final_time_near_goal_last_n,
        "summary/final_high_score_failure_rate_last_n": final_high_score_failure_rate_last_n,
        "summary/calibration_budget_consumed_ratio": calibration_env_steps / max(1, cfg.train.total_env_steps),
        "meta/hostname": socket.gethostname(),
        "meta/pid": os.getpid(),
        "meta/cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
        "meta/assigned_gpu": os.environ.get("ECGCRL_ASSIGNED_GPU", ""),
        "meta/device_count": len(devices),
        "meta/devices": "|".join(str(d) for d in devices),
    }
    summary.update(latest_row)
    for fieldname in metric_fieldnames:
        summary.setdefault(fieldname, latest_row.get(fieldname, ""))
    return summary


def train(cfg: ExperimentConfig, config_path: str | None = None) -> Path:
    if cfg.train.fast_mode:
        from .fast_jaxgcrl import train_fast_jaxgcrl

        return train_fast_jaxgcrl(cfg, config_path=config_path)
    if cfg.calibration.calibration_loss_weight != 1.0 or cfg.algo.calibration_loss_weight == 1.0:
        cfg.algo.calibration_loss_weight = cfg.calibration.calibration_loss_weight
    out_dir = Path(cfg.train.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    diag_dir = make_diagnostics_dir(cfg, out_dir)
    env, eval_env, cal_env, agent, replay, cal_buffer = make_agent_and_buffers(cfg)
    save_config(cfg, out_dir / "config.resolved.yaml")
    resolved_config_hash = config_hash(cfg)
    rng = np.random.default_rng(cfg.train.seed)
    start_time = time.perf_counter()

    rollout_envs = effective_rollout_envs(cfg, env)
    use_batched_env = rollout_envs > 1
    if use_batched_env:
        obs_batch, goal_batch = env.reset_batch(rollout_envs)
        episodes = [EpisodeBuilder() for _ in range(rollout_envs)]
        obs, goal = None, None
        episode = None
    else:
        obs, goal = env.reset()
        episode = EpisodeBuilder()
        obs_batch, goal_batch, episodes = None, None, None
    last_update_metrics: Dict[str, float] = {}
    latest_row: Dict[str, Any] = {}
    calibration_env_steps = 0
    online_env_steps = 0
    counted_env_steps = 0
    max_calibration_steps = int(cfg.train.total_env_steps * calibration_budget_ratio(cfg.calibration))
    csv_path = out_dir / "metrics.csv"
    jsonl_path = out_dir / "metrics.jsonl"
    summary_path = out_dir / "summary.csv"
    best_eval_success_rate = -float("inf")
    best_eval_final_distance = float("inf")
    best_eval_step = 0
    eval_steps: list[int] = []
    eval_success_rates: list[float] = []
    eval_time_near_goal: list[float] = []
    eval_high_score_failure_rate: list[float] = []
    metric_fieldnames: list[str] = []
    next_log_step = max(1, cfg.train.log_interval)
    next_eval_step = max(1, cfg.train.eval_interval)
    next_diag_step = max(1, int(cfg.diagnostics.diag_interval)) if diagnostics_enabled(cfg) else None
    next_probe_step = max(1, int(cfg.diagnostics.diag_probe_interval)) if diagnostics_enabled(cfg) else None
    next_calibration_step = max(1, calibration_start_step(cfg.calibration))
    next_save_step = cfg.train.save_interval if cfg.train.save_interval > 0 else None
    rollout_flush_interval = max(0, int(cfg.train.rollout_flush_interval))

    while counted_env_steps < cfg.train.total_env_steps:
        if use_batched_env:
            remaining_steps = cfg.train.total_env_steps - counted_env_steps
            active_envs = min(rollout_envs, remaining_steps)
            online_env_steps += active_envs
            counted_env_steps += active_envs
            assert obs_batch is not None and goal_batch is not None and episodes is not None
            use_random = online_env_steps <= cfg.train.start_training_steps or replay.num_transitions < cfg.train.min_replay_size
            if use_random:
                actions = rng.uniform(-1.0, 1.0, size=(active_envs, env.action_dim)).astype(np.float32)
            else:
                actions = agent.select_actions(obs_batch[:active_envs], goal_batch[:active_envs], deterministic=False)
            reset_states = env.get_reset_state_batch() if hasattr(env, "get_reset_state_batch") else None
            if reset_states is not None:
                reset_states = reset_states[:active_envs]
            next_obs_batch, _, done_batch, info_batch = env.step_batch(actions)
            successes = np.asarray(info_batch.get("success", np.zeros((active_envs,), dtype=np.float32))).reshape(-1)
            for env_idx in range(active_envs):
                episodes[env_idx].add(
                    obs_batch[env_idx],
                    actions[env_idx],
                    next_obs_batch[env_idx],
                    goal_batch[env_idx],
                    done=bool(done_batch[env_idx]),
                    success=bool(successes[env_idx]),
                    reset_state=None if reset_states is None else reset_states[env_idx],
                )
            flush_batched_episode_chunks(
                replay,
                episodes,
                range(active_envs),
                done_batch,
                rollout_flush_interval,
            )
            if active_envs == rollout_envs:
                obs_batch = next_obs_batch
                if np.any(done_batch):
                    obs_batch, goal_batch = env.reset_done(done_batch)
            else:
                # This is the exact-accounting tail step; the loop exits after it.
                obs_batch = np.asarray(obs_batch).copy()
                obs_batch[:active_envs] = next_obs_batch

            update_repeats = update_repeats_for_rollout(cfg, active_envs)
        else:
            online_env_steps += 1
            counted_env_steps += 1
            use_random = online_env_steps <= cfg.train.start_training_steps or replay.num_transitions < cfg.train.min_replay_size
            if use_random:
                action = env.action_space.sample(rng)
            else:
                action = agent.select_action(obs, goal, deterministic=False)
            reset_state = env.get_reset_state() if hasattr(env, "get_reset_state") else None
            next_obs, reward, done, info = env.step(action)
            assert episode is not None
            episode.add(
                obs,
                action,
                next_obs,
                goal,
                done=done,
                success=bool(info.get("success", False)),
                reset_state=reset_state,
            )
            obs = next_obs
            if done:
                replay.add_episode(episode.build())
                episode = EpisodeBuilder()
                obs, goal = env.reset()
            elif rollout_flush_interval > 0:
                episode = maybe_flush_episode_chunk(replay, episode, rollout_flush_interval)
            update_repeats = update_repeats_for_rollout(cfg, 1)

        if online_env_steps >= cfg.train.update_after and replay.num_transitions >= cfg.train.min_replay_size:
            use_scanned_updates = (
                update_repeats > 1
                and not cfg.closure.enabled
                and replay.num_transitions >= cfg.train.batch_size * update_repeats
            )
            cal_batch = None
            if len(cal_buffer) > 0:
                cal_batch = cal_buffer.sample(min(cfg.train.batch_size, len(cal_buffer)))
            if use_scanned_updates:
                batch = stack_replay_batches(
                    replay.sample(cfg.train.batch_size * update_repeats),
                    update_repeats,
                    cfg.train.batch_size,
                )
                last_update_metrics = agent.update_many(batch, calibration_batch=cal_batch, closure_batch=None)
            else:
                for _ in range(update_repeats):
                    batch = replay.sample(cfg.train.batch_size)
                    closure_batch = None
                    if cfg.closure.enabled and counted_env_steps >= cfg.closure.start_step and agent.update_step % max(1, cfg.closure.interval) == 0:
                        closure_bs = max(1, int(cfg.train.batch_size * cfg.closure.batch_fraction))
                        closure_batch = replay.sample_closure(closure_bs, max_total_gap=cfg.closure.max_total_gap)
                    last_update_metrics = agent.update(batch, calibration_batch=cal_batch, closure_batch=closure_batch)

        cal_metrics: Dict[str, float] = {}
        if (
            calibration_enabled(cfg.calibration)
            and counted_env_steps >= next_calibration_step
            and replay.num_transitions >= cfg.train.min_replay_size
            and calibration_env_steps < max_calibration_steps
        ):
            remaining = max_calibration_steps - calibration_env_steps
            remaining_total = cfg.train.total_env_steps - counted_env_steps
            max_round_steps = min(remaining, remaining_total)
            probes = cfg.calibration.probes_per_interval
            if probes > 0 and max_round_steps > 0:
                cal_metrics = run_calibration_round(
                    cal_env,
                    agent,
                    replay,
                    cal_buffer,
                    cfg.calibration,
                    probes,
                    max_env_steps=max_round_steps,
                )
                used_steps = int(cal_metrics.get("calibration/env_steps_used", 0.0))
                calibration_env_steps += used_steps
                counted_env_steps += used_steps
            next_calibration_step += max(1, calibration_interval_steps(cfg.calibration))

        should_diag = bool(
            diagnostics_enabled(cfg)
            and next_diag_step is not None
            and counted_env_steps >= next_diag_step
            and replay.num_transitions > 0
        )
        should_probe = bool(
            diagnostics_enabled(cfg)
            and cfg.diagnostics.diag_probe_enable
            and next_probe_step is not None
            and counted_env_steps >= next_probe_step
            and replay.num_transitions > 0
        )
        should_log = counted_env_steps >= next_log_step or counted_env_steps >= cfg.train.total_env_steps or should_diag or should_probe
        should_eval = counted_env_steps >= next_eval_step or counted_env_steps >= cfg.train.total_env_steps
        if should_log or should_eval:
            elapsed_sec = time.perf_counter() - start_time
            row: Dict[str, Any] = {
                "env_step": counted_env_steps,
                "online_env_steps": online_env_steps,
                "replay_size": replay.num_transitions,
                "episodes": replay.num_episodes,
                "calibration_env_steps": calibration_env_steps,
                "seed": cfg.train.seed,
                "method_name": cfg.train.method_name,
                "env_name": cfg.env.name,
                "config_hash": resolved_config_hash,
                "config_path": config_path or "",
                "time/elapsed_sec": elapsed_sec,
                "time/env_steps_per_sec": counted_env_steps / max(elapsed_sec, 1e-6),
                "time/updates_per_sec": agent.update_step / max(elapsed_sec, 1e-6),
                "meta/cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
                "meta/assigned_gpu": os.environ.get("ECGCRL_ASSIGNED_GPU", ""),
                "rollout_envs": rollout_envs,
                "train/update_schedule": cfg.train.update_schedule,
                "train/rollout_flush_interval": rollout_flush_interval,
            }
            row.update(last_update_metrics)
            row.update(cal_metrics)
            diag_arrays: dict[str, np.ndarray] | None = None
            if should_diag:
                diag_batch = replay.sample(min(cfg.train.diagnostic_batch_size, max(1, replay.num_transitions)))
                row.update(
                    replay_score_diagnostics(
                        agent,
                        replay,
                        batch_size=min(cfg.train.diagnostic_batch_size, max(1, replay.num_transitions)),
                    )
                )
                diag_metrics, diag_arrays = e2e_action_gap_diagnostics(
                    agent,
                    diag_batch,
                    support_mode=cfg.diagnostics.diag_support_mode,
                    knn_k=cfg.diagnostics.diag_knn_k,
                    support_violation_threshold=cfg.diagnostics.diag_support_violation_threshold,
                )
                row.update(diag_metrics)
                score_bin_rows, ece_payload = compute_score_bins(
                    diag_arrays["policy_action_score"],
                    diag_arrays["future_successes"],
                    support_distances=diag_arrays["support_distances"],
                    num_bins=cfg.diagnostics.diag_num_score_bins,
                )
                row["diag/ece"] = float(ece_payload.get("ece", 0.0))
                row["diag/ece_raw"] = float(ece_payload.get("ece_raw", row["diag/ece"]))
                row["diag/ece_num_probe_rows"] = float(ece_payload.get("ece_num_probe_rows", 0))
                row["diag/ece_num_nonempty_bins"] = float(ece_payload.get("ece_num_nonempty_bins", 0))
                row["diag/ece_reliable"] = bool(ece_payload.get("ece_reliable", False))
                quantile_rows = compute_score_quantile_bins(
                    diag_arrays["policy_action_score"],
                    diag_arrays["future_successes"],
                    support_distances=diag_arrays["support_distances"],
                    num_bins=cfg.diagnostics.diag_num_score_bins,
                )
                rank_metrics = compute_score_rank_metrics(
                    diag_arrays["policy_action_score"],
                    diag_arrays["future_successes"],
                    support_distances=diag_arrays["support_distances"],
                )
                for key, value in rank_metrics.items():
                    if isinstance(value, (int, float, np.integer, np.floating)):
                        row[f"diag/rank/{key}"] = value
                if diag_dir is not None:
                    enriched_bins = [
                        {
                            "env_step": counted_env_steps,
                            "source": "diagnostic_batch_future_success",
                            **bin_row,
                        }
                        for bin_row in score_bin_rows
                    ]
                    append_csv_rows(diag_dir / "score_bins.csv", enriched_bins)
                    append_csv_rows(diag_dir / "score_bins_fixed.csv", enriched_bins)
                    append_csv_rows(diag_dir / "diagnostics_score_bins.csv", enriched_bins)
                    append_csv_rows(
                        diag_dir / "score_quantile_bins.csv",
                        [
                            {
                                "env_step": counted_env_steps,
                                "source": "diagnostic_batch_future_success",
                                **bin_row,
                            }
                            for bin_row in quantile_rows
                        ],
                    )
                    append_csv_rows(
                        diag_dir / "score_bins_quantile.csv",
                        [
                            {
                                "env_step": counted_env_steps,
                                "source": "diagnostic_batch_future_success",
                                **bin_row,
                            }
                            for bin_row in quantile_rows
                        ],
                    )
                    jsonl_append(
                        diag_dir / "support_metrics.jsonl",
                        {
                            "env_step": counted_env_steps,
                            "update_step": agent.update_step,
                            "score_replay_action_proxy": row.get("diag/score_replay_action_proxy", 0.0),
                            "score_policy_action_proxy": row.get("diag/score_policy_action_proxy", 0.0),
                            "score_action_proxy_gap": row.get("diag/score_action_proxy_gap", 0.0),
                            "abs_score_action_proxy_gap": row.get("diag/abs_score_action_proxy_gap", 0.0),
                            "policy_action_l2_to_replay_action": row.get("diag/policy_action_l2_to_replay_action", 0.0),
                            "action_support_distance": row.get("diag/action_support_distance", 0.0),
                            "support_violation_rate": row.get("diag/support_violation_rate", 0.0),
                        },
                    )
                    write_json(diag_dir / "diagnostics_ece.json", {"env_step": counted_env_steps, **ece_payload})
                    write_json(diag_dir / "score_rank_metrics.json", {"env_step": counted_env_steps, **rank_metrics})
                if cfg.diagnostics.diag_coverage_enable:
                    coverage_eval_rows, coverage_candidate_rows, coverage_summary = run_coverage_diagnostics(
                        eval_env,
                        agent,
                        replay,
                        env_step=counted_env_steps,
                        knn_k=cfg.diagnostics.diag_coverage_knn_k,
                        eval_goal_sample_size=cfg.diagnostics.diag_coverage_eval_goal_sample_size,
                        replay_goal_sample_size=cfg.diagnostics.diag_coverage_replay_goal_sample_size,
                        candidate_batch_size=cfg.train.diagnostic_batch_size,
                        support_mode=cfg.diagnostics.diag_support_mode,
                        support_knn_k=cfg.diagnostics.diag_knn_k,
                    )
                    for key, value in coverage_summary.items():
                        if isinstance(value, (int, float, np.integer, np.floating, bool, np.bool_)):
                            row[f"diag/coverage/{key}"] = value
                    if diag_dir is not None:
                        append_csv_rows(diag_dir / "eval_goal_to_replay_knn.csv", coverage_eval_rows)
                        append_csv_rows(diag_dir / "candidate_score_support_success.csv", coverage_candidate_rows)
                        write_json(diag_dir / "coverage_summary.json", coverage_summary)
                if cfg.diagnostics.diag_topology_enable:
                    topology_rows, topology_summary = run_topology_diagnostics(
                        eval_env,
                        agent,
                        replay,
                        env_step=counted_env_steps,
                        candidate_count=cfg.diagnostics.diag_topology_candidate_count,
                        horizon=cfg.diagnostics.diag_probe_horizon,
                    )
                    for key, value in topology_summary.items():
                        if isinstance(value, (int, float, np.integer, np.floating, bool, np.bool_)):
                            row[f"diag/topology/{key}"] = value
                    if diag_dir is not None:
                        append_csv_rows(diag_dir / "topology_candidates.csv", topology_rows)
                        write_json(diag_dir / "topology_summary.json", topology_summary)
            if should_eval:
                eval_metrics = evaluate_policy(eval_env, agent, cfg.train.eval_episodes, cfg.env.max_episode_steps)
                row.update(eval_metrics)
                eval_success = float(eval_metrics.get("eval/success_rate", float("nan")))
                eval_distance = float(eval_metrics.get("eval/final_distance", float("nan")))
                eval_steps.append(counted_env_steps)
                eval_success_rates.append(eval_success if np.isfinite(eval_success) else 0.0)
                eval_time_near_goal.append(float(eval_metrics.get("eval/time_near_goal", 0.0)))
                if np.isfinite(eval_success) and (
                    eval_success > best_eval_success_rate
                    or (eval_success == best_eval_success_rate and eval_distance < best_eval_final_distance)
                ):
                    best_eval_success_rate = eval_success
                    best_eval_final_distance = eval_distance
                    best_eval_step = counted_env_steps
                agent.save(out_dir / "checkpoint_latest.pkl")
            if should_probe:
                probe_rows, probe_summary, object_rows = run_high_score_probe_evaluator(
                    eval_env,
                    agent,
                    replay,
                    env_step=counted_env_steps,
                    batch_size=cfg.diagnostics.diag_probe_batch_size,
                    horizon=cfg.diagnostics.diag_probe_horizon,
                    top_score_fraction=cfg.diagnostics.diag_probe_top_score_fraction,
                    support_mode=cfg.diagnostics.diag_support_mode,
                    knn_k=cfg.diagnostics.diag_knn_k,
                    include_object_metrics=cfg.diagnostics.diag_object_metrics_enable,
                )
                row.update({k: v for k, v in probe_summary.items() if isinstance(v, (int, float, np.integer, np.floating))})
                if diag_dir is not None:
                    append_csv_rows(diag_dir / "probe_results.csv", probe_rows)
                    if object_rows:
                        append_csv_rows(diag_dir / "object_metrics.csv", object_rows)
                    probe_bins, probe_ece = compute_score_bins(
                        np.asarray([r["score"] for r in probe_rows], dtype=np.float32),
                        np.asarray([r["success"] for r in probe_rows], dtype=np.float32),
                        support_distances=np.asarray([r["action_support_distance"] for r in probe_rows], dtype=np.float32),
                        num_bins=cfg.diagnostics.diag_num_score_bins,
                    )
                    probe_quantile_bins = compute_score_quantile_bins(
                        np.asarray([r["score"] for r in probe_rows], dtype=np.float32),
                        np.asarray([r["success"] for r in probe_rows], dtype=np.float32),
                        support_distances=np.asarray([r["action_support_distance"] for r in probe_rows], dtype=np.float32),
                        num_bins=cfg.diagnostics.diag_num_score_bins,
                    )
                    probe_rank_metrics = compute_score_rank_metrics(
                        np.asarray([r["score"] for r in probe_rows], dtype=np.float32),
                        np.asarray([r["success"] for r in probe_rows], dtype=np.float32),
                        support_distances=np.asarray([r["action_support_distance"] for r in probe_rows], dtype=np.float32),
                        high_score_mask=np.asarray([bool(r.get("probe_valid_for_h1", False)) for r in probe_rows], dtype=bool),
                    )
                    append_csv_rows(
                        diag_dir / "score_bins.csv",
                        [{"env_step": counted_env_steps, "source": "probe_rollout_success", **bin_row} for bin_row in probe_bins],
                    )
                    append_csv_rows(
                        diag_dir / "score_bins_fixed.csv",
                        [{"env_step": counted_env_steps, "source": "probe_rollout_success", **bin_row} for bin_row in probe_bins],
                    )
                    append_csv_rows(
                        diag_dir / "score_quantile_bins.csv",
                        [{"env_step": counted_env_steps, "source": "probe_rollout_success", **bin_row} for bin_row in probe_quantile_bins],
                    )
                    append_csv_rows(
                        diag_dir / "score_bins_quantile.csv",
                        [{"env_step": counted_env_steps, "source": "probe_rollout_success", **bin_row} for bin_row in probe_quantile_bins],
                    )
                    write_json(diag_dir / "probe_summary.json", {"env_step": counted_env_steps, **probe_summary})
                    write_json(diag_dir / "diagnostics_ece.json", {"env_step": counted_env_steps, **probe_ece})
                    write_json(diag_dir / "score_rank_metrics.json", {"env_step": counted_env_steps, **probe_rank_metrics})
                    row["diag/ece"] = float(probe_ece.get("ece", row.get("diag/ece", 0.0)))
                    row["diag/ece_raw"] = float(probe_ece.get("ece_raw", row.get("diag/ece", 0.0)))
                    row["diag/ece_num_probe_rows"] = float(probe_ece.get("ece_num_probe_rows", 0))
                    row["diag/ece_num_nonempty_bins"] = float(probe_ece.get("ece_num_nonempty_bins", 0))
                    row["diag/ece_reliable"] = bool(probe_ece.get("ece_reliable", False))
                    for key, value in probe_rank_metrics.items():
                        if isinstance(value, (int, float, np.integer, np.floating)):
                            row[f"diag/rank/{key}"] = value
                    summary_payload = {
                        "env_step": counted_env_steps,
                        "train_output_dir": str(out_dir),
                        "diagnostics_output_dir": str(diag_dir),
                        "probe_summary": probe_summary,
                        "latest_metrics": {k: v for k, v in row.items() if str(k).startswith("diag/")},
                    }
                    write_json(diag_dir / "diagnostics_summary.json", summary_payload)
                eval_high_score_failure_rate.append(float(row.get("diag/high_score_failure_rate", 0.0)))
            row["best_eval/success_rate"] = best_eval_success_rate if best_eval_success_rate > -float("inf") else float("nan")
            row["best_eval/final_distance"] = best_eval_final_distance if best_eval_step > 0 else float("nan")
            row["best_eval/step"] = best_eval_step
            row = sanitize_row(row)
            for key in row.keys():
                if key not in metric_fieldnames:
                    metric_fieldnames.append(key)
            latest_row = row
            if cfg.train.csv_log:
                csv_append(csv_path, row)
            if cfg.train.json_log:
                jsonl_append(jsonl_path, row)
            compact = {k: row[k] for k in row if k in {"env_step", "eval/success_rate", "eval/final_distance", "critic_loss", "actor_loss", "diag/high_policy_low_evidence_rate", "calibration/success_rate"}}
            print(json.dumps(compact, ensure_ascii=False))
            while next_log_step <= counted_env_steps:
                next_log_step += max(1, cfg.train.log_interval)
            while next_eval_step <= counted_env_steps:
                next_eval_step += max(1, cfg.train.eval_interval)
            if next_diag_step is not None:
                while next_diag_step <= counted_env_steps:
                    next_diag_step += max(1, int(cfg.diagnostics.diag_interval))
            if next_probe_step is not None:
                while next_probe_step <= counted_env_steps:
                    next_probe_step += max(1, int(cfg.diagnostics.diag_probe_interval))

        if next_save_step is not None and counted_env_steps >= next_save_step:
            agent.save(out_dir / f"checkpoint_{counted_env_steps}.pkl")
            while next_save_step is not None and next_save_step <= counted_env_steps:
                next_save_step += cfg.train.save_interval

    # Add final unfinished episode if it has data; useful for very short smoke runs.
    try:
        if use_batched_env and episodes is not None:
            for ep in episodes:
                if ep.actions:
                    replay.add_episode(ep.build())
        elif episode is not None and episode.actions:
            replay.add_episode(episode.build())
    except Exception:
        pass
    agent.save(out_dir / "checkpoint_final.pkl")
    final_elapsed_sec = time.perf_counter() - start_time
    summary_row = summary_row_from_latest(
        latest_row,
        cfg=cfg,
        config_path=config_path,
        resolved_config_hash=resolved_config_hash,
        out_dir=out_dir,
        elapsed_sec=final_elapsed_sec,
        best_eval_success_rate=best_eval_success_rate,
        best_eval_final_distance=best_eval_final_distance,
        best_eval_step=best_eval_step,
        calibration_env_steps=calibration_env_steps,
        online_env_steps=online_env_steps,
        replay=replay,
        agent=agent,
        final_success_rate_last_n=float(np.mean(eval_success_rates[-cfg.train.summary_last_n_evals :])) if eval_success_rates else 0.0,
        auc_success_rate=normalized_auc(eval_steps, eval_success_rates, cfg.train.total_env_steps),
        final_time_near_goal_last_n=float(np.mean(eval_time_near_goal[-cfg.train.summary_last_n_evals :])) if eval_time_near_goal else 0.0,
        final_high_score_failure_rate_last_n=float(np.mean(eval_high_score_failure_rate[-cfg.train.summary_last_n_evals :])) if eval_high_score_failure_rate else 0.0,
        metric_fieldnames=metric_fieldnames,
    )
    summary_row = sanitize_row(summary_row)
    csv_append(summary_path, summary_row)
    if diag_dir is not None:
        write_json(
            diag_dir / "artifact_status.json",
            {
                "status": "completed",
                "env_name": cfg.env.name,
                "method_name": cfg.train.method_name,
                "seed": cfg.train.seed,
                "completed_env_steps": summary_row.get("completed_env_steps", 0),
                "diagnostics_enabled": True,
                "probe_enabled": cfg.diagnostics.diag_probe_enable,
            },
        )
    return out_dir


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default=None, help="YAML config path")
    parser.add_argument("--set", action="append", default=[], help="Override, e.g. --set train.total_env_steps=10000")
    parser.add_argument("--enable_e2e_diagnostics", action="store_true", help="Enable diagnostic-only E2E gap logging.")
    parser.add_argument("--diag_interval", type=int, default=None)
    parser.add_argument("--diag_num_score_bins", type=int, default=None)
    parser.add_argument("--diag_quantile_bins", action="store_true")
    parser.add_argument("--diag_support_mode", choices=["batch_l2", "batch_knn", "none"], default=None)
    parser.add_argument("--diag_knn_k", type=int, default=None)
    parser.add_argument("--diag_probe_enable", action="store_true")
    parser.add_argument("--diag_probe_interval", type=int, default=None)
    parser.add_argument("--diag_probe_batch_size", type=int, default=None)
    parser.add_argument("--diag_probe_horizon", type=int, default=None)
    parser.add_argument("--diag_probe_top_score_fraction", type=float, default=None)
    parser.add_argument("--diag_object_metrics_enable", action="store_true")
    parser.add_argument("--diag_coverage_enable", action="store_true")
    parser.add_argument("--diag_coverage_knn_k", type=int, default=None)
    parser.add_argument("--diag_coverage_eval_goal_sample_size", type=int, default=None)
    parser.add_argument("--diag_coverage_replay_goal_sample_size", type=int, default=None)
    parser.add_argument("--diag_topology_enable", action="store_true")
    parser.add_argument("--diag_topology_candidate_count", type=int, default=None)
    parser.add_argument("--diag_output_dir", type=str, default=None)
    parser.add_argument("--diag_run_tag", type=str, default=None)
    args = parser.parse_args()
    overrides = parse_overrides(args.set)
    cfg = load_config(args.config, overrides=overrides)
    if args.enable_e2e_diagnostics:
        cfg.diagnostics.enable_e2e_diagnostics = True
    if args.diag_interval is not None:
        cfg.diagnostics.diag_interval = int(args.diag_interval)
    if args.diag_num_score_bins is not None:
        cfg.diagnostics.diag_num_score_bins = int(args.diag_num_score_bins)
    if args.diag_quantile_bins:
        cfg.diagnostics.diag_quantile_bins = True
    if args.diag_support_mode is not None:
        cfg.diagnostics.diag_support_mode = args.diag_support_mode
    if args.diag_knn_k is not None:
        cfg.diagnostics.diag_knn_k = int(args.diag_knn_k)
    if args.diag_probe_enable:
        cfg.diagnostics.diag_probe_enable = True
    if args.diag_probe_interval is not None:
        cfg.diagnostics.diag_probe_interval = int(args.diag_probe_interval)
    if args.diag_probe_batch_size is not None:
        cfg.diagnostics.diag_probe_batch_size = int(args.diag_probe_batch_size)
    if args.diag_probe_horizon is not None:
        cfg.diagnostics.diag_probe_horizon = int(args.diag_probe_horizon)
    if args.diag_probe_top_score_fraction is not None:
        cfg.diagnostics.diag_probe_top_score_fraction = float(args.diag_probe_top_score_fraction)
    if args.diag_object_metrics_enable:
        cfg.diagnostics.diag_object_metrics_enable = True
    if args.diag_coverage_enable:
        cfg.diagnostics.diag_coverage_enable = True
    if args.diag_coverage_knn_k is not None:
        cfg.diagnostics.diag_coverage_knn_k = int(args.diag_coverage_knn_k)
    if args.diag_coverage_eval_goal_sample_size is not None:
        cfg.diagnostics.diag_coverage_eval_goal_sample_size = int(args.diag_coverage_eval_goal_sample_size)
    if args.diag_coverage_replay_goal_sample_size is not None:
        cfg.diagnostics.diag_coverage_replay_goal_sample_size = int(args.diag_coverage_replay_goal_sample_size)
    if args.diag_topology_enable:
        cfg.diagnostics.diag_topology_enable = True
    if args.diag_topology_candidate_count is not None:
        cfg.diagnostics.diag_topology_candidate_count = int(args.diag_topology_candidate_count)
    if args.diag_output_dir is not None:
        cfg.diagnostics.diag_output_dir = args.diag_output_dir
    if args.diag_run_tag is not None:
        cfg.diagnostics.diag_run_tag = args.diag_run_tag
    train(cfg, config_path=args.config)


if __name__ == "__main__":
    main()
