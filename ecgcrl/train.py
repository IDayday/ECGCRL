"""Train ECG-CRL on the standalone PointReach environment.

Example:
    python -m ecgcrl.train --config configs/base_point.yaml --set train.total_env_steps=20000
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import socket
import time
from typing import Any, Dict

import jax
import numpy as np
import yaml

from .agent import ECGCRLAgent
from .calibration import run_calibration_round
from .config import ExperimentConfig, load_config, save_config
from .diagnostics import evaluate_policy, replay_score_diagnostics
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


def make_agent_and_buffers(cfg: ExperimentConfig) -> tuple[Any, Any, Any, ECGCRLAgent, TrajectoryReplayBuffer, CalibrationBuffer]:
    env = make_env(cfg.env, seed=cfg.train.seed)
    eval_env = make_env(cfg.env, seed=cfg.train.seed + 10_000)
    cal_env = make_env(cfg.env, seed=cfg.train.seed + 20_000)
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
    replay = TrajectoryReplayBuffer(capacity=cfg.train.replay_capacity, goal_dim=env.goal_dim, seed=cfg.train.seed)
    cal_buffer = CalibrationBuffer(max_size=cfg.calibration.max_buffer_size, seed=cfg.train.seed + 1)
    return env, eval_env, cal_env, agent, replay, cal_buffer


def summary_row_from_latest(
    latest_row: Dict[str, Any],
    *,
    cfg: ExperimentConfig,
    config_path: str | None,
    out_dir: Path,
    elapsed_sec: float,
    best_eval_success_rate: float,
    best_eval_final_distance: float,
    best_eval_step: int,
    calibration_env_steps: int,
    replay: TrajectoryReplayBuffer,
    agent: ECGCRLAgent,
) -> Dict[str, Any]:
    devices = jax.devices()
    summary = {
        "config_path": config_path or "",
        "config_name": Path(config_path).stem if config_path else "",
        "output_dir": str(out_dir),
        "seed": cfg.train.seed,
        "total_env_steps": cfg.train.total_env_steps,
        "completed_env_steps": latest_row.get("env_step", 0),
        "update_steps": agent.update_step,
        "episodes": replay.num_episodes,
        "replay_size": replay.num_transitions,
        "calibration_env_steps": calibration_env_steps,
        "elapsed_sec": elapsed_sec,
        "env_steps_per_sec": latest_row.get("time/env_steps_per_sec", 0.0),
        "updates_per_sec": latest_row.get("time/updates_per_sec", 0.0),
        "best_eval/success_rate": best_eval_success_rate if best_eval_success_rate > -float("inf") else float("nan"),
        "best_eval/final_distance": best_eval_final_distance if best_eval_step > 0 else float("nan"),
        "best_eval/step": best_eval_step,
        "meta/hostname": socket.gethostname(),
        "meta/pid": os.getpid(),
        "meta/cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
        "meta/assigned_gpu": os.environ.get("ECGCRL_ASSIGNED_GPU", ""),
        "meta/device_count": len(devices),
        "meta/devices": "|".join(str(d) for d in devices),
    }
    summary.update(latest_row)
    return summary


def train(cfg: ExperimentConfig, config_path: str | None = None) -> Path:
    out_dir = Path(cfg.train.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    save_config(cfg, out_dir / "config.resolved.yaml")
    env, eval_env, cal_env, agent, replay, cal_buffer = make_agent_and_buffers(cfg)
    rng = np.random.default_rng(cfg.train.seed)
    start_time = time.perf_counter()

    obs, goal = env.reset()
    episode = EpisodeBuilder()
    last_update_metrics: Dict[str, float] = {}
    latest_row: Dict[str, Any] = {}
    calibration_env_steps = 0
    max_calibration_steps = int(cfg.train.total_env_steps * cfg.calibration.budget_fraction)
    csv_path = out_dir / "metrics.csv"
    summary_path = out_dir / "summary.csv"
    best_eval_success_rate = -float("inf")
    best_eval_final_distance = float("inf")
    best_eval_step = 0

    for env_step in range(1, cfg.train.total_env_steps + 1):
        use_random = env_step <= cfg.train.start_training_steps or replay.num_transitions < cfg.train.min_replay_size
        if use_random:
            action = env.action_space.sample(rng)
        else:
            action = agent.select_action(obs, goal, deterministic=False)
        next_obs, reward, done, info = env.step(action)
        episode.add(obs, action, next_obs, goal, done=done, success=bool(info.get("success", False)))
        obs = next_obs
        if done:
            replay.add_episode(episode.build())
            episode = EpisodeBuilder()
            obs, goal = env.reset()

        if env_step >= cfg.train.update_after and replay.num_transitions >= cfg.train.min_replay_size:
            for _ in range(cfg.train.updates_per_step):
                batch = replay.sample(cfg.train.batch_size)
                cal_batch = None
                if len(cal_buffer) > 0:
                    cal_batch = cal_buffer.sample(min(cfg.train.batch_size, len(cal_buffer)))
                closure_batch = None
                if cfg.closure.enabled and env_step >= cfg.closure.start_step and agent.update_step % max(1, cfg.closure.interval) == 0:
                    closure_bs = max(1, int(cfg.train.batch_size * cfg.closure.batch_fraction))
                    closure_batch = replay.sample_closure(closure_bs, max_total_gap=cfg.closure.max_total_gap)
                last_update_metrics = agent.update(batch, calibration_batch=cal_batch, closure_batch=closure_batch)

        cal_metrics: Dict[str, float] = {}
        if (
            cfg.calibration.enabled
            and env_step >= cfg.calibration.start_step
            and env_step % cfg.calibration.interval == 0
            and replay.num_transitions >= cfg.train.min_replay_size
            and calibration_env_steps < max_calibration_steps
        ):
            remaining = max_calibration_steps - calibration_env_steps
            probes = min(cfg.calibration.probes_per_interval, max(0, remaining // max(1, cfg.calibration.horizon)))
            if probes > 0:
                cal_metrics = run_calibration_round(cal_env, agent, replay, cal_buffer, cfg.calibration, probes)
                calibration_env_steps += probes * cfg.calibration.horizon

        should_log = env_step % cfg.train.log_interval == 0
        should_eval = env_step % cfg.train.eval_interval == 0 or env_step == cfg.train.total_env_steps
        if should_log or should_eval:
            elapsed_sec = time.perf_counter() - start_time
            row: Dict[str, Any] = {
                "env_step": env_step,
                "replay_size": replay.num_transitions,
                "episodes": replay.num_episodes,
                "calibration_env_steps": calibration_env_steps,
                "seed": cfg.train.seed,
                "time/elapsed_sec": elapsed_sec,
                "time/env_steps_per_sec": env_step / max(elapsed_sec, 1e-6),
                "time/updates_per_sec": agent.update_step / max(elapsed_sec, 1e-6),
                "meta/cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
                "meta/assigned_gpu": os.environ.get("ECGCRL_ASSIGNED_GPU", ""),
            }
            row.update(last_update_metrics)
            row.update(cal_metrics)
            row.update(
                replay_score_diagnostics(
                    agent,
                    replay,
                    batch_size=min(cfg.train.diagnostic_batch_size, max(1, replay.num_transitions)),
                )
                if replay.num_transitions > 0
                else {}
            )
            if should_eval:
                eval_metrics = evaluate_policy(eval_env, agent, cfg.train.eval_episodes, cfg.env.max_episode_steps)
                row.update(eval_metrics)
                eval_success = float(eval_metrics.get("eval/success_rate", float("nan")))
                eval_distance = float(eval_metrics.get("eval/final_distance", float("nan")))
                if np.isfinite(eval_success) and (
                    eval_success > best_eval_success_rate
                    or (eval_success == best_eval_success_rate and eval_distance < best_eval_final_distance)
                ):
                    best_eval_success_rate = eval_success
                    best_eval_final_distance = eval_distance
                    best_eval_step = env_step
                agent.save(out_dir / "checkpoint_latest.pkl")
            row["best_eval/success_rate"] = best_eval_success_rate if best_eval_success_rate > -float("inf") else float("nan")
            row["best_eval/final_distance"] = best_eval_final_distance if best_eval_step > 0 else float("nan")
            row["best_eval/step"] = best_eval_step
            latest_row = row
            if cfg.train.csv_log:
                csv_append(csv_path, row)
            compact = {k: row[k] for k in row if k in {"env_step", "eval/success_rate", "eval/final_distance", "critic_loss", "actor_loss", "diag/high_policy_low_evidence_rate", "calibration/success_rate"}}
            print(json.dumps(compact, ensure_ascii=False))

        if cfg.train.save_interval > 0 and env_step % cfg.train.save_interval == 0:
            agent.save(out_dir / f"checkpoint_{env_step}.pkl")

    # Add final unfinished episode if it has data; useful for very short smoke runs.
    try:
        if episode.actions:
            replay.add_episode(episode.build())
    except Exception:
        pass
    agent.save(out_dir / "checkpoint_final.pkl")
    final_elapsed_sec = time.perf_counter() - start_time
    summary_row = summary_row_from_latest(
        latest_row,
        cfg=cfg,
        config_path=config_path,
        out_dir=out_dir,
        elapsed_sec=final_elapsed_sec,
        best_eval_success_rate=best_eval_success_rate,
        best_eval_final_distance=best_eval_final_distance,
        best_eval_step=best_eval_step,
        calibration_env_steps=calibration_env_steps,
        replay=replay,
        agent=agent,
    )
    csv_append(summary_path, summary_row)
    return out_dir


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default=None, help="YAML config path")
    parser.add_argument("--set", action="append", default=[], help="Override, e.g. --set train.total_env_steps=10000")
    args = parser.parse_args()
    overrides = parse_overrides(args.set)
    cfg = load_config(args.config, overrides=overrides)
    train(cfg, config_path=args.config)


if __name__ == "__main__":
    main()
