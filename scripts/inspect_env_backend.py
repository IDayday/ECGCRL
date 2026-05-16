#!/usr/bin/env python
"""Inspect an ECGCRL environment backend through the unified registry."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from ecgcrl.config import EnvConfig
from ecgcrl.envs import make_env


def shape_of(value: Any) -> list[int] | str:
    try:
        return list(np.asarray(value).shape)
    except Exception:
        return type(value).__name__


def inspect_env(env_name: str, backend: str, seed: int, episode_length: int) -> dict[str, Any]:
    cfg = EnvConfig(name=env_name, backend=backend, episode_length=episode_length, max_episode_steps=episode_length)
    env = make_env(cfg, seed=seed)
    obs, goal = env.reset()
    action = env.action_space.sample(np.random.default_rng(seed))
    next_obs, reward, done, info = env.step(action)
    return {
        "env": env_name,
        "canonical_env": cfg.name,
        "backend": cfg.backend,
        "backend_class": type(env).__name__,
        "physics_backend": getattr(env, "physics_backend", ""),
        "reset_output_type": "tuple(obs, goal)",
        "step_output_type": "tuple(obs, reward, done, info)",
        "obs_shape": shape_of(obs),
        "next_obs_shape": shape_of(next_obs),
        "action_shape": shape_of(action),
        "goal_shape": shape_of(goal),
        "reward_shape": shape_of(reward),
        "done_shape": shape_of(done),
        "info_keys": sorted(info.keys()),
        "is_vectorized": False,
        "is_jax_pytree": cfg.backend == "jaxgcrl",
        "needs_jit": cfg.backend == "jaxgcrl",
        "needs_prng_key": cfg.backend == "jaxgcrl",
        "episode_length": cfg.max_episode_steps,
        "goal_source": "reset() second return; JaxGCRL raw obs tail after state_dim" if cfg.backend == "jaxgcrl" else "PointReach sampled goal",
        "achieved_goal_source": "env.achieved_goal(obs)",
        "success_source": "info['success']",
        "distance_source": "info['distance']",
        "success_threshold": cfg.goal_threshold,
        "sample_reward": float(reward),
        "sample_done": bool(done),
        "sample_success": float(info.get("success", 0.0)),
        "sample_distance": float(info.get("distance", np.nan)),
    }


def write_markdown(path: Path, data: dict[str, Any]) -> None:
    lines = [f"# Backend Inspection: {data['env']}", ""]
    for key, value in data.items():
        lines.append(f"- `{key}`: `{value}`")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--env", required=True, help="Environment name, e.g. ant_u_maze")
    parser.add_argument("--backend", default="auto", choices=["auto", "point", "jaxgcrl", "brax"])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--episode-length", type=int, default=64)
    parser.add_argument("--output-dir", default="results/env_fix_s03_inspect")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    data = inspect_env(args.env, args.backend, args.seed, args.episode_length)
    stem = f"{args.env}_{data['backend']}"
    (out_dir / f"{stem}.json").write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    write_markdown(out_dir / f"{stem}.md", data)
    print(json.dumps(data, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
