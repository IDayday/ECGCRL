"""Evaluate a saved ECG-CRL checkpoint."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .agent import ECGCRLAgent
from .config import load_config
from .diagnostics import evaluate_policy
from .envs import make_env


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_dir", type=str, required=True)
    parser.add_argument("--checkpoint", type=str, default="checkpoint_final.pkl")
    parser.add_argument("--episodes", type=int, default=100)
    args = parser.parse_args()
    run_dir = Path(args.run_dir)
    cfg = load_config(run_dir / "config.resolved.yaml")
    env = make_env(cfg.env, seed=cfg.train.seed + 12345)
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
    agent.load(run_dir / args.checkpoint)
    metrics = evaluate_policy(env, agent, args.episodes, cfg.env.max_episode_steps)
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
