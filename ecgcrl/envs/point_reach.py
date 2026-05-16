"""A lightweight goal-conditioned 2D point-reaching environment.

This environment is intentionally simple: it provides a deterministic smoke-test
for the full algorithm without depending on MuJoCo/Brax/JaxGCRL. For paper-grade
experiments, transplant the losses into JaxGCRL and use its AntMaze/Reacher/etc.
"""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np

from ..config import EnvConfig
from .wrappers import BoxSpace


class PointReachEnv:
    obs_dim = 2
    goal_dim = 2
    action_dim = 2

    def __init__(self, cfg: EnvConfig, seed: int = 0) -> None:
        self.cfg = cfg
        self.rng = np.random.default_rng(seed)
        self.observation_space = BoxSpace((self.obs_dim,), cfg.state_low, cfg.state_high)
        self.goal_space = BoxSpace((self.goal_dim,), cfg.goal_low, cfg.goal_high)
        self.action_space = BoxSpace((self.action_dim,), -1.0, 1.0)
        self.goal_indices = np.arange(self.goal_dim, dtype=np.int32)
        self.backend_name = "point"
        self.pos = np.zeros((2,), dtype=np.float32)
        self.goal = np.zeros((2,), dtype=np.float32)
        self.t = 0

    def sample_goal(self) -> np.ndarray:
        return self.goal_space.sample(self.rng)

    def achieved_goal(self, obs: np.ndarray) -> np.ndarray:
        return np.asarray(obs[: self.goal_dim], dtype=np.float32)

    def distance(self, obs: np.ndarray, goal: np.ndarray) -> float:
        return float(np.linalg.norm(self.achieved_goal(obs) - np.asarray(goal, dtype=np.float32)))

    def reset(self, goal: np.ndarray | None = None, state: np.ndarray | None = None) -> Tuple[np.ndarray, np.ndarray]:
        self.t = 0
        if state is None:
            self.pos = self.observation_space.sample(self.rng)
        else:
            self.pos = np.asarray(state, dtype=np.float32).copy()
        if self.cfg.reset_noise > 0:
            self.pos += self.rng.normal(0.0, self.cfg.reset_noise, size=self.pos.shape).astype(np.float32)
        self.pos = np.clip(self.pos, self.cfg.state_low, self.cfg.state_high).astype(np.float32)
        self.goal = np.asarray(goal, dtype=np.float32).copy() if goal is not None else self.sample_goal()
        return self.pos.copy(), self.goal.copy()

    def reset_to(self, state: np.ndarray, goal: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        return self.reset(goal=goal, state=state)

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, Dict[str, float]]:
        action = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
        if self.cfg.action_noise > 0:
            action = action + self.rng.normal(0.0, self.cfg.action_noise, size=action.shape).astype(np.float32)
            action = np.clip(action, -1.0, 1.0)
        self.pos = self.pos + self.cfg.action_scale * action
        self.pos = np.clip(self.pos, self.cfg.state_low, self.cfg.state_high).astype(np.float32)
        self.t += 1
        dist = float(np.linalg.norm(self.pos - self.goal))
        success = dist <= self.cfg.goal_threshold
        timeout = self.t >= self.cfg.max_episode_steps
        done = bool(success or timeout)
        reward = 0.0 if success else -1.0
        info = {"success": float(success), "distance": dist, "timeout": float(timeout), "t": float(self.t)}
        return self.pos.copy(), reward, done, info

    def render_ascii(self, width: int = 21, height: int = 21) -> str:
        grid = [["." for _ in range(width)] for _ in range(height)]

        def to_idx(xy: np.ndarray) -> tuple[int, int]:
            x = int(np.clip((xy[0] - self.cfg.state_low) / (self.cfg.state_high - self.cfg.state_low) * (width - 1), 0, width - 1))
            y = int(np.clip((xy[1] - self.cfg.state_low) / (self.cfg.state_high - self.cfg.state_low) * (height - 1), 0, height - 1))
            return x, height - 1 - y

        ax, ay = to_idx(self.pos)
        gx, gy = to_idx(self.goal)
        grid[gy][gx] = "G"
        grid[ay][ax] = "A"
        return "\n".join("".join(row) for row in grid)


def make_env(cfg: EnvConfig, seed: int = 0) -> PointReachEnv:
    if cfg.name not in {"point_reach", "point"}:
        raise ValueError(f"Point backend supports only 'point_reach'/'point'; got {cfg.name!r}")
    return PointReachEnv(cfg, seed=seed)
