"""Trajectory replay with future-goal relabeling and weak negatives."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import numpy as np


@dataclass
class Episode:
    obs: np.ndarray            # [T, obs_dim]
    actions: np.ndarray        # [T, action_dim]
    next_obs: np.ndarray       # [T, obs_dim]
    desired_goals: np.ndarray  # [T, goal_dim]
    dones: np.ndarray          # [T]
    successes: np.ndarray      # [T]

    def __len__(self) -> int:
        return int(self.actions.shape[0])


class EpisodeBuilder:
    """Collects one episode before adding it to the trajectory replay buffer."""

    def __init__(self) -> None:
        self.obs: list[np.ndarray] = []
        self.actions: list[np.ndarray] = []
        self.next_obs: list[np.ndarray] = []
        self.desired_goals: list[np.ndarray] = []
        self.dones: list[float] = []
        self.successes: list[float] = []

    def add(self, obs: np.ndarray, action: np.ndarray, next_obs: np.ndarray, goal: np.ndarray, done: bool, success: bool) -> None:
        self.obs.append(np.asarray(obs, dtype=np.float32))
        self.actions.append(np.asarray(action, dtype=np.float32))
        self.next_obs.append(np.asarray(next_obs, dtype=np.float32))
        self.desired_goals.append(np.asarray(goal, dtype=np.float32))
        self.dones.append(float(done))
        self.successes.append(float(success))

    def build(self) -> Episode:
        if not self.actions:
            raise ValueError("Cannot build an empty episode")
        return Episode(
            obs=np.stack(self.obs, axis=0),
            actions=np.stack(self.actions, axis=0),
            next_obs=np.stack(self.next_obs, axis=0),
            desired_goals=np.stack(self.desired_goals, axis=0),
            dones=np.asarray(self.dones, dtype=np.float32),
            successes=np.asarray(self.successes, dtype=np.float32),
        )


class TrajectoryReplayBuffer:
    """Stores full episodes to preserve same-trajectory future evidence.

    A circular transition buffer is inconvenient for evidence semantics because
    future relabeling must know which states lie on the same physical suffix.
    This implementation stores complete episodes and drops the oldest episodes
    when the transition budget is exceeded.
    """

    def __init__(self, capacity: int, goal_dim: int, seed: int = 0) -> None:
        self.capacity = int(capacity)
        self.goal_dim = int(goal_dim)
        self.episodes: List[Episode] = []
        self.size = 0
        self.rng = np.random.default_rng(seed)

    def achieved_goal(self, obs: np.ndarray) -> np.ndarray:
        return np.asarray(obs[..., : self.goal_dim], dtype=np.float32)

    def add_episode(self, episode: Episode) -> None:
        if len(episode) == 0:
            return
        self.episodes.append(episode)
        self.size += len(episode)
        while self.size > self.capacity and self.episodes:
            removed = self.episodes.pop(0)
            self.size -= len(removed)

    @property
    def num_episodes(self) -> int:
        return len(self.episodes)

    @property
    def num_transitions(self) -> int:
        return self.size

    def can_sample(self, batch_size: int) -> bool:
        return self.size >= batch_size and self.num_episodes > 0

    def _sample_episode(self, min_len: int = 1) -> Episode:
        valid = [ep for ep in self.episodes if len(ep) >= min_len]
        if not valid:
            raise ValueError(f"No episode with min_len={min_len}")
        return valid[int(self.rng.integers(0, len(valid)))]

    def _sample_negative_goal(self, avoid_ep: Episode | None = None) -> np.ndarray:
        # Prefer cross-trajectory negatives; fall back to any achieved goal.
        if self.num_episodes > 1 and avoid_ep is not None:
            candidates = [ep for ep in self.episodes if ep is not avoid_ep and len(ep) > 0]
            ep = candidates[int(self.rng.integers(0, len(candidates)))]
        else:
            ep = self._sample_episode(min_len=1)
        idx = int(self.rng.integers(0, len(ep)))
        return self.achieved_goal(ep.next_obs[idx])

    def sample(self, batch_size: int, max_future_gap: Optional[int] = None) -> Dict[str, np.ndarray]:
        if not self.can_sample(batch_size):
            raise ValueError("Replay buffer does not have enough transitions")
        obs, actions, future_goals, original_goals, neg_goals = [], [], [], [], []
        gaps, dones, successes = [], [], []
        for _ in range(batch_size):
            ep = self._sample_episode(min_len=1)
            t = int(self.rng.integers(0, len(ep)))
            max_h = len(ep) - t
            if max_future_gap is not None:
                max_h = min(max_h, int(max_future_gap))
            h = int(self.rng.integers(1, max_h + 1))
            future_idx = t + h - 1
            obs.append(ep.obs[t])
            actions.append(ep.actions[t])
            future_goals.append(self.achieved_goal(ep.next_obs[future_idx]))
            original_goals.append(ep.desired_goals[t])
            neg_goals.append(self._sample_negative_goal(avoid_ep=ep))
            gaps.append(h)
            dones.append(ep.dones[t])
            successes.append(ep.successes[future_idx])
        return {
            "obs": np.asarray(obs, dtype=np.float32),
            "actions": np.asarray(actions, dtype=np.float32),
            "future_goals": np.asarray(future_goals, dtype=np.float32),
            "original_goals": np.asarray(original_goals, dtype=np.float32),
            "neg_goals": np.asarray(neg_goals, dtype=np.float32),
            "future_gaps": np.asarray(gaps, dtype=np.float32),
            "dones": np.asarray(dones, dtype=np.float32),
            "future_successes": np.asarray(successes, dtype=np.float32),
        }

    def sample_calibration_candidates(self, batch_size: int) -> Dict[str, np.ndarray]:
        """Sample replay starts paired with weakly supported candidate goals."""
        obs, actions, goals = [], [], []
        for _ in range(batch_size):
            ep = self._sample_episode(min_len=1)
            t = int(self.rng.integers(0, len(ep)))
            obs.append(ep.obs[t])
            actions.append(ep.actions[t])
            goals.append(self._sample_negative_goal(avoid_ep=ep))
        return {
            "obs": np.asarray(obs, dtype=np.float32),
            "actions": np.asarray(actions, dtype=np.float32),
            "goals": np.asarray(goals, dtype=np.float32),
        }

    def sample_closure(self, batch_size: int, max_total_gap: int | None = None) -> Dict[str, np.ndarray]:
        """Sample same-trajectory two-segment witnesses for non-recursive closure.

        The closure target is derived from direct evidence gaps, not from the
        critic's own recursive prediction. This preserves the document's safety
        rule: closure is one-sided and non-recursive.
        """
        valid = [ep for ep in self.episodes if len(ep) >= 3]
        if not valid:
            return self.sample(batch_size)
        obs, actions, witness_goals, target_goals = [], [], [], []
        gap1s, gap2s, total_gaps = [], [], []
        for _ in range(batch_size):
            ep = valid[int(self.rng.integers(0, len(valid)))]
            T = len(ep)
            t = int(self.rng.integers(0, T - 2))
            max_total = T - t
            if max_total_gap is not None:
                max_total = min(max_total, int(max_total_gap))
            total = int(self.rng.integers(2, max_total + 1))
            gap1 = int(self.rng.integers(1, total))
            gap2 = total - gap1
            witness_idx = t + gap1 - 1
            target_idx = t + total - 1
            obs.append(ep.obs[t])
            actions.append(ep.actions[t])
            witness_goals.append(self.achieved_goal(ep.next_obs[witness_idx]))
            target_goals.append(self.achieved_goal(ep.next_obs[target_idx]))
            gap1s.append(gap1)
            gap2s.append(gap2)
            total_gaps.append(total)
        return {
            "obs": np.asarray(obs, dtype=np.float32),
            "actions": np.asarray(actions, dtype=np.float32),
            "witness_goals": np.asarray(witness_goals, dtype=np.float32),
            "target_goals": np.asarray(target_goals, dtype=np.float32),
            "gap1": np.asarray(gap1s, dtype=np.float32),
            "gap2": np.asarray(gap2s, dtype=np.float32),
            "total_gaps": np.asarray(total_gaps, dtype=np.float32),
        }


class CalibrationBuffer:
    """Stores online probe labels for the policy reachability head."""

    def __init__(self, max_size: int, seed: int = 0) -> None:
        self.max_size = int(max_size)
        self.rng = np.random.default_rng(seed)
        self.data: list[dict[str, Any]] = []

    def __len__(self) -> int:
        return len(self.data)

    def add(self, obs: np.ndarray, goal: np.ndarray, action: np.ndarray, success: bool, steps: int, score_before: float | None = None) -> None:
        item = {
            "obs": np.asarray(obs, dtype=np.float32),
            "goal": np.asarray(goal, dtype=np.float32),
            "action": np.asarray(action, dtype=np.float32),
            "success": np.float32(1.0 if success else 0.0),
            "steps": np.float32(steps),
            "score_before": np.float32(score_before if score_before is not None else np.nan),
        }
        self.data.append(item)
        if len(self.data) > self.max_size:
            overflow = len(self.data) - self.max_size
            del self.data[:overflow]

    def can_sample(self, batch_size: int) -> bool:
        return len(self.data) >= max(1, batch_size)

    def sample(self, batch_size: int) -> Dict[str, np.ndarray]:
        if not self.data:
            raise ValueError("Calibration buffer is empty")
        idxs = self.rng.integers(0, len(self.data), size=batch_size)
        items = [self.data[int(i)] for i in idxs]
        return {
            "obs": np.stack([x["obs"] for x in items], axis=0),
            "goals": np.stack([x["goal"] for x in items], axis=0),
            "actions": np.stack([x["action"] for x in items], axis=0),
            "successes": np.asarray([x["success"] for x in items], dtype=np.float32),
            "steps": np.asarray([x["steps"] for x in items], dtype=np.float32),
            "score_before": np.asarray([x["score_before"] for x in items], dtype=np.float32),
        }
