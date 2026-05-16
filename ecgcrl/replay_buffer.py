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
    reset_states: np.ndarray | None = None  # optional simulator reset snapshots [T, reset_dim]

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
        self.reset_states: list[np.ndarray] = []

    def add(
        self,
        obs: np.ndarray,
        action: np.ndarray,
        next_obs: np.ndarray,
        goal: np.ndarray,
        done: bool,
        success: bool,
        reset_state: np.ndarray | None = None,
    ) -> None:
        self.obs.append(np.asarray(obs, dtype=np.float32))
        self.actions.append(np.asarray(action, dtype=np.float32))
        self.next_obs.append(np.asarray(next_obs, dtype=np.float32))
        self.desired_goals.append(np.asarray(goal, dtype=np.float32))
        self.dones.append(float(done))
        self.successes.append(float(success))
        if reset_state is not None:
            self.reset_states.append(np.asarray(reset_state, dtype=np.float32))

    def build(self) -> Episode:
        if not self.actions:
            raise ValueError("Cannot build an empty episode")
        reset_states = None
        if self.reset_states:
            if len(self.reset_states) != len(self.actions):
                raise ValueError("reset_state must be provided for every transition or none of them")
            reset_states = np.stack(self.reset_states, axis=0)
        return Episode(
            obs=np.stack(self.obs, axis=0),
            actions=np.stack(self.actions, axis=0),
            next_obs=np.stack(self.next_obs, axis=0),
            desired_goals=np.stack(self.desired_goals, axis=0),
            dones=np.asarray(self.dones, dtype=np.float32),
            successes=np.asarray(self.successes, dtype=np.float32),
            reset_states=reset_states,
        )


class TrajectoryReplayBuffer:
    """Stores full episodes to preserve same-trajectory future evidence.

    A circular transition buffer is inconvenient for evidence semantics because
    future relabeling must know which states lie on the same physical suffix.
    This implementation stores complete episodes and drops the oldest episodes
    when the transition budget is exceeded.
    """

    def __init__(self, capacity: int, goal_dim: int, seed: int = 0, goal_indices: np.ndarray | list[int] | None = None) -> None:
        self.capacity = int(capacity)
        self.goal_dim = int(goal_dim)
        if goal_indices is None:
            self.goal_indices = np.arange(self.goal_dim, dtype=np.int32)
        else:
            self.goal_indices = np.asarray(goal_indices, dtype=np.int32)
            self.goal_dim = int(self.goal_indices.shape[0])
        self.episodes: List[Episode] = []
        self.episode_lengths: list[int] = []
        self.episode_ids: list[int] = []
        self.size = 0
        self.rng = np.random.default_rng(seed)
        self._next_episode_id = 0
        self.goal_pool = np.zeros((0, self.goal_dim), dtype=np.float32)
        self.goal_pool_episode_ids = np.zeros((0,), dtype=np.int32)

    def achieved_goal(self, obs: np.ndarray) -> np.ndarray:
        return np.asarray(obs[..., self.goal_indices], dtype=np.float32)

    def add_episode(self, episode: Episode) -> None:
        self.add_episodes([episode])

    def add_episodes(self, episodes: list[Episode]) -> None:
        episodes = [episode for episode in episodes if len(episode) > 0]
        if not episodes:
            return
        episode_lengths = [len(episode) for episode in episodes]
        episode_ids = list(range(self._next_episode_id, self._next_episode_id + len(episodes)))
        self._next_episode_id += len(episodes)
        self.episodes.extend(episodes)
        self.episode_lengths.extend(episode_lengths)
        self.episode_ids.extend(episode_ids)
        self.size += int(sum(episode_lengths))

        achieved_pieces = [self.achieved_goal(episode.next_obs) for episode in episodes]
        id_pieces = [
            np.full((episode_len,), episode_id, dtype=np.int32)
            for episode_len, episode_id in zip(episode_lengths, episode_ids)
        ]
        self.goal_pool = np.concatenate([self.goal_pool, *achieved_pieces], axis=0)
        self.goal_pool_episode_ids = np.concatenate([self.goal_pool_episode_ids, *id_pieces], axis=0)
        while self.size > self.capacity and self.episodes:
            removed = self.episodes.pop(0)
            removed_len = len(removed)
            self.episode_lengths.pop(0)
            self.episode_ids.pop(0)
            self.size -= removed_len
            self.goal_pool = self.goal_pool[removed_len:]
            self.goal_pool_episode_ids = self.goal_pool_episode_ids[removed_len:]

    @property
    def num_episodes(self) -> int:
        return len(self.episodes)

    @property
    def num_transitions(self) -> int:
        return self.size

    def can_sample(self, batch_size: int) -> bool:
        return self.size >= batch_size and self.num_episodes > 0

    def _eligible_episode_indices(self, min_len: int = 1) -> np.ndarray:
        if not self.episode_lengths:
            return np.zeros((0,), dtype=np.int32)
        lengths = np.asarray(self.episode_lengths, dtype=np.int32)
        return np.nonzero(lengths >= int(min_len))[0].astype(np.int32)

    def _sample_episode_indices(self, batch_size: int, min_len: int = 1) -> np.ndarray:
        eligible = self._eligible_episode_indices(min_len=min_len)
        if eligible.size == 0:
            raise ValueError(f"No episode with min_len={min_len}")
        choices = self.rng.integers(0, eligible.size, size=batch_size)
        return eligible[choices]

    def _sample_negative_goals(self, avoid_episode_id: int, batch_size: int) -> np.ndarray:
        if self.goal_pool.shape[0] == 0:
            raise ValueError("Replay buffer does not contain achieved goals")
        idxs = self.rng.integers(0, self.goal_pool.shape[0], size=batch_size)
        if self.num_episodes > 1:
            same_episode = self.goal_pool_episode_ids[idxs] == avoid_episode_id
            while np.any(same_episode):
                idxs[same_episode] = self.rng.integers(0, self.goal_pool.shape[0], size=int(np.sum(same_episode)))
                same_episode = self.goal_pool_episode_ids[idxs] == avoid_episode_id
        return self.goal_pool[idxs]

    def sample(self, batch_size: int, max_future_gap: Optional[int] = None) -> Dict[str, np.ndarray]:
        if not self.can_sample(batch_size):
            raise ValueError("Replay buffer does not have enough transitions")
        obs = np.empty((batch_size, self.episodes[0].obs.shape[-1]), dtype=np.float32)
        actions = np.empty((batch_size, self.episodes[0].actions.shape[-1]), dtype=np.float32)
        future_goals = np.empty((batch_size, self.goal_dim), dtype=np.float32)
        original_goals = np.empty((batch_size, self.goal_dim), dtype=np.float32)
        neg_goals = np.empty((batch_size, self.goal_dim), dtype=np.float32)
        gaps = np.empty((batch_size,), dtype=np.float32)
        dones = np.empty((batch_size,), dtype=np.float32)
        successes = np.empty((batch_size,), dtype=np.float32)
        reset_states = None
        if self.episodes[0].reset_states is not None:
            reset_states = np.empty((batch_size, self.episodes[0].reset_states.shape[-1]), dtype=np.float32)
        ep_indices = self._sample_episode_indices(batch_size, min_len=1)
        for ep_idx in np.unique(ep_indices):
            mask = ep_indices == ep_idx
            sample_idx = np.nonzero(mask)[0]
            ep = self.episodes[int(ep_idx)]
            ep_len = len(ep)
            t = self.rng.integers(0, ep_len, size=sample_idx.size)
            max_h = ep_len - t
            if max_future_gap is not None:
                max_h = np.minimum(max_h, int(max_future_gap))
            h = (self.rng.random(sample_idx.size) * max_h).astype(np.int32) + 1
            future_idx = t + h - 1
            obs[sample_idx] = ep.obs[t]
            actions[sample_idx] = ep.actions[t]
            future_goals[sample_idx] = self.achieved_goal(ep.next_obs[future_idx])
            original_goals[sample_idx] = ep.desired_goals[t]
            neg_goals[sample_idx] = self._sample_negative_goals(self.episode_ids[int(ep_idx)], sample_idx.size)
            gaps[sample_idx] = h.astype(np.float32)
            dones[sample_idx] = ep.dones[t]
            successes[sample_idx] = ep.successes[future_idx]
            if reset_states is not None and ep.reset_states is not None:
                reset_states[sample_idx] = ep.reset_states[t]
        batch = {
            "obs": obs,
            "actions": actions,
            "future_goals": future_goals,
            "original_goals": original_goals,
            "neg_goals": neg_goals,
            "future_gaps": gaps,
            "dones": dones,
            "future_successes": successes,
        }
        if reset_states is not None:
            batch["reset_states"] = reset_states
        return batch

    def sample_calibration_candidates(self, batch_size: int) -> Dict[str, np.ndarray]:
        """Sample replay starts paired with weakly supported candidate goals."""
        obs = np.empty((batch_size, self.episodes[0].obs.shape[-1]), dtype=np.float32)
        actions = np.empty((batch_size, self.episodes[0].actions.shape[-1]), dtype=np.float32)
        goals = np.empty((batch_size, self.goal_dim), dtype=np.float32)
        reset_states = None
        if self.episodes[0].reset_states is not None:
            reset_states = np.empty((batch_size, self.episodes[0].reset_states.shape[-1]), dtype=np.float32)
        ep_indices = self._sample_episode_indices(batch_size, min_len=1)
        for ep_idx in np.unique(ep_indices):
            mask = ep_indices == ep_idx
            sample_idx = np.nonzero(mask)[0]
            ep = self.episodes[int(ep_idx)]
            t = self.rng.integers(0, len(ep), size=sample_idx.size)
            obs[sample_idx] = ep.obs[t]
            actions[sample_idx] = ep.actions[t]
            goals[sample_idx] = self._sample_negative_goals(self.episode_ids[int(ep_idx)], sample_idx.size)
            if reset_states is not None and ep.reset_states is not None:
                reset_states[sample_idx] = ep.reset_states[t]
        batch = {
            "obs": obs,
            "actions": actions,
            "goals": goals,
        }
        if reset_states is not None:
            batch["reset_states"] = reset_states
        return batch

    def sample_closure(self, batch_size: int, max_total_gap: int | None = None) -> Dict[str, np.ndarray]:
        """Sample same-trajectory two-segment witnesses for non-recursive closure.

        The closure target is derived from direct evidence gaps, not from the
        critic's own recursive prediction. This preserves the document's safety
        rule: closure is one-sided and non-recursive.
        """
        valid_indices = self._eligible_episode_indices(min_len=3)
        if valid_indices.size == 0:
            return self.sample(batch_size)
        obs = np.empty((batch_size, self.episodes[0].obs.shape[-1]), dtype=np.float32)
        actions = np.empty((batch_size, self.episodes[0].actions.shape[-1]), dtype=np.float32)
        witness_goals = np.empty((batch_size, self.goal_dim), dtype=np.float32)
        target_goals = np.empty((batch_size, self.goal_dim), dtype=np.float32)
        gap1s = np.empty((batch_size,), dtype=np.float32)
        gap2s = np.empty((batch_size,), dtype=np.float32)
        total_gaps = np.empty((batch_size,), dtype=np.float32)
        ep_indices = valid_indices[self.rng.integers(0, valid_indices.size, size=batch_size)]
        for ep_idx in np.unique(ep_indices):
            mask = ep_indices == ep_idx
            sample_idx = np.nonzero(mask)[0]
            ep = self.episodes[int(ep_idx)]
            T = len(ep)
            t = self.rng.integers(0, T - 2, size=sample_idx.size)
            max_total = T - t
            if max_total_gap is not None:
                max_total = np.minimum(max_total, int(max_total_gap))
            total = (self.rng.random(sample_idx.size) * (max_total - 1)).astype(np.int32) + 2
            gap1 = (self.rng.random(sample_idx.size) * (total - 1)).astype(np.int32) + 1
            gap2 = total - gap1
            witness_idx = t + gap1 - 1
            target_idx = t + total - 1
            obs[sample_idx] = ep.obs[t]
            actions[sample_idx] = ep.actions[t]
            witness_goals[sample_idx] = self.achieved_goal(ep.next_obs[witness_idx])
            target_goals[sample_idx] = self.achieved_goal(ep.next_obs[target_idx])
            gap1s[sample_idx] = gap1.astype(np.float32)
            gap2s[sample_idx] = gap2.astype(np.float32)
            total_gaps[sample_idx] = total.astype(np.float32)
        return {
            "obs": obs,
            "actions": actions,
            "witness_goals": witness_goals,
            "target_goals": target_goals,
            "gap1": gap1s,
            "gap2": gap2s,
            "total_gaps": total_gaps,
        }


class CalibrationBuffer:
    """Stores online probe labels for the policy reachability head."""

    def __init__(self, max_size: int, seed: int = 0) -> None:
        self.max_size = int(max_size)
        self.rng = np.random.default_rng(seed)
        self.data: list[dict[str, Any]] = []

    def __len__(self) -> int:
        return len(self.data)

    def add(
        self,
        obs: np.ndarray,
        goal: np.ndarray,
        action: np.ndarray,
        success: bool,
        steps: int,
        score_before: float | None = None,
        success_bonus: float = 1.0,
        failure_penalty: float = 1.0,
    ) -> None:
        item = {
            "obs": np.asarray(obs, dtype=np.float32),
            "goal": np.asarray(goal, dtype=np.float32),
            "action": np.asarray(action, dtype=np.float32),
            "success": np.float32(1.0 if success else 0.0),
            "steps": np.float32(steps),
            "score_before": np.float32(score_before if score_before is not None else np.nan),
            "success_bonus": np.float32(success_bonus),
            "failure_penalty": np.float32(failure_penalty),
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
            "success_bonus": np.asarray([x["success_bonus"] for x in items], dtype=np.float32),
            "failure_penalty": np.asarray([x["failure_penalty"] for x in items], dtype=np.float32),
        }
