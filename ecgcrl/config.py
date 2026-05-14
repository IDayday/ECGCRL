"""Configuration objects for Evidence-Calibrated Goal-Conditioned RL.

The package intentionally uses only dataclasses + PyYAML so that the code can
be dropped into an existing JAX/JaxGCRL workflow without adding a config system.
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any, Dict, Mapping

import yaml


@dataclass
class EnvConfig:
    name: str = "point_reach"
    max_episode_steps: int = 64
    goal_threshold: float = 0.08
    action_scale: float = 0.08
    action_noise: float = 0.0
    state_low: float = -1.0
    state_high: float = 1.0
    goal_low: float = -0.9
    goal_high: float = 0.9
    reset_noise: float = 0.0


@dataclass
class NetworkConfig:
    hidden_dims: tuple[int, ...] = (256, 256)
    actor_final_scale: float = 0.01
    critic_final_scale: float = 0.01
    twin_critics: bool = True


@dataclass
class OptimConfig:
    actor_lr: float = 3e-4
    critic_lr: float = 3e-4
    beta1: float = 0.9
    beta2: float = 0.999
    eps: float = 1e-8
    grad_clip_norm: float = 10.0


@dataclass
class AlgorithmConfig:
    # Evidence semantics.
    gamma: float = 0.98
    weak_neg_weight: float = 0.10
    weak_neg_margin: float = 0.15
    lower_bound_weight: float = 1.0
    upper_anchor_weight: float = 0.02
    positive_bce_weight: float = 0.10

    # Policy reachability head.
    policy_replay_weight: float = 0.25
    policy_weak_neg_weight: float = 0.05
    policy_consistency_weight: float = 0.10
    calibration_loss_weight: float = 1.0

    # Actor coupling.
    actor_score: str = "policy"  # policy | evidence | min_policy_evidence
    actor_evidence_guard_weight: float = 0.25
    action_anchor_coef: float = 1.0
    action_anchor_mode: str = "evidence_weighted"  # none | constant | evidence_weighted | advantage_weighted
    anchor_decay_steps: int = 250_000
    anchor_min_coef: float = 0.05
    action_l2: float = 1e-4

    # Optional closure, enabled through ClosureConfig.
    closure_loss_weight: float = 0.0
    closure_min_target: float = 0.10

    # Exploration.
    exploration_noise: float = 0.20
    eval_noise: float = 0.0


@dataclass
class CalibrationConfig:
    enabled: bool = False
    start_step: int = 100_000
    interval: int = 5_000
    budget_fraction: float = 0.02
    probes_per_interval: int = 8
    horizon: int = 64
    candidate_batch_size: int = 512
    high_score_weight: float = 1.0
    low_evidence_weight: float = 0.5
    gap_weight: float = 1.0
    uncertainty_weight: float = 0.0
    success_label: float = 1.0
    failure_label: float = 0.0
    max_buffer_size: int = 50_000


@dataclass
class ClosureConfig:
    enabled: bool = False
    start_step: int = 200_000
    interval: int = 1
    batch_fraction: float = 0.25
    loss_weight: float = 0.10
    min_gap_1: int = 1
    min_gap_2: int = 1
    max_total_gap: int = 64


@dataclass
class TrainConfig:
    seed: int = 0
    total_env_steps: int = 50_000
    start_training_steps: int = 2_000
    update_after: int = 1_000
    updates_per_step: int = 1
    batch_size: int = 256
    min_replay_size: int = 1_000
    replay_capacity: int = 1_000_000
    eval_interval: int = 5_000
    eval_episodes: int = 20
    log_interval: int = 1_000
    save_interval: int = 25_000
    output_dir: str = "runs/ecgcrl_point"
    csv_log: bool = True
    diagnostic_batch_size: int = 512


@dataclass
class ExperimentConfig:
    env: EnvConfig = field(default_factory=EnvConfig)
    network: NetworkConfig = field(default_factory=NetworkConfig)
    optim: OptimConfig = field(default_factory=OptimConfig)
    algo: AlgorithmConfig = field(default_factory=AlgorithmConfig)
    calibration: CalibrationConfig = field(default_factory=CalibrationConfig)
    closure: ClosureConfig = field(default_factory=ClosureConfig)
    train: TrainConfig = field(default_factory=TrainConfig)


def _as_tuple_if_needed(value: Any) -> Any:
    if isinstance(value, list):
        return tuple(value)
    return value


def _update_dataclass(obj: Any, values: Mapping[str, Any]) -> Any:
    valid_fields = {f.name: f for f in fields(obj)}
    for key, value in values.items():
        if key not in valid_fields:
            raise KeyError(f"Unknown config key '{key}' for {type(obj).__name__}")
        cur = getattr(obj, key)
        if is_dataclass(cur) and isinstance(value, Mapping):
            _update_dataclass(cur, value)
        else:
            setattr(obj, key, _as_tuple_if_needed(value))
    return obj


def config_from_dict(values: Mapping[str, Any]) -> ExperimentConfig:
    cfg = ExperimentConfig()
    _update_dataclass(cfg, values)
    return cfg


def load_config(path: str | Path | None = None, overrides: Mapping[str, Any] | None = None) -> ExperimentConfig:
    cfg = ExperimentConfig()
    if path is not None:
        with open(path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        _update_dataclass(cfg, data)
    if overrides:
        _update_dataclass(cfg, overrides)
    return cfg


def dataclass_to_dict(obj: Any) -> Dict[str, Any]:
    if is_dataclass(obj):
        return {f.name: dataclass_to_dict(getattr(obj, f.name)) for f in fields(obj)}
    if isinstance(obj, tuple):
        return list(obj)
    return obj


def save_config(cfg: ExperimentConfig, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(dataclass_to_dict(cfg), f, allow_unicode=True, sort_keys=False)
