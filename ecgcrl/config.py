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
    backend: str = "auto"
    episode_length: int | None = None
    eval_episodes: int | None = None
    success_threshold: float | None = None
    distance_metric: str = "euclidean"
    num_envs: int = 1
    parallel_envs: int | None = None
    action_repeat: int = 1
    seed_offset_eval: int = 10_000
    seed_offset_calibration: int = 20_000
    normalize_obs: bool = False
    clip_actions: bool = True
    jaxgcrl_path: str | None = None
    jaxgcrl_backend: str | None = None
    brax_backend: str | None = None
    device: str = "auto"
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
    evidence_lower_bound_loss: bool = True
    weak_negative_weight: float = 0.10
    future_positive_weighting: str = "gamma_h"  # none | gamma_h | inverse_h | exp_decay
    lower_bound_margin: float = 0.0
    log_positive_negative_score_stats: bool = True

    # Legacy aliases kept for backward compatibility with existing configs.
    weak_neg_weight: float = 0.10
    weak_neg_margin: float = 0.15
    lower_bound_weight: float = 1.0
    upper_anchor_weight: float = 0.02
    positive_bce_weight: float = 0.10

    # Policy reachability head.
    use_policy_score_head: bool = True
    policy_score_weight: float = 1.0
    evidence_score_weight: float = 1.0
    policy_uses_evidence_score: bool = False
    policy_uses_policy_score: bool = True
    score_gap_penalty_weight: float = 0.25

    # Legacy head-training coefficients.
    policy_replay_weight: float = 0.25
    policy_weak_neg_weight: float = 0.05
    policy_consistency_weight: float = 0.10
    calibration_loss_weight: float = 1.0

    # Actor coupling.
    actor_score: str = "policy"  # policy | evidence | min_policy_evidence
    actor_evidence_guard_weight: float = 0.25
    action_anchor_weight: float = 1.0
    action_anchor_mode: str = "evidence_weighted"  # none | constant | evidence_weighted | decay
    action_anchor_decay_steps: int = 250_000
    action_anchor_max_horizon: int = 0

    # Legacy aliases for older scripts/configs.
    action_anchor_coef: float = 1.0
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
    enable_online_calibration: bool = False
    calibration_budget_ratio: float = 0.02
    calibration_start_step: int = 100_000
    calibration_interval_steps: int = 5_000
    calibration_rollout_horizon: int = 64
    calibration_target_selector: str = "score_gap"  # high_score_low_evidence | score_gap | uncertainty | random_control
    calibration_loss_weight: float = 1.0
    calibration_failure_penalty: float = 1.0
    calibration_success_bonus: float = 1.0

    # Legacy aliases.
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
class DiagnosticsConfig:
    enable_e2e_diagnostics: bool = False
    diag_interval: int = 5_000
    diag_num_score_bins: int = 10
    diag_quantile_bins: bool = True
    diag_support_mode: str = "none"  # batch_l2 | batch_knn | none
    diag_knn_k: int = 5
    diag_support_violation_threshold: float = 1.0
    diag_probe_enable: bool = False
    diag_probe_interval: int = 5_000
    diag_probe_batch_size: int = 64
    diag_probe_horizon: int = 64
    diag_probe_top_score_fraction: float = 0.10
    diag_object_metrics_enable: bool = False
    diag_coverage_enable: bool = False
    diag_coverage_knn_k: int = 5
    diag_coverage_eval_goal_sample_size: int = 256
    diag_coverage_replay_goal_sample_size: int = 1024
    diag_topology_enable: bool = False
    diag_topology_candidate_count: int = 128
    diag_output_dir: str = ""
    diag_run_tag: str = ""


@dataclass
class TrainConfig:
    seed: int = 0
    method_name: str = "CRL"
    total_env_steps: int = 50_000
    start_training_steps: int = 2_000
    update_after: int = 1_000
    updates_per_step: int = 1
    update_schedule: str = "per_env_step"  # per_env_step | per_vector_step | jaxgcrl
    max_updates_per_step: int = 0
    batch_size: int = 256
    min_replay_size: int = 1_000
    replay_capacity: int = 1_000_000
    rollout_flush_interval: int = 0
    eval_interval: int = 5_000
    eval_episodes: int = 20
    log_interval: int = 1_000
    save_interval: int = 25_000
    output_dir: str = "runs/ecgcrl_point"
    csv_log: bool = True
    json_log: bool = True
    diagnostic_batch_size: int = 512
    diagnostic_probe_count: int = 8
    summary_last_n_evals: int = 5
    fast_mode: bool = False
    fast_unroll_length: int = 64
    fast_replay_sequence_length: int = 64
    fast_num_eval_envs: int = 64
    fast_steps_per_call: int = 10
    fast_calibration_buffer_size: int = 8192
    fast_calibration_batch_size: int = 64


@dataclass
class ExperimentConfig:
    env: EnvConfig = field(default_factory=EnvConfig)
    network: NetworkConfig = field(default_factory=NetworkConfig)
    optim: OptimConfig = field(default_factory=OptimConfig)
    algo: AlgorithmConfig = field(default_factory=AlgorithmConfig)
    calibration: CalibrationConfig = field(default_factory=CalibrationConfig)
    closure: ClosureConfig = field(default_factory=ClosureConfig)
    diagnostics: DiagnosticsConfig = field(default_factory=DiagnosticsConfig)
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


def sync_config_aliases(cfg: ExperimentConfig) -> ExperimentConfig:
    """Synchronize newer env config names with legacy runner fields."""
    if cfg.env.episode_length is not None:
        cfg.env.max_episode_steps = int(cfg.env.episode_length)
    else:
        cfg.env.episode_length = int(cfg.env.max_episode_steps)
    if cfg.env.success_threshold is not None:
        cfg.env.goal_threshold = float(cfg.env.success_threshold)
    if cfg.env.parallel_envs is None:
        cfg.env.parallel_envs = int(cfg.env.num_envs)
    if cfg.env.eval_episodes is not None:
        cfg.train.eval_episodes = int(cfg.env.eval_episodes)
    return cfg


def config_from_dict(values: Mapping[str, Any]) -> ExperimentConfig:
    cfg = ExperimentConfig()
    _update_dataclass(cfg, values)
    return sync_config_aliases(cfg)


def load_config(path: str | Path | None = None, overrides: Mapping[str, Any] | None = None) -> ExperimentConfig:
    cfg = ExperimentConfig()
    if path is not None:
        with open(path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        _update_dataclass(cfg, data)
    if overrides:
        _update_dataclass(cfg, overrides)
    return sync_config_aliases(cfg)


_LEGACY_SERIALIZATION_FIELDS: dict[type[Any], set[str]] = {
    CalibrationConfig: {"enabled", "start_step", "interval", "budget_fraction", "horizon"},
}


def dataclass_to_dict(obj: Any, *, drop_legacy_aliases: bool = False) -> Dict[str, Any]:
    if is_dataclass(obj):
        excluded = _LEGACY_SERIALIZATION_FIELDS.get(type(obj), set()) if drop_legacy_aliases else set()
        return {
            f.name: dataclass_to_dict(getattr(obj, f.name), drop_legacy_aliases=drop_legacy_aliases)
            for f in fields(obj)
            if f.name not in excluded
        }
    if isinstance(obj, tuple):
        return list(obj)
    return obj


def _prefer_alias(current: Any, current_default: Any, legacy: Any, legacy_default: Any) -> Any:
    if current == current_default and legacy != legacy_default:
        return legacy
    return current


def algo_effective_weak_negative_weight(cfg: AlgorithmConfig) -> float:
    return float(_prefer_alias(cfg.weak_negative_weight, 0.10, cfg.weak_neg_weight, 0.10))


def algo_effective_anchor_weight(cfg: AlgorithmConfig) -> float:
    return float(_prefer_alias(cfg.action_anchor_weight, 1.0, cfg.action_anchor_coef, 1.0))


def algo_effective_anchor_decay_steps(cfg: AlgorithmConfig) -> int:
    return int(_prefer_alias(cfg.action_anchor_decay_steps, 250_000, cfg.anchor_decay_steps, 250_000))


def algo_effective_score_gap_penalty(cfg: AlgorithmConfig) -> float:
    return float(_prefer_alias(cfg.score_gap_penalty_weight, 0.25, cfg.actor_evidence_guard_weight, 0.25))


def algo_effective_actor_score_flags(cfg: AlgorithmConfig) -> tuple[bool, bool]:
    if (
        cfg.policy_uses_evidence_score != False
        or cfg.policy_uses_policy_score != True
        or cfg.policy_score_weight != 1.0
        or cfg.evidence_score_weight != 1.0
    ):
        return bool(cfg.policy_uses_evidence_score), bool(cfg.policy_uses_policy_score)
    if cfg.actor_score == "evidence":
        return True, False
    if cfg.actor_score == "min_policy_evidence":
        return True, True
    return False, True


def calibration_enabled(cfg: CalibrationConfig) -> bool:
    return bool(_prefer_alias(cfg.enable_online_calibration, False, cfg.enabled, False))


def calibration_budget_ratio(cfg: CalibrationConfig) -> float:
    return float(_prefer_alias(cfg.calibration_budget_ratio, 0.02, cfg.budget_fraction, 0.02))


def calibration_start_step(cfg: CalibrationConfig) -> int:
    return int(_prefer_alias(cfg.calibration_start_step, 100_000, cfg.start_step, 100_000))


def calibration_interval_steps(cfg: CalibrationConfig) -> int:
    return int(_prefer_alias(cfg.calibration_interval_steps, 5_000, cfg.interval, 5_000))


def calibration_rollout_horizon(cfg: CalibrationConfig) -> int:
    return int(_prefer_alias(cfg.calibration_rollout_horizon, 64, cfg.horizon, 64))


def save_config(cfg: ExperimentConfig, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(dataclass_to_dict(cfg, drop_legacy_aliases=True), f, allow_unicode=True, sort_keys=False)
