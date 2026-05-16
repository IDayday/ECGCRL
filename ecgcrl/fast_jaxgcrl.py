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
from .envs.jaxgcrl_adapter import (
    _ENV_SPECS,
    _load_env_module,
    canonical_jaxgcrl_name,
    find_jaxgcrl_root,
)
from .jax_utils import adam_init, adam_update
from .losses import actor_loss, evidence_policy_critic_loss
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
    spec = importlib.util.spec_from_file_location("_ecgcrl_jaxgcrl_replay_buffer", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load JaxGCRL replay buffer from {path}")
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
        def raw_obs_from_pipeline(pipeline_state):
            return raw_cal_env._get_obs(pipeline_state)
    else:
        def raw_obs_from_pipeline(pipeline_state):
            zero_action = jnp.zeros((action_dim,), dtype=jnp.float32)
            return raw_cal_env._get_obs(pipeline_state, zero_action)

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
        q = _set_goal_in_q(targets["reset_q"], targets["goals"])
        qd = targets["reset_qd"]
        pipeline_state = pipeline_init_cal(q, qd)
        raw_obs = raw_obs_cal(pipeline_state)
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
        cal_batch = None
        if use_fast_calibration:
            cal_batch = _sample_calibration_buffer(cal_buffer, cal_sample_key, calibration_batch_size)
        replay_batches = {k: v for k, v in flat_batches.items() if k not in {"reset_q", "reset_qd"}}
        num_complete = (replay_batches["obs"].shape[0] // int(cfg.train.batch_size)) * int(cfg.train.batch_size)
        replay_batches = jax.tree_util.tree_map(lambda x: x[:num_complete], replay_batches)
        replay_batches = jax.tree_util.tree_map(
            lambda x: jnp.reshape(x, (-1, int(cfg.train.batch_size)) + x.shape[1:]),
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
        return training_state, env_state, buffer_state, cal_buffer, metrics

    @jax.jit
    def training_epoch(training_state, env_state, buffer_state, cal_buffer, epoch_key):
        def body(carry, unused):
            ts, es, bs, cb, key = carry
            key, step_key = jax.random.split(key)
            ts, es, bs, cb, metrics = training_step(ts, es, bs, cb, step_key)
            return (ts, es, bs, cb, key), metrics

        (training_state, env_state, buffer_state, cal_buffer, _), metrics = jax.lax.scan(
            body,
            (training_state, env_state, buffer_state, cal_buffer, epoch_key),
            (),
            length=steps_per_call,
        )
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
            training_state, env_state, buffer_state, cal_buffer, metrics = training_epoch(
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
        should_log = current_step >= next_log_step or should_eval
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
    return out_dir
