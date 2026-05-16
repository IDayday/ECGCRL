"""ECG-CRL agent."""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any, Dict, Optional

import jax
import jax.numpy as jnp
import numpy as np

from .config import AlgorithmConfig, ClosureConfig, NetworkConfig, OptimConfig
from .jax_utils import adam_init, adam_update, as_float_dict
from .losses import actor_loss, evidence_policy_critic_loss
from .networks import actor_apply, critic_score_dict, init_agent_params


def _policy_score_payload(actor_params, critic_params, obs, goal):
    actions = actor_apply(actor_params, obs, goal)
    out = critic_score_dict(critic_params, obs, actions, goal)
    out["actions"] = actions
    return out


class ECGCRLAgent:
    """Evidence-Calibrated Contrastive Goal-Conditioned RL agent.

    The class is deliberately framework-light: pure JAX params + a small Adam
    implementation. This makes it easy to transplant the losses into JaxGCRL's
    CRL agent once the mechanism is validated.
    """

    def __init__(
        self,
        obs_dim: int,
        goal_dim: int,
        action_dim: int,
        network_cfg: NetworkConfig,
        algo_cfg: AlgorithmConfig,
        optim_cfg: OptimConfig,
        closure_cfg: ClosureConfig | None = None,
        seed: int = 0,
    ) -> None:
        self.obs_dim = int(obs_dim)
        self.goal_dim = int(goal_dim)
        self.action_dim = int(action_dim)
        self.network_cfg = network_cfg
        self.algo_cfg = algo_cfg
        self.optim_cfg = optim_cfg
        self.closure_cfg = closure_cfg or ClosureConfig()
        self.key = jax.random.PRNGKey(seed)
        self.np_rng = np.random.default_rng(seed)
        self.key, init_key = jax.random.split(self.key)
        self.params = init_agent_params(
            init_key,
            obs_dim=obs_dim,
            goal_dim=goal_dim,
            action_dim=action_dim,
            hidden_dims=network_cfg.hidden_dims,
            twin_critics=network_cfg.twin_critics,
            actor_final_scale=network_cfg.actor_final_scale,
            critic_final_scale=network_cfg.critic_final_scale,
        )
        self.actor_opt = adam_init(self.params["actor"])
        self.critic_opt = adam_init(self.params["critic"])
        self.update_step = 0
        self._update_fn = self._make_update_fn()
        self._update_many_fn = self._make_update_many_fn()
        self._actor_apply_fn = jax.jit(actor_apply)
        self._critic_score_fn = jax.jit(critic_score_dict)
        self._policy_score_fn = jax.jit(_policy_score_payload)

    def _make_update_step_fn(self):
        algo_cfg = self.algo_cfg
        optim_cfg = self.optim_cfg
        closure_cfg = self.closure_cfg

        def update_step_fn(params, actor_opt, critic_opt, replay_batch, calibration_batch, closure_batch, update_step):
            def critic_objective(critic_params):
                return evidence_policy_critic_loss(
                    critic_params,
                    params["actor"],
                    replay_batch,
                    algo_cfg,
                    calibration_batch=calibration_batch,
                    closure_batch=closure_batch,
                    closure_cfg=closure_cfg,
                )

            (critic_value, critic_metrics), critic_grads = jax.value_and_grad(critic_objective, has_aux=True)(params["critic"])
            new_critic, new_critic_opt, critic_opt_metrics = adam_update(
                params["critic"],
                critic_grads,
                critic_opt,
                lr=optim_cfg.critic_lr,
                beta1=optim_cfg.beta1,
                beta2=optim_cfg.beta2,
                eps=optim_cfg.eps,
                grad_clip_norm=optim_cfg.grad_clip_norm,
            )

            def actor_objective(actor_params):
                return actor_loss(actor_params, new_critic, replay_batch, algo_cfg, step=update_step)

            (actor_value, actor_metrics), actor_grads = jax.value_and_grad(actor_objective, has_aux=True)(params["actor"])
            new_actor, new_actor_opt, actor_opt_metrics = adam_update(
                params["actor"],
                actor_grads,
                actor_opt,
                lr=optim_cfg.actor_lr,
                beta1=optim_cfg.beta1,
                beta2=optim_cfg.beta2,
                eps=optim_cfg.eps,
                grad_clip_norm=optim_cfg.grad_clip_norm,
            )

            new_params = {"actor": new_actor, "critic": new_critic}
            metrics = {}
            metrics.update(critic_metrics)
            metrics.update(actor_metrics)
            metrics["critic_grad_norm"] = critic_opt_metrics["grad_norm"]
            metrics["actor_grad_norm"] = actor_opt_metrics["grad_norm"]
            metrics["update_step"] = jnp.asarray(update_step)
            metrics["critic_value"] = critic_value
            metrics["actor_value"] = actor_value
            return new_params, new_actor_opt, new_critic_opt, metrics

        return update_step_fn

    def _make_update_fn(self):
        return jax.jit(self._make_update_step_fn())

    def _make_update_many_fn(self):
        update_step_fn = self._make_update_step_fn()

        def update_many_fn(params, actor_opt, critic_opt, replay_batches, calibration_batch, closure_batch, start_step):
            def body(carry, replay_batch):
                params, actor_opt, critic_opt, step = carry
                step = step + jnp.asarray(1, dtype=jnp.int32)
                params, actor_opt, critic_opt, metrics = update_step_fn(
                    params,
                    actor_opt,
                    critic_opt,
                    replay_batch,
                    calibration_batch,
                    closure_batch,
                    step,
                )
                return (params, actor_opt, critic_opt, step), metrics

            (params, actor_opt, critic_opt, step), metrics = jax.lax.scan(
                body,
                (params, actor_opt, critic_opt, jnp.asarray(start_step, dtype=jnp.int32)),
                replay_batches,
            )
            last_metrics = jax.tree_util.tree_map(lambda x: x[-1], metrics)
            return params, actor_opt, critic_opt, step, last_metrics

        return jax.jit(update_many_fn)

    def select_action(
        self,
        obs: np.ndarray,
        goal: np.ndarray,
        noise: float | None = None,
        deterministic: bool = False,
    ) -> np.ndarray:
        obs_j = jnp.asarray(obs, dtype=jnp.float32)[None, :]
        goal_j = jnp.asarray(goal, dtype=jnp.float32)[None, :]
        action = np.asarray(jax.device_get(self._actor_apply_fn(self.params["actor"], obs_j, goal_j)[0]), dtype=np.float32)
        if noise is None:
            noise = self.algo_cfg.eval_noise if deterministic else self.algo_cfg.exploration_noise
        if not deterministic and noise > 0:
            action = action + self.np_rng.normal(loc=0.0, scale=noise, size=action.shape).astype(np.float32)
        return np.clip(action, -1.0, 1.0).astype(np.float32)

    def select_actions(
        self,
        obs: np.ndarray,
        goal: np.ndarray,
        noise: float | None = None,
        deterministic: bool = False,
    ) -> np.ndarray:
        obs_j = jnp.asarray(obs, dtype=jnp.float32)
        goal_j = jnp.asarray(goal, dtype=jnp.float32)
        actions = np.asarray(jax.device_get(self._actor_apply_fn(self.params["actor"], obs_j, goal_j)), dtype=np.float32)
        if noise is None:
            noise = self.algo_cfg.eval_noise if deterministic else self.algo_cfg.exploration_noise
        if not deterministic and noise > 0:
            actions = actions + self.np_rng.normal(loc=0.0, scale=noise, size=actions.shape).astype(np.float32)
        return np.clip(actions, -1.0, 1.0).astype(np.float32)

    def update(
        self,
        replay_batch: Dict[str, Any],
        calibration_batch: Optional[Dict[str, Any]] = None,
        closure_batch: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, float]:
        self.update_step += 1
        self.params, self.actor_opt, self.critic_opt, metrics = self._update_fn(
            self.params,
            self.actor_opt,
            self.critic_opt,
            replay_batch,
            calibration_batch,
            closure_batch,
            jnp.asarray(self.update_step, dtype=jnp.int32),
        )
        return as_float_dict(metrics)

    def update_many(
        self,
        replay_batches: Dict[str, Any],
        calibration_batch: Optional[Dict[str, Any]] = None,
        closure_batch: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, float]:
        first = next(iter(replay_batches.values()))
        num_updates = int(np.asarray(first).shape[0])
        if num_updates <= 0:
            return {}
        if num_updates == 1:
            batch = {k: np.asarray(v)[0] for k, v in replay_batches.items()}
            return self.update(batch, calibration_batch=calibration_batch, closure_batch=closure_batch)
        self.params, self.actor_opt, self.critic_opt, new_step, metrics = self._update_many_fn(
            self.params,
            self.actor_opt,
            self.critic_opt,
            replay_batches,
            calibration_batch,
            closure_batch,
            jnp.asarray(self.update_step, dtype=jnp.int32),
        )
        self.update_step = int(jax.device_get(new_step))
        return as_float_dict(metrics)

    def scores(self, obs: np.ndarray, action: np.ndarray, goal: np.ndarray) -> Dict[str, np.ndarray]:
        obs_j = jnp.asarray(obs, dtype=jnp.float32)
        action_j = jnp.asarray(action, dtype=jnp.float32)
        goal_j = jnp.asarray(goal, dtype=jnp.float32)
        out = self._critic_score_fn(self.params["critic"], obs_j, action_j, goal_j)
        return {k: np.asarray(jax.device_get(v)) for k, v in out.items() if k.endswith("min") or k.endswith("mean") or k.endswith("std")}

    def score_current_policy(self, obs: np.ndarray, goal: np.ndarray) -> Dict[str, np.ndarray]:
        obs_j = jnp.asarray(obs, dtype=jnp.float32)
        goal_j = jnp.asarray(goal, dtype=jnp.float32)
        out = self._policy_score_fn(self.params["actor"], self.params["critic"], obs_j, goal_j)
        result = {k: np.asarray(jax.device_get(v)) for k, v in out.items() if k.endswith("min") or k.endswith("mean") or k.endswith("std")}
        result["actions"] = np.asarray(jax.device_get(out["actions"]))
        return result

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "params": jax.device_get(self.params),
            "actor_opt": jax.device_get(self.actor_opt),
            "critic_opt": jax.device_get(self.critic_opt),
            "update_step": self.update_step,
            "dims": {"obs_dim": self.obs_dim, "goal_dim": self.goal_dim, "action_dim": self.action_dim},
        }
        with open(path, "wb") as f:
            pickle.dump(payload, f)

    def load(self, path: str | Path) -> None:
        with open(path, "rb") as f:
            payload = pickle.load(f)
        self.params = payload["params"]
        self.actor_opt = payload.get("actor_opt", adam_init(self.params["actor"]))
        self.critic_opt = payload.get("critic_opt", adam_init(self.params["critic"]))
        self.update_step = int(payload.get("update_step", 0))
