"""Pure-JAX networks for ECG-CRL.

The critic has two scalar heads:
  head 0: evidence reachability, i.e. replay data proves a path exists;
  head 1: policy reachability, i.e. current policy is expected to execute it.

Both heads are trained with contrastive binary losses: same-trajectory future
states are positive/lower-bound evidence, while cross-trajectory goals are weak
negative/unobserved examples.
"""

from __future__ import annotations

from typing import Any, Dict, Iterable, Sequence

import jax
import jax.numpy as jnp

from .jax_utils import sigmoid

Params = Dict[str, Any]


def glorot_uniform(key: jax.Array, shape: tuple[int, int], scale: float = 1.0) -> jnp.ndarray:
    fan_in, fan_out = shape
    limit = scale * jnp.sqrt(6.0 / (fan_in + fan_out))
    return jax.random.uniform(key, shape, minval=-limit, maxval=limit)


def init_mlp(
    key: jax.Array,
    input_dim: int,
    hidden_dims: Sequence[int],
    output_dim: int,
    final_scale: float = 1.0,
) -> Params:
    dims = [input_dim, *hidden_dims, output_dim]
    keys = jax.random.split(key, len(dims) - 1)
    layers = []
    for i, (din, dout) in enumerate(zip(dims[:-1], dims[1:])):
        scale = final_scale if i == len(dims) - 2 else 1.0
        w = glorot_uniform(keys[i], (din, dout), scale=scale)
        b = jnp.zeros((dout,))
        layers.append({"w": w, "b": b})
    return {"layers": layers}


def mlp_apply(params: Params, x: jnp.ndarray, activation: str = "relu") -> jnp.ndarray:
    h = x
    for i, layer in enumerate(params["layers"]):
        h = h @ layer["w"] + layer["b"]
        if i < len(params["layers"]) - 1:
            if activation == "tanh":
                h = jnp.tanh(h)
            elif activation == "gelu":
                h = jax.nn.gelu(h)
            else:
                h = jax.nn.relu(h)
    return h


def init_actor(
    key: jax.Array,
    obs_dim: int,
    goal_dim: int,
    action_dim: int,
    hidden_dims: Sequence[int] = (256, 256),
    final_scale: float = 0.01,
) -> Params:
    return init_mlp(key, obs_dim + goal_dim, hidden_dims, action_dim, final_scale=final_scale)


def actor_apply(params: Params, obs: jnp.ndarray, goal: jnp.ndarray) -> jnp.ndarray:
    if obs.ndim == 1:
        obs = obs[None, :]
    if goal.ndim == 1:
        goal = goal[None, :]
    x = jnp.concatenate([obs, goal], axis=-1)
    return jnp.tanh(mlp_apply(params, x))


def init_critic(
    key: jax.Array,
    obs_dim: int,
    goal_dim: int,
    action_dim: int,
    hidden_dims: Sequence[int] = (256, 256),
    final_scale: float = 0.01,
) -> Params:
    # Output dimension 2: evidence logit, policy logit.
    return init_mlp(key, obs_dim + action_dim + goal_dim, hidden_dims, 2, final_scale=final_scale)


def critic_apply(params: Params, obs: jnp.ndarray, action: jnp.ndarray, goal: jnp.ndarray) -> jnp.ndarray:
    if obs.ndim == 1:
        obs = obs[None, :]
    if action.ndim == 1:
        action = action[None, :]
    if goal.ndim == 1:
        goal = goal[None, :]
    x = jnp.concatenate([obs, action, goal], axis=-1)
    return mlp_apply(params, x)


def init_agent_params(
    key: jax.Array,
    obs_dim: int,
    goal_dim: int,
    action_dim: int,
    hidden_dims: Sequence[int] = (256, 256),
    twin_critics: bool = True,
    actor_final_scale: float = 0.01,
    critic_final_scale: float = 0.01,
) -> Params:
    n_critics = 2 if twin_critics else 1
    keys = jax.random.split(key, 1 + n_critics)
    actor = init_actor(keys[0], obs_dim, goal_dim, action_dim, hidden_dims, actor_final_scale)
    critics = [init_critic(keys[i + 1], obs_dim, goal_dim, action_dim, hidden_dims, critic_final_scale) for i in range(n_critics)]
    return {"actor": actor, "critic": {"critics": critics}}


def critic_ensemble_logits(critic_params: Params, obs: jnp.ndarray, action: jnp.ndarray, goal: jnp.ndarray) -> jnp.ndarray:
    logits = [critic_apply(c, obs, action, goal) for c in critic_params["critics"]]
    return jnp.stack(logits, axis=0)  # [num_critics, batch, 2]


def critic_score_dict(critic_params: Params, obs: jnp.ndarray, action: jnp.ndarray, goal: jnp.ndarray) -> dict[str, jnp.ndarray]:
    logits = critic_ensemble_logits(critic_params, obs, action, goal)
    scores = sigmoid(logits)
    evidence_logits = logits[..., 0]
    policy_logits = logits[..., 1]
    evidence_scores = scores[..., 0]
    policy_scores = scores[..., 1]
    return {
        "logits": logits,
        "scores": scores,
        "evidence_logits": evidence_logits,
        "policy_logits": policy_logits,
        "evidence_scores": evidence_scores,
        "policy_scores": policy_scores,
        "evidence_min": jnp.min(evidence_scores, axis=0),
        "policy_min": jnp.min(policy_scores, axis=0),
        "evidence_mean": jnp.mean(evidence_scores, axis=0),
        "policy_mean": jnp.mean(policy_scores, axis=0),
        "evidence_std": jnp.std(evidence_scores, axis=0),
        "policy_std": jnp.std(policy_scores, axis=0),
    }
