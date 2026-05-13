"""Small JAX utilities used instead of Optax/Flax.

Keeping the optimizer in this file makes the package easy to run on machines
where only jax/jaxlib are installed. Replace this module with optax if desired.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Tuple

import jax
import jax.numpy as jnp

PyTree = Any


@jax.tree_util.register_pytree_node_class
@dataclass
class AdamState:
    count: Any
    mu: PyTree
    nu: PyTree

    def tree_flatten(self):
        return (self.count, self.mu, self.nu), None

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        count, mu, nu = children
        return cls(count=count, mu=mu, nu=nu)


def tree_zeros_like(tree: PyTree) -> PyTree:
    return jax.tree_util.tree_map(jnp.zeros_like, tree)


def adam_init(params: PyTree) -> AdamState:
    return AdamState(count=jnp.asarray(0, dtype=jnp.int32), mu=tree_zeros_like(params), nu=tree_zeros_like(params))


def tree_l2_norm(tree: PyTree) -> jnp.ndarray:
    leaves = jax.tree_util.tree_leaves(tree)
    if not leaves:
        return jnp.array(0.0)
    return jnp.sqrt(sum([jnp.sum(jnp.square(x)) for x in leaves]))


def clip_by_global_norm(grads: PyTree, max_norm: float | None) -> Tuple[PyTree, jnp.ndarray]:
    norm = tree_l2_norm(grads)
    if max_norm is None or max_norm <= 0:
        return grads, norm
    scale = jnp.minimum(1.0, max_norm / (norm + 1e-6))
    return jax.tree_util.tree_map(lambda g: g * scale, grads), norm


def adam_update(
    params: PyTree,
    grads: PyTree,
    state: AdamState,
    lr: float,
    beta1: float = 0.9,
    beta2: float = 0.999,
    eps: float = 1e-8,
    grad_clip_norm: float | None = None,
) -> tuple[PyTree, AdamState, dict[str, float]]:
    grads, grad_norm = clip_by_global_norm(grads, grad_clip_norm)
    count = state.count + 1
    mu = jax.tree_util.tree_map(lambda m, g: beta1 * m + (1.0 - beta1) * g, state.mu, grads)
    nu = jax.tree_util.tree_map(lambda v, g: beta2 * v + (1.0 - beta2) * jnp.square(g), state.nu, grads)
    mu_hat = jax.tree_util.tree_map(lambda m: m / (1.0 - beta1 ** count), mu)
    nu_hat = jax.tree_util.tree_map(lambda v: v / (1.0 - beta2 ** count), nu)
    new_params = jax.tree_util.tree_map(lambda p, m, v: p - lr * m / (jnp.sqrt(v) + eps), params, mu_hat, nu_hat)
    metrics = {"grad_norm": grad_norm}
    return new_params, AdamState(count=count, mu=mu, nu=nu), metrics


def sigmoid(x: jnp.ndarray) -> jnp.ndarray:
    return jax.nn.sigmoid(x)


def bce_with_logits(logits: jnp.ndarray, labels: jnp.ndarray) -> jnp.ndarray:
    labels = labels.astype(logits.dtype)
    return jnp.maximum(logits, 0.0) - logits * labels + jnp.log1p(jnp.exp(-jnp.abs(logits)))


def mse(x: jnp.ndarray, y: jnp.ndarray) -> jnp.ndarray:
    return jnp.square(x - y)


def as_float_dict(metrics: dict[str, Any]) -> dict[str, float]:
    out: dict[str, float] = {}
    for k, v in metrics.items():
        try:
            out[k] = float(jax.device_get(v))
        except Exception:
            pass
    return out
