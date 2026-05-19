import importlib.util
import sys
from pathlib import Path

import jax
import jax.numpy as jnp


ROOT = Path(__file__).resolve().parents[1]
OURS_DIR = ROOT / "third_party" / "scaling_crl_ours"


def load_train_module():
    sys.path.insert(0, str(OURS_DIR))
    spec = importlib.util.spec_from_file_location("scaling_crl_ours_train", OURS_DIR / "train.py")
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_base_actor_and_critic_forward_shapes():
    train = load_train_module()
    key = jax.random.PRNGKey(0)
    actor_key, sa_key, g_key = jax.random.split(key, 3)
    batch = 7
    obs_size = 20
    state_dim = 17
    goal_dim = 3
    action_dim = 5

    actor = train.Actor(action_size=action_dim, network_width=32, network_depth=4)
    actor_params = actor.init(actor_key, jnp.ones((batch, obs_size)))
    mean, log_std = actor.apply(actor_params, jnp.ones((batch, obs_size)))
    assert mean.shape == (batch, action_dim)
    assert log_std.shape == (batch, action_dim)

    sa_encoder = train.SA_encoder(network_width=32, network_depth=4)
    sa_params = sa_encoder.init(sa_key, jnp.ones((batch, state_dim)), jnp.ones((batch, action_dim)))
    sa_repr = sa_encoder.apply(sa_params, jnp.ones((batch, state_dim)), jnp.ones((batch, action_dim)))
    assert sa_repr.shape == (batch, 64)

    g_encoder = train.G_encoder(network_width=32, network_depth=4)
    g_params = g_encoder.init(g_key, jnp.ones((batch, goal_dim)))
    g_repr = g_encoder.apply(g_params, jnp.ones((batch, goal_dim)))
    assert g_repr.shape == (batch, 64)
