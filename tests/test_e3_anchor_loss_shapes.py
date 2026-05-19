import importlib.util
import sys
from pathlib import Path

import jax.numpy as jnp
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
OURS_DIR = ROOT / "third_party" / "scaling_crl_ours"


def load_train_module():
    sys.path.insert(0, str(OURS_DIR))
    spec = importlib.util.spec_from_file_location("scaling_crl_ours_train_e3_shapes", OURS_DIR / "train.py")
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_anchor_loss_is_scalar_and_finite():
    train = load_train_module()
    args = train.Args(
        algo_method="ScaledCRL_E3_anchor",
        algo_enable_evidence_lower_bound=True,
        algo_enable_weak_negatives=True,
        algo_use_policy_score_head=True,
        algo_actor_uses_policy_score=True,
        algo_actor_uses_evidence_score=False,
        algo_enable_action_anchor=True,
    )
    train.validate_algo_config(args)

    policy_action = jnp.array([[0.1, -0.2], [0.3, 0.4], [0.0, 0.2]], dtype=jnp.float32)
    replay_action = jnp.array([[0.0, -0.1], [0.2, 0.5], [0.1, 0.1]], dtype=jnp.float32)
    evidence_score = jnp.array([-0.5, -1.0, -2.0], dtype=jnp.float32)
    horizon = jnp.array([1.0, 4.0, 9.0], dtype=jnp.float32)

    loss, metrics = train.compute_action_anchor_loss(
        policy_action, replay_action, evidence_score, horizon, args
    )
    assert loss.shape == ()
    assert np.isfinite(np.asarray(loss))
    assert metrics["action_anchor_weight_mean"].shape == ()
    assert metrics["policy_action_l2_to_replay_action"] > 0
