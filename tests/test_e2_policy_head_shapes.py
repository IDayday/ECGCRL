import importlib.util
import sys
from pathlib import Path

import jax
import jax.numpy as jnp


ROOT = Path(__file__).resolve().parents[1]
OURS_DIR = ROOT / "third_party" / "scaling_crl_ours"


def load_train_module():
    sys.path.insert(0, str(OURS_DIR))
    spec = importlib.util.spec_from_file_location("scaling_crl_ours_train_e2_shapes", OURS_DIR / "train.py")
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_policy_score_head_outputs_one_score_per_sample():
    train = load_train_module()
    batch = 11
    head = train.PolicyScoreHead(hidden_width=16)
    params = head.init(jax.random.PRNGKey(0), jnp.ones((batch, 64)), jnp.ones((batch, 64)))
    scores = head.apply(params, jnp.ones((batch, 64)), jnp.ones((batch, 64)))
    assert scores.shape == (batch,)


def test_policy_score_loss_is_scalar():
    train = load_train_module()
    args = train.Args(
        algo_method="ScaledCRL_E2_policy_score",
        algo_use_policy_score_head=True,
        algo_actor_uses_policy_score=True,
        algo_actor_uses_evidence_score=False,
    )
    train.validate_algo_config(args)
    policy_score = jnp.array([-1.0, -0.5, -2.0], dtype=jnp.float32)
    evidence_score = jnp.array([-0.8, -0.7, -1.5], dtype=jnp.float32)
    loss, penalty, metrics = train.compute_policy_score_auxiliary_loss(policy_score, evidence_score, args)
    assert loss.shape == ()
    assert penalty.shape == ()
    assert metrics["score_gap"].shape == ()
