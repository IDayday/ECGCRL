import importlib.util
import sys
from pathlib import Path

import jax.numpy as jnp


ROOT = Path(__file__).resolve().parents[1]
OURS_DIR = ROOT / "third_party" / "scaling_crl_ours"


def load_train_module():
    sys.path.insert(0, str(OURS_DIR))
    spec = importlib.util.spec_from_file_location("scaling_crl_ours_train_e4_metrics", OURS_DIR / "train.py")
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_calibration_policy_loss_is_masked_scalar():
    train = load_train_module()
    args = train.Args(
        algo_method="ScaledCRL_E4_calibration",
        algo_use_policy_score_head=True,
        algo_actor_uses_policy_score=True,
        algo_enable_online_calibration=True,
    )
    train.validate_algo_config(args)
    policy_score = jnp.array([-0.5, -0.25, -1.0], dtype=jnp.float32)
    evidence_score = jnp.array([-0.75, -0.5, -0.8], dtype=jnp.float32)
    success = jnp.array([1.0, 0.0, 1.0], dtype=jnp.float32)
    mask = jnp.array([1.0, 1.0, 0.0], dtype=jnp.float32)
    loss, metrics = train.compute_calibration_policy_loss(
        policy_score, evidence_score, success, mask, args
    )
    assert loss.shape == ()
    assert metrics["calibration_buffer_size"] == 2.0
