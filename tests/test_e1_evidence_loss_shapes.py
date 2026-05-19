import importlib.util
import sys
from pathlib import Path

import jax.numpy as jnp
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
OURS_DIR = ROOT / "third_party" / "scaling_crl_ours"


def load_train_module():
    sys.path.insert(0, str(OURS_DIR))
    spec = importlib.util.spec_from_file_location("scaling_crl_ours_train_e1", OURS_DIR / "train.py")
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_evidence_auxiliary_losses_are_scalar_and_finite():
    train = load_train_module()
    args = train.Args(
        algo_method="ScaledCRL_E1_evidence",
        algo_enable_evidence_lower_bound=True,
        algo_enable_weak_negatives=True,
        algo_future_positive_weighting="gamma_h",
        algo_evidence_margin=-1.0,
    )
    train.validate_algo_config(args)

    logits = jnp.array(
        [
            [-0.4, -2.0, -2.5, -1.8],
            [-2.1, -0.7, -1.9, -2.4],
            [-2.2, -1.8, -0.6, -2.0],
            [-1.9, -2.3, -2.1, -0.5],
        ],
        dtype=jnp.float32,
    )
    horizon = jnp.array([1.0, 2.0, 3.0, 4.0], dtype=jnp.float32)

    lower_bound_loss, weak_negative_loss, metrics = train.compute_evidence_auxiliary_losses(
        logits, horizon, args
    )

    assert lower_bound_loss.shape == ()
    assert weak_negative_loss.shape == ()
    assert np.isfinite(np.asarray(lower_bound_loss))
    assert np.isfinite(np.asarray(weak_negative_loss))
    assert metrics["evidence_score_gap"].shape == ()
    assert metrics["evidence_pos_score"] > metrics["evidence_neg_score"]
