import importlib.util
import sys
from pathlib import Path

import jax.numpy as jnp


ROOT = Path(__file__).resolve().parents[1]
OURS_DIR = ROOT / "third_party" / "scaling_crl_ours"


def load_train_module():
    sys.path.insert(0, str(OURS_DIR))
    spec = importlib.util.spec_from_file_location("scaling_crl_ours_train_e3_mask", OURS_DIR / "train.py")
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_anchor_weight_masks_horizons_beyond_configured_future_window():
    train = load_train_module()
    args = train.Args(
        algo_method="ScaledCRL_E3_anchor",
        algo_enable_evidence_lower_bound=True,
        algo_enable_weak_negatives=True,
        algo_use_policy_score_head=True,
        algo_actor_uses_policy_score=True,
        algo_actor_uses_evidence_score=False,
        algo_enable_action_anchor=True,
        algo_action_anchor_mode="constant",
        algo_action_anchor_max_horizon=5,
    )
    train.validate_algo_config(args)

    evidence_score = jnp.array([-1.0, -1.0, -1.0], dtype=jnp.float32)
    horizon = jnp.array([1.0, 5.0, 6.0], dtype=jnp.float32)
    weights = train.anchor_weights(args, evidence_score, horizon)
    assert weights[0] == 1.0
    assert weights[1] == 1.0
    assert weights[2] == 0.0
