import importlib.util
import sys
from pathlib import Path

import jax.numpy as jnp
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
OURS_DIR = ROOT / "third_party" / "scaling_crl_ours"


def load_train_module():
    sys.path.insert(0, str(OURS_DIR))
    spec = importlib.util.spec_from_file_location("scaling_crl_ours_train_e2_actor", OURS_DIR / "train.py")
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_actor_score_switches_to_policy_head_when_configured():
    train = load_train_module()
    evidence_score = jnp.array([-3.0, -4.0], dtype=jnp.float32)
    policy_score = jnp.array([-0.5, -0.25], dtype=jnp.float32)

    base_args = train.Args(algo_method="ScaledCRL_E2_policy_score")
    np.testing.assert_allclose(
        np.asarray(train.select_actor_score(evidence_score, policy_score, base_args)),
        np.asarray(evidence_score),
    )

    policy_args = train.Args(
        algo_method="ScaledCRL_E2_policy_score",
        algo_use_policy_score_head=True,
        algo_actor_uses_policy_score=True,
        algo_actor_uses_evidence_score=False,
    )
    train.validate_algo_config(policy_args)
    np.testing.assert_allclose(
        np.asarray(train.select_actor_score(evidence_score, policy_score, policy_args)),
        np.asarray(policy_score),
    )
