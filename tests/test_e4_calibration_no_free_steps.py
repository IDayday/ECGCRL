import importlib.util
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
OURS_DIR = ROOT / "third_party" / "scaling_crl_ours"


def load_train_module():
    sys.path.insert(0, str(OURS_DIR))
    spec = importlib.util.spec_from_file_location("scaling_crl_ours_train_e4_no_free", OURS_DIR / "train.py")
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_e4_rejects_uncounted_calibration_steps():
    train = load_train_module()
    args = train.Args(
        algo_method="ScaledCRL_E4_calibration",
        algo_use_policy_score_head=True,
        algo_actor_uses_policy_score=True,
        algo_enable_online_calibration=True,
        algo_calibration_count_steps_in_total=False,
    )
    with pytest.raises(ValueError):
        train.validate_algo_config(args)
