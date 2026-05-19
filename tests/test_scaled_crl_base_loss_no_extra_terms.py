import importlib.util
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
OURS_DIR = ROOT / "third_party" / "scaling_crl_ours"


def load_train_module():
    sys.path.insert(0, str(OURS_DIR))
    spec = importlib.util.spec_from_file_location("scaling_crl_ours_train_loss", OURS_DIR / "train.py")
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_base_args_resolve_to_no_extra_terms():
    train = load_train_module()
    args = train.Args()
    flags = train.resolve_algo_flags(args)
    assert flags["method"] == "ScaledCRL_base"
    assert flags["enable_evidence_lower_bound"] is False
    assert flags["enable_weak_negatives"] is False
    assert flags["use_policy_score_head"] is False
    assert flags["enable_action_anchor"] is False
    assert flags["enable_online_calibration"] is False
    train.validate_algo_config(args)


def test_base_rejects_enabled_ours_loss_flags():
    train = load_train_module()
    args = train.Args(algo_enable_action_anchor=True)
    with pytest.raises(ValueError):
        train.validate_algo_config(args)


def test_supported_method_registry_contains_planned_methods():
    train = load_train_module()
    assert set(train.SUPPORTED_METHODS) == {
        "ScaledCRL_base",
        "ScaledCRL_E1_evidence",
        "ScaledCRL_E2_policy_score",
        "ScaledCRL_E3_anchor",
        "ScaledCRL_E4_calibration",
    }
