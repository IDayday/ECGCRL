import importlib.util
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OURS_DIR = ROOT / "third_party" / "scaling_crl_ours"


def load_train_module():
    sys.path.insert(0, str(OURS_DIR))
    spec = importlib.util.spec_from_file_location("scaling_crl_ours_train_e1_flags", OURS_DIR / "train.py")
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_e1_flags_off_keeps_base_flatten_path():
    train = load_train_module()
    args = train.Args(algo_method="ScaledCRL_E1_evidence")
    train.validate_algo_config(args)
    flags = train.resolve_algo_flags(args)

    assert flags["enable_evidence_lower_bound"] is False
    assert flags["enable_weak_negatives"] is False
    assert train.needs_future_horizon(args) is False
