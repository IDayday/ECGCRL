import importlib.util
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OURS_DIR = ROOT / "third_party" / "scaling_crl_ours"


def load_train_module():
    sys.path.insert(0, str(OURS_DIR))
    spec = importlib.util.spec_from_file_location("scaling_crl_ours_train_e3_flags", OURS_DIR / "train.py")
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_e3_anchor_off_uses_base_flatten_path_when_no_evidence_flags():
    train = load_train_module()
    args = train.Args(algo_method="ScaledCRL_E3_anchor")
    train.validate_algo_config(args)
    assert args.algo_enable_action_anchor is False
    assert train.needs_future_horizon(args) is False
