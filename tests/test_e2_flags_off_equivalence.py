import importlib.util
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OURS_DIR = ROOT / "third_party" / "scaling_crl_ours"


def load_train_module():
    sys.path.insert(0, str(OURS_DIR))
    spec = importlib.util.spec_from_file_location("scaling_crl_ours_train_e2_flags", OURS_DIR / "train.py")
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_e2_flags_off_does_not_require_policy_head_or_horizon():
    train = load_train_module()
    args = train.Args(algo_method="ScaledCRL_E2_policy_score")
    train.validate_algo_config(args)
    assert args.algo_use_policy_score_head is False
    assert args.algo_actor_uses_policy_score is False
    assert train.needs_future_horizon(args) is False
