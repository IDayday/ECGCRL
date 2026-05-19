import importlib.util
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OURS_DIR = ROOT / "third_party" / "scaling_crl_ours"


def load_train_module():
    sys.path.insert(0, str(OURS_DIR))
    spec = importlib.util.spec_from_file_location("scaling_crl_ours_train_e4_budget", OURS_DIR / "train.py")
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_e4_regular_training_budget_reserves_calibration_steps():
    train = load_train_module()
    args = train.Args(
        algo_method="ScaledCRL_E4_calibration",
        algo_enable_evidence_lower_bound=True,
        algo_enable_weak_negatives=True,
        algo_use_policy_score_head=True,
        algo_actor_uses_policy_score=True,
        algo_actor_uses_evidence_score=False,
        algo_enable_action_anchor=True,
        algo_enable_online_calibration=True,
        total_env_steps=100000,
        num_epochs=4,
        num_envs=64,
        unroll_length=62,
        min_replay_size=1000,
    )
    args.env_steps_per_actor_step = args.num_envs * args.unroll_length
    args.num_prefill_env_steps = args.min_replay_size * args.num_envs
    steps_per_epoch, calibration_budget, effective_prefill = train.compute_training_steps_per_epoch(args)

    assert calibration_budget == 2000
    assert effective_prefill == 17 * 64 * 62
    regular_steps = steps_per_epoch * args.num_epochs * args.env_steps_per_actor_step
    assert effective_prefill + regular_steps + calibration_budget <= args.total_env_steps
