from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = ROOT / "third_party" / "scaling_crl_ours" / "configs" / "ours_scaled_crl"


def test_base_configs_exist_and_disable_ours_losses():
    required = ["base_d4.yaml", "base_d16.yaml", "base_d32.yaml"]
    for name in required:
        path = CONFIG_DIR / name
        assert path.exists()
        cfg = yaml.safe_load(path.read_text())
        assert cfg["method"] == "ScaledCRL_base"
        algo = cfg["algo"]
        assert algo["method"] == "ScaledCRL_base"
        assert algo["enable_evidence_lower_bound"] is False
        assert algo["enable_weak_negatives"] is False
        assert algo["use_policy_score_head"] is False
        assert algo["enable_action_anchor"] is False
        assert algo["enable_online_calibration"] is False
        assert algo["enable_high_score_failure_probe"] is False
        assert algo["enable_extra_diagnostics"] is True


def test_depth_configs_match_filename():
    for name, depth in [("base_d4.yaml", 4), ("base_d16.yaml", 16), ("base_d32.yaml", 32)]:
        cfg = yaml.safe_load((CONFIG_DIR / name).read_text())
        assert cfg["actor_depth"] == depth
        assert cfg["critic_depth"] == depth
