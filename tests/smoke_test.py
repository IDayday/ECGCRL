from __future__ import annotations

import csv
import importlib.util
from pathlib import Path

import numpy as np

from ecgcrl.agent import ECGCRLAgent
from ecgcrl.config import (
    AlgorithmConfig,
    ClosureConfig,
    NetworkConfig,
    OptimConfig,
    dataclass_to_dict,
    load_config,
)
from ecgcrl.envs import make_env
from ecgcrl.replay_buffer import EpisodeBuilder, TrajectoryReplayBuffer
from ecgcrl.train import train


def _load_aggregate():
    module_path = Path(__file__).resolve().parents[1] / "scripts" / "aggregate_results.py"
    spec = importlib.util.spec_from_file_location("aggregate_results", module_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.aggregate


def test_one_update_smoke():
    cfg = load_config("configs/base_point.yaml")
    env = make_env(cfg.env, seed=0)
    agent = ECGCRLAgent(
        obs_dim=env.obs_dim,
        goal_dim=env.goal_dim,
        action_dim=env.action_dim,
        network_cfg=NetworkConfig(hidden_dims=(16, 16)),
        algo_cfg=AlgorithmConfig(),
        optim_cfg=OptimConfig(),
        closure_cfg=ClosureConfig(),
        seed=0,
    )
    replay = TrajectoryReplayBuffer(capacity=1000, goal_dim=env.goal_dim, seed=0)
    rng = np.random.default_rng(0)
    for _ in range(20):
        obs, goal = env.reset()
        ep = EpisodeBuilder()
        done = False
        while not done:
            action = env.action_space.sample(rng)
            next_obs, _, done, info = env.step(action)
            ep.add(obs, action, next_obs, goal, done, bool(info["success"]))
            obs = next_obs
        replay.add_episode(ep.build())
    batch = replay.sample(32)
    metrics = agent.update(batch)
    assert "critic_loss" in metrics
    assert "actor_loss" in metrics
    assert np.isfinite(metrics["critic_loss"])
    assert np.isfinite(metrics["actor_loss"])


def test_train_logs_requested_metrics(tmp_path: Path):
    cfg = load_config("configs/base_point.yaml")
    cfg.diagnostics.enable_e2e_diagnostics = True
    cfg.diagnostics.diag_interval = 32
    cfg.diagnostics.diag_num_score_bins = 5
    cfg.diagnostics.diag_support_mode = "batch_l2"
    cfg.diagnostics.diag_probe_enable = True
    cfg.diagnostics.diag_probe_interval = 64
    cfg.diagnostics.diag_probe_batch_size = 8
    cfg.diagnostics.diag_probe_horizon = 16
    cfg.diagnostics.diag_output_dir = str(tmp_path / "train_logs_diag")
    cfg.network.hidden_dims = (16, 16)
    cfg.train.total_env_steps = 256
    cfg.train.start_training_steps = 16
    cfg.train.update_after = 16
    cfg.train.min_replay_size = 16
    cfg.train.batch_size = 16
    cfg.train.eval_interval = 64
    cfg.train.log_interval = 32
    cfg.train.eval_episodes = 4
    cfg.train.diagnostic_batch_size = 16
    cfg.train.diagnostic_probe_count = 2
    cfg.train.output_dir = str(tmp_path / "train_logs")
    train(cfg, config_path="configs/base_point.yaml")

    metrics_path = tmp_path / "train_logs" / "metrics.csv"
    summary_path = tmp_path / "train_logs" / "summary.csv"
    jsonl_path = tmp_path / "train_logs" / "metrics.jsonl"
    assert metrics_path.exists()
    assert summary_path.exists()
    assert jsonl_path.exists()
    assert (tmp_path / "train_logs_diag" / "score_bins.csv").exists()
    assert (tmp_path / "train_logs_diag" / "probe_results.csv").exists()

    with open(metrics_path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert rows
    last = rows[-1]
    for key in [
        "diag/replay_action_score",
        "diag/policy_action_score",
        "diag/score_gap",
        "diag/policy_action_l2_to_replay_action",
        "diag/high_score_failure_rate",
        "eval/time_near_goal",
        "method_name",
        "config_hash",
    ]:
        assert key in last
        assert last[key] != ""
        if key not in {"method_name", "config_hash"}:
            assert np.isfinite(float(last[key]))


def test_train_diagnostics_disabled_keeps_diag_artifacts_off(tmp_path: Path):
    cfg = load_config("configs/base_point.yaml")
    cfg.network.hidden_dims = (16, 16)
    cfg.train.total_env_steps = 96
    cfg.train.start_training_steps = 16
    cfg.train.update_after = 16
    cfg.train.min_replay_size = 16
    cfg.train.batch_size = 16
    cfg.train.eval_interval = 48
    cfg.train.log_interval = 32
    cfg.train.eval_episodes = 2
    cfg.train.output_dir = str(tmp_path / "diag_disabled")
    train(cfg, config_path="configs/base_point.yaml")

    metrics_path = tmp_path / "diag_disabled" / "metrics.csv"
    with open(metrics_path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert rows
    last = rows[-1]
    assert "eval/success_rate" in last
    assert "diag/score_action_gap" not in last
    assert not (tmp_path / "diag_disabled" / "diagnostics").exists()


def test_calibration_budget_counts_toward_total_env_steps(tmp_path: Path):
    cfg = load_config("configs/base_point.yaml")
    cfg.network.hidden_dims = (16, 16)
    cfg.train.total_env_steps = 320
    cfg.train.start_training_steps = 16
    cfg.train.update_after = 16
    cfg.train.min_replay_size = 16
    cfg.train.batch_size = 16
    cfg.train.eval_interval = 64
    cfg.train.log_interval = 32
    cfg.train.eval_episodes = 4
    cfg.train.diagnostic_batch_size = 16
    cfg.train.diagnostic_probe_count = 2
    cfg.train.output_dir = str(tmp_path / "calibration_budget")
    cfg.calibration.enable_online_calibration = True
    cfg.calibration.calibration_start_step = 64
    cfg.calibration.calibration_interval_steps = 64
    cfg.calibration.calibration_budget_ratio = 0.10
    cfg.calibration.calibration_rollout_horizon = 8
    cfg.calibration.calibration_loss_weight = 0.5
    cfg.calibration.probes_per_interval = 2
    train(cfg, config_path="configs/base_point.yaml")

    summary_path = tmp_path / "calibration_budget" / "summary.csv"
    with open(summary_path, newline="", encoding="utf-8") as f:
        summary = list(csv.DictReader(f))[-1]
    assert int(float(summary["completed_env_steps"])) == cfg.train.total_env_steps
    assert float(summary["calibration_env_steps"]) > 0.0
    assert float(summary["online_env_steps"]) < cfg.train.total_env_steps
    assert "calibration/probes" in summary
    assert "summary/auc_success_rate" in summary


def test_stage1_and_stage2_resolved_algos_are_distinct():
    stage1 = load_config("configs/stage1_evidence_semantics.yaml")
    stage2 = load_config("configs/stage2_policy_split_anchor.yaml")
    stage1_algo = dataclass_to_dict(stage1, drop_legacy_aliases=True)["algo"]
    stage2_algo = dataclass_to_dict(stage2, drop_legacy_aliases=True)["algo"]
    assert stage1_algo != stage2_algo
    assert stage1_algo["use_policy_score_head"] is False
    assert stage2_algo["use_policy_score_head"] is True
    assert stage1_algo["action_anchor_mode"] == "none"
    assert stage2_algo["action_anchor_mode"] == "none"


def test_aggregate_results_outputs_grouped_csv(tmp_path: Path):
    aggregate = _load_aggregate()
    root = tmp_path / "runs"
    values = {0: "0.8", 1: ""}
    for seed in (0, 1):
        run_dir = root / f"seed_{seed}"
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "metrics.csv").write_text("env_step\n1\n", encoding="utf-8")
        with open(run_dir / "summary.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=[
                    "env_name",
                    "method_name",
                    "seed",
                    "summary/final_success_rate_last_n",
                    "summary/auc_success_rate",
                    "summary/final_time_near_goal_last_n",
                    "summary/final_high_score_failure_rate_last_n",
                    "wall_clock_sec",
                    "calibration_env_steps",
                    "summary/calibration_budget_consumed_ratio",
                ],
            )
            writer.writeheader()
            writer.writerow(
                {
                    "env_name": "point_reach",
                    "method_name": "CRL_default",
                    "seed": str(seed),
                    "summary/final_success_rate_last_n": "1.0",
                    "summary/auc_success_rate": values[seed],
                    "summary/final_time_near_goal_last_n": "0.5",
                    "summary/final_high_score_failure_rate_last_n": "0.1",
                    "wall_clock_sec": "12.0",
                    "calibration_env_steps": "0",
                    "summary/calibration_budget_consumed_ratio": "0.0",
                }
            )
    run_count, grouped_count = aggregate(root, root / "experiment_results.csv", root / "grouped_results.csv")
    assert run_count == 2
    assert grouped_count == 1
    assert (root / "experiment_results.csv").exists()
    assert (root / "grouped_results.csv").exists()
    with open(root / "grouped_results.csv", newline="", encoding="utf-8") as f:
        grouped_rows = list(csv.DictReader(f))
    assert grouped_rows[0]["summary/auc_success_rate/num_non_nan"] == "1"
