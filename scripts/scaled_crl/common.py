#!/usr/bin/env python3
"""Shared utilities for Scaled CRL experiment tooling."""

from __future__ import annotations

import csv
import math
import os
import re
import subprocess
import time
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence


SCHEMA = [
    "env",
    "method",
    "seed",
    "total_env_steps",
    "eval_step",
    "success_rate",
    "time_at_goal",
    "time_near_goal",
    "final_distance",
    "auc_success",
    "auc_time_at_goal",
    "wall_clock_time",
    "actor_depth",
    "critic_depth",
    "batch_size",
    "num_envs",
    "backend",
    "config_path",
    "git_hash",
    "regular_env_steps",
    "completed_env_steps",
    "evidence_pos_score",
    "evidence_neg_score",
    "evidence_score_gap",
    "evidence_lower_bound_loss",
    "weak_negative_loss",
    "original_crl_loss",
    "total_critic_loss",
    "evidence_score",
    "policy_score",
    "score_gap",
    "policy_score_gap",
    "actor_evidence_score",
    "actor_policy_score",
    "policy_score_loss",
    "score_gap_penalty",
    "actor_loss",
    "action_anchor_loss",
    "action_anchor_weight_mean",
    "action_anchor_weight_max",
    "policy_action_l2_to_replay_action",
    "policy_action_l2_by_horizon",
    "actor_loss_without_anchor",
    "actor_loss_with_anchor",
    "high_score_failure_rate",
    "calibration_env_steps",
    "calibration_policy_loss",
    "calibration_budget_ratio",
    "calibration_buffer_size",
    "calibration_success_count",
    "calibration_failure_count",
    "calibration_event_count",
    "calibration_event_success_rate_mean",
    "calibration_event_success_rate_max",
    "calibration_event_final_distance_mean",
    "calibration_event_final_distance_min",
    "calibration_event_selected_score_gap_mean",
    "calibration_event_selected_evidence_score_mean",
    "calibration_event_selected_policy_score_mean",
]

METRIC_COLUMNS = [
    "success_rate",
    "time_at_goal",
    "time_near_goal",
    "final_distance",
    "auc_success",
    "auc_time_at_goal",
    "wall_clock_time",
    "regular_env_steps",
    "completed_env_steps",
    "evidence_pos_score",
    "evidence_neg_score",
    "evidence_score_gap",
    "evidence_lower_bound_loss",
    "weak_negative_loss",
    "original_crl_loss",
    "total_critic_loss",
    "evidence_score",
    "policy_score",
    "score_gap",
    "policy_score_gap",
    "actor_evidence_score",
    "actor_policy_score",
    "policy_score_loss",
    "score_gap_penalty",
    "actor_loss",
    "action_anchor_loss",
    "action_anchor_weight_mean",
    "action_anchor_weight_max",
    "policy_action_l2_to_replay_action",
    "policy_action_l2_by_horizon",
    "actor_loss_without_anchor",
    "actor_loss_with_anchor",
    "high_score_failure_rate",
    "calibration_env_steps",
    "calibration_policy_loss",
    "calibration_budget_ratio",
    "calibration_buffer_size",
    "calibration_success_count",
    "calibration_failure_count",
    "calibration_event_count",
    "calibration_event_success_rate_mean",
    "calibration_event_success_rate_max",
    "calibration_event_final_distance_mean",
    "calibration_event_final_distance_min",
    "calibration_event_selected_score_gap_mean",
    "calibration_event_selected_evidence_score_mean",
    "calibration_event_selected_policy_score_mean",
]


def repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def nan() -> float:
    return float("nan")


def is_number(value: object) -> bool:
    try:
        x = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return False
    return math.isfinite(x)


def read_simple_yaml(path: Path) -> Dict[str, str]:
    data: Dict[str, str] = {}
    if not path.exists():
        return data
    for raw in path.read_text(errors="replace").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or ":" not in line:
            continue
        key, value = line.split(":", 1)
        value = value.strip().strip("'\"")
        data[key.strip()] = value
    return data


def read_csv_rows(path: Path) -> List[Dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def write_csv_rows(path: Path, rows: Sequence[Dict[str, object]], fieldnames: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            out = {}
            for name in fieldnames:
                value = row.get(name, "")
                if isinstance(value, float) and math.isnan(value):
                    out[name] = "NaN"
                else:
                    out[name] = value
            writer.writerow(out)


def update_manifest_status(
    manifest_path: Path,
    run_id: str,
    status: str,
    end_time: Optional[str] = None,
    exit_code: Optional[object] = None,
    start_time: Optional[str] = None,
) -> None:
    rows = read_csv_rows(manifest_path)
    if not rows:
        return
    for row in rows:
        if row.get("run_id") == run_id:
            row["status"] = status
            if start_time is not None:
                row["start_time"] = start_time
            if end_time is not None:
                row["end_time"] = end_time
            if exit_code is not None:
                row["exit_code"] = str(exit_code)
    write_csv_rows(manifest_path, rows, rows[0].keys())


def utcish_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


def git_hash(path: Path) -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", str(path), "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        return ""


def latest_mtime(paths: Iterable[Path]) -> float:
    mtimes = [p.stat().st_mtime for p in paths if p.exists()]
    return max(mtimes) if mtimes else 0.0


def command_contains_nan(text: str) -> bool:
    return bool(re.search(r"Array\(nan|\bnan\b|\binf\b|Array\(inf", text, flags=re.IGNORECASE))


def pid_running(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


def read_pid(run_dir: Path) -> Optional[int]:
    pid_path = run_dir / "pid.txt"
    if not pid_path.exists():
        return None
    try:
        return int(pid_path.read_text().strip())
    except ValueError:
        return None


def tail(path: Path, n: int = 100) -> str:
    if not path.exists():
        return ""
    lines = path.read_text(errors="replace").splitlines()
    return "\n".join(lines[-n:])
