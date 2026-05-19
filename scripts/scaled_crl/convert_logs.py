#!/usr/bin/env python3
"""Convert Scaled CRL stdout logs to a unified CSV schema."""

from __future__ import annotations

import argparse
import ast
import csv
import math
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from common import METRIC_COLUMNS, SCHEMA, nan, read_csv_rows, read_simple_yaml, write_csv_rows


EPOCH_RE = re.compile(r"epoch (\d+) out of (\d+) complete\. metrics: (\{.*\})")
ARRAY_RE = re.compile(r"Array\(([^,\)]+), dtype=[^\)]+\)")

DIAGNOSTIC_METRIC_MAP = {
    "regular_env_steps": "training/regular_env_steps",
    "completed_env_steps": "training/completed_env_steps",
    "evidence_pos_score": "training/evidence_pos_score",
    "evidence_neg_score": "training/evidence_neg_score",
    "evidence_score_gap": "training/evidence_score_gap",
    "evidence_lower_bound_loss": "training/evidence_lower_bound_loss",
    "weak_negative_loss": "training/weak_negative_loss",
    "original_crl_loss": "training/original_crl_loss",
    "total_critic_loss": "training/total_critic_loss",
    "evidence_score": "training/evidence_score",
    "policy_score": "training/policy_score",
    "score_gap": "training/score_gap",
    "policy_score_gap": "training/policy_score_gap",
    "actor_evidence_score": "training/actor_evidence_score",
    "actor_policy_score": "training/actor_policy_score",
    "policy_score_loss": "training/policy_score_loss",
    "score_gap_penalty": "training/score_gap_penalty",
    "actor_loss": "training/actor_loss",
    "action_anchor_loss": "training/action_anchor_loss",
    "action_anchor_weight_mean": "training/action_anchor_weight_mean",
    "action_anchor_weight_max": "training/action_anchor_weight_max",
    "policy_action_l2_to_replay_action": "training/policy_action_l2_to_replay_action",
    "policy_action_l2_by_horizon": "training/policy_action_l2_by_horizon",
    "actor_loss_without_anchor": "training/actor_loss_without_anchor",
    "actor_loss_with_anchor": "training/actor_loss_with_anchor",
    "high_score_failure_rate": "training/high_score_failure_rate",
    "calibration_env_steps": "training/calibration_env_steps",
    "calibration_policy_loss": "training/calibration_policy_loss",
    "calibration_budget_ratio": "training/calibration_budget_ratio",
    "calibration_buffer_size": "training/calibration_buffer_size",
    "calibration_success_count": "training/calibration_success_count",
    "calibration_failure_count": "training/calibration_failure_count",
    "calibration_event_count": "training/calibration_event_count",
    "calibration_event_success_rate_mean": "training/calibration_event_success_rate_mean",
    "calibration_event_success_rate_max": "training/calibration_event_success_rate_max",
    "calibration_event_final_distance_mean": "training/calibration_event_final_distance_mean",
    "calibration_event_final_distance_min": "training/calibration_event_final_distance_min",
    "calibration_event_selected_score_gap_mean": "training/calibration_event_selected_score_gap_mean",
    "calibration_event_selected_evidence_score_mean": "training/calibration_event_selected_evidence_score_mean",
    "calibration_event_selected_policy_score_mean": "training/calibration_event_selected_policy_score_mean",
}


def parse_metrics_dict(text: str) -> Dict[str, float]:
    cleaned = ARRAY_RE.sub(r"\1", text)
    try:
        raw = ast.literal_eval(cleaned)
    except Exception:
        return {}
    out: Dict[str, float] = {}
    for key, value in raw.items():
        try:
            out[key] = float(value)
        except (TypeError, ValueError):
            pass
    return out


def auc(rows: List[Dict[str, object]], column: str, horizon: float) -> float:
    points: List[Tuple[float, float]] = []
    for row in rows:
        try:
            step = float(row["eval_step"])
            value = float(row[column])
        except (TypeError, ValueError):
            continue
        if math.isfinite(step) and math.isfinite(value):
            points.append((min(step / horizon, 1.0), value))
    if len(points) < 2:
        return nan()
    points.sort()
    area = 0.0
    for (x0, y0), (x1, y1) in zip(points, points[1:]):
        area += max(0.0, x1 - x0) * (y0 + y1) * 0.5
    return area


def load_run_context(results_dir: Path) -> Dict[Path, Dict[str, str]]:
    context: Dict[Path, Dict[str, str]] = {}
    for manifest in results_dir.rglob("run_manifest.csv"):
        for row in read_csv_rows(manifest):
            run_dir = Path(row.get("run_dir", ""))
            if not run_dir.is_absolute():
                run_dir = (manifest.parent / run_dir).resolve()
            context[run_dir] = row
    return context


def infer_method_from_path(path: Path) -> str:
    name = path.name.lower()
    if "upstream" in name:
        return "Upstream_ScaledCRL"
    if "e4" in name:
        return "ScaledCRL_E4_calibration"
    if "e3" in name:
        return "ScaledCRL_E3_anchor"
    if "e2" in name:
        return "ScaledCRL_E2_policy_score"
    if "e1" in name:
        return "ScaledCRL_E1_evidence"
    return "ScaledCRL_base" if "base" in name else "unknown"


def parse_run(run_dir: Path, manifest_row: Optional[Dict[str, str]] = None) -> List[Dict[str, object]]:
    stdout = run_dir / "stdout.log"
    if not stdout.exists():
        return []
    config_path = run_dir / "config.resolved.yaml"
    config = read_simple_yaml(config_path)
    manifest_row = manifest_row or {}
    if manifest_row.get("status") == "failed":
        return []
    method = config.get("method") or manifest_row.get("method") or infer_method_from_path(run_dir)
    env = config.get("env_id") or config.get("env") or manifest_row.get("env") or ""
    seed = config.get("seed") or manifest_row.get("seed") or ""
    total_env_steps = float(config.get("total_env_steps") or manifest_row.get("total_env_steps") or "nan")
    actor_depth = config.get("actor_depth") or manifest_row.get("actor_depth") or ""
    critic_depth = config.get("critic_depth") or manifest_row.get("critic_depth") or ""
    batch_size = config.get("batch_size") or ""
    num_envs = config.get("num_envs") or ""
    backend = config.get("backend") or ("mjx" if env.startswith("arm_") else "spring")
    git_hash = config.get("git_hash")
    if not git_hash and (run_dir / "git_hash.txt").exists():
        git_hash = (run_dir / "git_hash.txt").read_text(errors="replace").strip()
    rows: List[Dict[str, object]] = []
    for match in EPOCH_RE.finditer(stdout.read_text(errors="replace")):
        metrics = parse_metrics_dict(match.group(3))
        eval_step = metrics.get("training/envsteps", nan())
        time_at_goal = metrics.get("eval/episode_success", nan())
        # Upstream's episode_success is accumulated time at goal; success_any is rate.
        success_rate = metrics.get("eval/episode_success_any", nan())
        time_near_goal = metrics.get("eval/episode_success_easy", nan())
        wall_clock_time = metrics.get("training/walltime", 0.0) + metrics.get("eval/walltime", 0.0)
        row = {
                "env": env,
                "method": method,
                "seed": seed,
                "total_env_steps": int(total_env_steps) if math.isfinite(total_env_steps) else "NaN",
                "eval_step": eval_step,
                "success_rate": success_rate,
                "time_at_goal": time_at_goal,
                "time_near_goal": time_near_goal,
                "final_distance": nan(),
                "auc_success": nan(),
                "auc_time_at_goal": nan(),
                "wall_clock_time": wall_clock_time,
                "actor_depth": actor_depth,
                "critic_depth": critic_depth,
                "batch_size": batch_size,
                "num_envs": num_envs,
                "backend": backend,
                "config_path": str(config_path) if config_path.exists() else "",
                "git_hash": git_hash or "",
            }
        for out_key, metric_key in DIAGNOSTIC_METRIC_MAP.items():
            row[out_key] = metrics.get(metric_key, nan())
        rows.append(row)
    horizon = total_env_steps if math.isfinite(total_env_steps) and total_env_steps > 0 else max(
        [float(r["eval_step"]) for r in rows] or [1.0]
    )
    auc_success = auc(rows, "success_rate", horizon)
    auc_time = auc(rows, "time_at_goal", horizon)
    for row in rows:
        row["auc_success"] = auc_success
        row["auc_time_at_goal"] = auc_time
    return rows


def convert(results_dir: Path, output_dir: Optional[Path] = None) -> List[Dict[str, object]]:
    output_dir = output_dir or results_dir
    context = load_run_context(results_dir)
    run_dirs = sorted({p.parent for p in results_dir.rglob("stdout.log")})
    rows: List[Dict[str, object]] = []
    for run_dir in run_dirs:
        rows.extend(parse_run(run_dir, context.get(run_dir.resolve()) or context.get(run_dir)))
    write_csv_rows(output_dir / "metrics.csv", rows, SCHEMA)
    counts = []
    for metric in METRIC_COLUMNS:
        count = 0
        for row in rows:
            try:
                value = float(row.get(metric, "nan"))
            except (TypeError, ValueError):
                value = nan()
            count += int(math.isfinite(value))
        counts.append({"metric": metric, "num_non_nan": count})
    write_csv_rows(output_dir / "metric_num_non_nan.csv", counts, ["metric", "num_non_nan"])
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_dir", required=True)
    parser.add_argument("--output_dir")
    args = parser.parse_args()
    rows = convert(Path(args.results_dir), Path(args.output_dir) if args.output_dir else None)
    print(f"converted {len(rows)} rows")


if __name__ == "__main__":
    main()
