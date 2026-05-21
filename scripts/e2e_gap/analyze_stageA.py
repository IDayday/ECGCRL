#!/usr/bin/env python
from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable


EXPECTED_DIAG_FILES = [
    "score_bins.csv",
    "probe_results.csv",
    "diagnostics_ece.json",
]
EXPECTED_STAGEA_ENVS = ["arm_push_easy", "ant_big_maze"]


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with open(path, "r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}


def root_cause_from_text(text: str) -> str:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        return ""
    for needle in [
        "ValueError: Unknown or unavailable environment",
        "JaxGCRL source checkout not found",
        "jaxgcrl unavailable",
        "semantic goal-conditioned adapter",
        "ModuleNotFoundError",
        "ImportError",
    ]:
        for line in lines:
            if needle in line:
                return line[:1200]
    return lines[-1][:1200]


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames or ["empty"])
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fieldnames})


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def to_float(value: Any) -> float:
    if value in (None, ""):
        return float("nan")
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def to_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes"}


def finite(values: Iterable[Any]) -> list[float]:
    return [x for x in (to_float(v) for v in values) if math.isfinite(x)]


def mean(values: Iterable[Any]) -> float:
    xs = finite(values)
    return sum(xs) / len(xs) if xs else float("nan")


def latest_csv_row(path: Path) -> dict[str, str]:
    rows = read_csv(path)
    return rows[-1] if rows else {}


def run_classification(steps: float) -> str:
    if not math.isfinite(steps) or steps < 100_000:
        return "DEBUG_ONLY"
    if steps < 1_000_000:
        return "STAGE_A_100K_OR_SMOKE"
    return "STAGE_A_1M"


def artifact_group(steps: float, failed: bool = False) -> str:
    if failed:
        return "failed_runs"
    if not math.isfinite(steps):
        return "empty_artifacts"
    if steps < 100_000:
        return "excluded_debug_runs"
    return "included_stageA_runs"


def find_diag_dir(run_dir: Path, row: dict[str, str]) -> Path | None:
    candidates = []
    explicit = row.get("diagnostics_output_dir") or row.get("diag_output_dir")
    if explicit:
        candidates.append(Path(explicit))
    candidates.extend(
        [
            run_dir / "diagnostics",
            run_dir.parent / "diagnostics",
            run_dir.parent.parent / "diagnostics",
        ]
    )
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def collect_runs(root: Path) -> list[dict[str, Any]]:
    runs = []
    for summary_path in sorted(root.glob("**/summary.csv")):
        if "reports" in summary_path.parts:
            continue
        row = latest_csv_row(summary_path)
        if not row:
            continue
        run_dir = summary_path.parent
        diag_dir = find_diag_dir(run_dir, row)
        probe_rows = read_csv(diag_dir / "probe_results.csv") if diag_dir else []
        score_bins = read_csv(diag_dir / "score_bins.csv") if diag_dir else []
        ece_payload = read_json(diag_dir / "diagnostics_ece.json") if diag_dir else {}
        object_candidate_summary = read_json(diag_dir / "object_candidate_summary.json") if diag_dir else {}
        frontier_summary = read_json(diag_dir / "frontier_summary.json") if diag_dir else {}
        completed_steps = to_float(row.get("completed_env_steps", row.get("env_step", row.get("total_env_steps"))))
        probe_count = to_float(row.get("diag/probe_count"))
        if math.isfinite(probe_count):
            probe_count = max(probe_count, float(len(probe_rows)))
        else:
            probe_count = float(len(probe_rows))
        nonempty_bins = to_float(row.get("diag/ece_num_nonempty_bins", row.get("diag/ece_num_probe_rows")))
        if not math.isfinite(nonempty_bins):
            nonempty_bins = to_float(ece_payload.get("ece_num_nonempty_bins", ece_payload.get("num_nonempty_bins")))
        if not math.isfinite(nonempty_bins):
            nonempty_bins = float(sum(1 for r in score_bins if to_float(r.get("count")) > 0))
        near_goal_fraction = to_float(row.get("diag/near_goal_initial_fraction", row.get("diag/near_goal_initial_rate")))
        if not math.isfinite(near_goal_fraction) and probe_rows:
            near_goal_fraction = mean(to_bool(r.get("near_goal_initial")) for r in probe_rows)
        elif math.isfinite(near_goal_fraction) and probe_rows:
            near_goal_fraction = mean(to_bool(r.get("near_goal_initial")) for r in probe_rows)
        q_semantics_verified = to_bool(row.get("diag/action_q_semantics_verified"))
        valid_h1 = to_float(row.get("diag/num_valid_h1_probe_rows"))
        if not math.isfinite(valid_h1) and probe_rows:
            valid_h1 = float(sum(1 for r in probe_rows if to_bool(r.get("probe_valid_for_h1"))))
        elif math.isfinite(valid_h1) and probe_rows:
            valid_h1 = max(valid_h1, float(sum(1 for r in probe_rows if to_bool(r.get("probe_valid_for_h1")))))
        valid_h4 = to_float(row.get("diag/num_valid_h4_probe_rows"))
        if not math.isfinite(valid_h4) and probe_rows:
            valid_h4 = float(sum(1 for r in probe_rows if to_bool(r.get("probe_valid_for_h4"))))
        elif math.isfinite(valid_h4) and probe_rows:
            valid_h4 = max(valid_h4, float(sum(1 for r in probe_rows if to_bool(r.get("probe_valid_for_h4")))))
        missing_diag = []
        if diag_dir is None:
            missing_diag = list(EXPECTED_DIAG_FILES)
        else:
            missing_diag = [name for name in EXPECTED_DIAG_FILES if not (diag_dir / name).exists()]
        flags = reliability_flags(
            steps=completed_steps,
            probe_count=probe_count,
            nonempty_bins=nonempty_bins,
            near_goal_fraction=near_goal_fraction,
            q_semantics_verified=q_semantics_verified,
            valid_h1_probe_rows=valid_h1,
            valid_h4_probe_rows=valid_h4,
            env_name=row.get("env_name", ""),
            backend_failed=False,
        )
        object_nontrivial_fraction = to_float(object_candidate_summary.get("object_nontrivial_candidate_fraction"))
        near_object_fraction = to_float(object_candidate_summary.get("near_object_fraction"))
        eval_goal_covered_fraction = to_float(frontier_summary.get("desired_goal_covered_fraction"))
        if str(row.get("env_name", "")).startswith("arm_push"):
            if math.isfinite(object_nontrivial_fraction) and object_nontrivial_fraction < 0.05:
                flags.append("OBJECT_CANDIDATES_TRIVIAL")
            if math.isfinite(near_object_fraction) and near_object_fraction < 0.05:
                flags.append("CONTACT_CANDIDATES_ABSENT")
            if math.isfinite(eval_goal_covered_fraction) and eval_goal_covered_fraction < 0.50:
                flags.append("FRONTIER_GOALS_UNCOVERED")
        group = artifact_group(completed_steps)
        runs.append(
            {
                "artifact_group": group,
                "include_in_stageA": group == "included_stageA_runs",
                "exclude_reason": "DEBUG_ONLY" if group == "excluded_debug_runs" else "",
                "run_dir": str(run_dir),
                "diag_dir": str(diag_dir) if diag_dir else "",
                "summary_path": str(summary_path),
                "env_name": row.get("env_name", ""),
                "method_name": row.get("method_name", ""),
                "seed": row.get("seed", ""),
                "completed_steps": completed_steps,
                "classification": run_classification(completed_steps),
                "missing_diagnostics_files": "|".join(missing_diag),
                "probe_count": probe_count,
                "valid_h1_probe_rows": valid_h1,
                "valid_h4_probe_rows": valid_h4,
                "ece_nonempty_bins": nonempty_bins,
                "near_goal_initial_fraction": near_goal_fraction,
                "action_q_semantics_verified": q_semantics_verified,
                "reliability_flags": "|".join(flags),
                "final_success": to_float(row.get("summary/final_success_rate_last_n", row.get("eval/success_rate"))),
                "best_success": to_float(row.get("best_eval/success_rate")),
                "auc_success": to_float(row.get("summary/auc_success_rate")),
                "last_time_near_goal": to_float(row.get("summary/final_time_near_goal_last_n")),
                "raw_high_score_failure_rate": to_float(row.get("diag/raw_high_score_failure_rate")),
                "filtered_high_score_failure_rate": to_float(
                    row.get(
                        "diag/filtered_high_score_failure_rate",
                        row.get("summary/final_high_score_failure_rate_last_n", row.get("diag/high_score_failure_rate")),
                    )
                ),
                "ece": to_float(row.get("diag/ece")),
                "score_action_proxy_gap": to_float(
                    row.get("diag/score_action_proxy_gap", row.get("diag/score_action_gap", row.get("diag/score_gap")))
                ),
                "abs_score_action_proxy_gap": to_float(
                    row.get("diag/abs_score_action_proxy_gap", row.get("diag/abs_score_action_gap"))
                ),
                "policy_action_l2": to_float(row.get("diag/policy_action_l2_to_replay_action")),
                "support_distance": to_float(row.get("diag/action_support_distance")),
                "support_violation_rate": to_float(row.get("diag/support_violation_rate")),
                "proxy_contact_frequency": to_float(row.get("diag/object/proxy_contact_frequency")),
                "object_improvement": to_float(row.get("diag/object/object_goal_distance_improvement")),
                "wrong_direction_push_rate": to_float(row.get("diag/object/wrong_direction_push_rate")),
                "object_nontrivial_candidate_fraction": object_nontrivial_fraction,
                "object_nontrivial_candidate_count": to_float(
                    object_candidate_summary.get("object_nontrivial_candidate_count")
                ),
                "object_future_goal_distance_p95": to_float(
                    object_candidate_summary.get("object_future_goal_distance_p95")
                ),
                "near_object_fraction": near_object_fraction,
                "high_score_object_nontrivial_fraction": to_float(
                    object_candidate_summary.get("high_score_object_nontrivial_fraction")
                ),
                "high_score_near_object_fraction": to_float(
                    object_candidate_summary.get("high_score_near_object_fraction")
                ),
                "eval_goal_covered_fraction": eval_goal_covered_fraction,
                "desired_goal_to_replay_object_knn_p50": to_float(
                    frontier_summary.get("desired_goal_to_replay_object_knn_p50")
                ),
                "desired_goal_to_replay_object_knn_p90": to_float(
                    frontier_summary.get("desired_goal_to_replay_object_knn_p90")
                ),
                "desired_goal_to_replay_object_knn_p95": to_float(
                    frontier_summary.get("desired_goal_to_replay_object_knn_p95")
                ),
                "frontier_candidate_fraction": to_float(frontier_summary.get("frontier_candidate_fraction")),
                "wasted_probe_candidate_ratio": to_float(frontier_summary.get("wasted_probe_candidate_ratio")),
                "replay_graph_component_count": to_float(frontier_summary.get("replay_graph_component_count")),
                "replay_graph_largest_component_fraction": to_float(
                    frontier_summary.get("replay_graph_largest_component_fraction")
                ),
            }
        )
    return runs


def collect_failed_runs(root: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    status_paths = sorted(root.glob("**/train_status.json")) + sorted(root.glob("**/*_status.json"))
    seen: set[Path] = set()
    for status_path in status_paths:
        if status_path in seen:
            continue
        if status_path.name == "artifact_status.json":
            continue
        seen.add(status_path)
        payload = read_json(status_path)
        if not payload:
            continue
        stderr_path = status_path.parent / "stderr.log"
        if status_path.name.endswith("_status.json"):
            candidate = status_path.with_name(status_path.name.replace("_status.json", "_stderr.log"))
            if candidate.exists():
                stderr_path = candidate
        stderr = stderr_path.read_text(encoding="utf-8", errors="replace") if stderr_path.exists() else ""
        cause = root_cause_from_text(stderr)
        status = str(payload.get("status", "failed"))
        backend_failed = any(
            phrase in cause.lower()
            for phrase in [
                "unknown or unavailable environment",
                "jaxgcrl source checkout not found",
                "jaxgcrl unavailable",
                "semantic goal-conditioned adapter",
            ]
        )
        flags = reliability_flags(
            steps=float("nan"),
            probe_count=float("nan"),
            nonempty_bins=float("nan"),
            near_goal_fraction=float("nan"),
            q_semantics_verified=False,
            valid_h1_probe_rows=float("nan"),
            valid_h4_probe_rows=float("nan"),
            env_name=str(payload.get("env", "")),
            backend_failed=backend_failed,
        )
        rows.append(
            {
                "artifact_group": "failed_runs",
                "include_in_stageA": False,
                "exclude_reason": "BACKEND_FAILED" if backend_failed else "TRAIN_FAILED",
                "run_dir": str(status_path.parent if status_path.name == "train_status.json" else status_path),
                "diag_dir": "",
                "summary_path": "",
                "env_name": payload.get("env", ""),
                "method_name": payload.get("path", ""),
                "seed": "",
                "completed_steps": float("nan"),
                "classification": "FAILED",
                "missing_diagnostics_files": "|".join(EXPECTED_DIAG_FILES),
                "probe_count": float("nan"),
                "valid_h1_probe_rows": float("nan"),
                "valid_h4_probe_rows": float("nan"),
                "ece_nonempty_bins": float("nan"),
                "near_goal_initial_fraction": float("nan"),
                "action_q_semantics_verified": False,
                "reliability_flags": "|".join(flags),
                "backend_error_summary": cause,
                "status": status,
            }
        )
    return rows


def reliability_flags(
    *,
    steps: float,
    probe_count: float,
    nonempty_bins: float,
    near_goal_fraction: float,
    q_semantics_verified: bool,
    valid_h1_probe_rows: float,
    valid_h4_probe_rows: float,
    env_name: str,
    backend_failed: bool,
) -> list[str]:
    flags: list[str] = []
    if backend_failed:
        flags.append("BACKEND_FAILED")
    if not math.isfinite(steps) or steps < 100_000:
        flags.append("DEBUG_ONLY")
    if not math.isfinite(probe_count) or probe_count < 100:
        flags.append("PROBE_COUNT_LOW")
    if not math.isfinite(probe_count) or probe_count < 100 or not math.isfinite(nonempty_bins) or nonempty_bins < 3:
        flags.append("ECE_UNRELIABLE")
    if not math.isfinite(nonempty_bins) or nonempty_bins < 3:
        flags.append("SCORE_BIN_COLLAPSED")
    if math.isfinite(near_goal_fraction) and near_goal_fraction > 0.5:
        flags.append("NEAR_GOAL_PROBE_DOMINANT")
    if not q_semantics_verified:
        flags.append("ACTION_Q_IS_PROXY")
    if not math.isfinite(valid_h1_probe_rows) or valid_h1_probe_rows < 50:
        flags.append("H1_BLOCKED")
    if str(env_name).startswith("arm_push") and (not math.isfinite(valid_h4_probe_rows) or valid_h4_probe_rows < 50):
        flags.append("H4_BLOCKED")
    return flags


def grouped_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[(str(row.get("env_name", "")), str(row.get("method_name", "")))].append(row)
    out = []
    metrics = [
        "completed_steps",
        "final_success",
        "best_success",
        "auc_success",
        "last_time_near_goal",
        "raw_high_score_failure_rate",
        "filtered_high_score_failure_rate",
        "ece",
        "score_action_proxy_gap",
        "abs_score_action_proxy_gap",
        "policy_action_l2",
        "support_distance",
        "support_violation_rate",
        "proxy_contact_frequency",
        "object_improvement",
        "wrong_direction_push_rate",
        "object_nontrivial_candidate_fraction",
        "object_nontrivial_candidate_count",
        "object_future_goal_distance_p95",
        "near_object_fraction",
        "high_score_object_nontrivial_fraction",
        "high_score_near_object_fraction",
        "eval_goal_covered_fraction",
        "desired_goal_to_replay_object_knn_p50",
        "desired_goal_to_replay_object_knn_p90",
        "desired_goal_to_replay_object_knn_p95",
        "frontier_candidate_fraction",
        "wasted_probe_candidate_ratio",
        "replay_graph_component_count",
        "replay_graph_largest_component_fraction",
    ]
    for (env_name, method_name), group in sorted(groups.items()):
        flags_set: set[str] = set()
        for item in group:
            flags_set.update(part for part in str(item.get("reliability_flags", "")).split("|") if part)
        row: dict[str, Any] = {
            "env_name": env_name,
            "method_name": method_name,
            "num_runs": len(group),
            "seeds": "|".join(str(x.get("seed", "")) for x in group),
            "classifications": "|".join(sorted(set(str(x.get("classification", "")) for x in group))),
            "reliability_flags": "|".join(sorted(flags_set)),
        }
        for metric in metrics:
            row[f"{metric}/mean"] = mean(x.get(metric) for x in group)
            row[f"{metric}/num_non_nan"] = len(finite(x.get(metric) for x in group))
        out.append(row)
    return out


def collect_diag_csv(root: Path, filename: str) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for path in sorted(root.glob(f"**/{filename}")):
        for row in read_csv(path):
            row = dict(row)
            row["artifact_path"] = str(path)
            rows.append(row)
    return rows


def maybe_plot(
    reports_dir: Path,
    score_bins: list[dict[str, str]],
    probe_rows: list[dict[str, str]],
    object_rows: list[dict[str, str]],
) -> None:
    try:
        import matplotlib.pyplot as plt
    except Exception:
        return
    reports_dir.mkdir(parents=True, exist_ok=True)

    def plot_scatter(name: str, xs: list[float], ys: list[float], xlabel: str, ylabel: str, *, diagonal: bool = False) -> None:
        pairs = [(x, y) for x, y in zip(xs, ys) if math.isfinite(x) and math.isfinite(y)]
        no_data = len(pairs) == 0
        plt.figure(figsize=(5, 4))
        if no_data:
            plt.text(0.5, 0.5, "NO DATA", ha="center", va="center", fontsize=16)
            plt.xlim(0, 1)
            plt.ylim(0, 1)
        else:
            px, py = zip(*pairs)
            plt.scatter(px, py, s=20, alpha=0.75)
            if diagonal:
                plt.plot([0, 1], [0, 1], color="black", linewidth=1)
        plt.xlabel(xlabel)
        plt.ylabel(ylabel)
        plt.tight_layout()
        out = reports_dir / name
        plt.savefig(out, dpi=160)
        plt.close()
        write_json(out.with_suffix(".json"), {"no_data": no_data, "num_points": len(pairs), "figure": name})

    xs = [to_float(r.get("avg_score")) for r in score_bins if r.get("source") == "probe_rollout_success"]
    ys = [to_float(r.get("success_rate")) for r in score_bins if r.get("source") == "probe_rollout_success"]
    if not xs:
        xs = [to_float(r.get("avg_score")) for r in score_bins]
        ys = [to_float(r.get("success_rate")) for r in score_bins]
    plot_scatter("fig_score_success_calibration.png", xs, ys, "Average score", "Success rate", diagonal=True)
    plot_scatter("fig_score_success_calibration_fixed.png", xs, ys, "Average score", "Success rate", diagonal=True)
    q_rows = [r for r in score_bins if "score_quantile_bin" in r]
    plot_scatter(
        "fig_score_success_calibration_quantile.png",
        [to_float(r.get("avg_score")) for r in q_rows],
        [to_float(r.get("success_rate")) for r in q_rows],
        "Average score",
        "Success rate",
        diagonal=True,
    )

    plot_scatter(
        "fig_probe_score_vs_failure.png",
        [to_float(r.get("score")) for r in probe_rows],
        [to_float(r.get("failure")) for r in probe_rows],
        "Candidate score",
        "Failure",
    )

    gaps = [to_float(r.get("score_action_proxy_gap", r.get("score_action_gap"))) for r in probe_rows]
    y_values = [to_float(r.get("failure")) for r in probe_rows]
    if not finite(gaps):
        y_values = [to_float(r.get("action_support_distance")) for r in probe_rows]
    plot_scatter("fig_score_action_gap_vs_failure.png", gaps, y_values, "Score action proxy gap", "Failure or support distance")

    plot_scatter(
        "fig_support_distance_vs_failure.png",
        [to_float(r.get("action_support_distance")) for r in probe_rows],
        [to_float(r.get("failure")) for r in probe_rows],
        "Action support distance",
        "Failure",
    )

    plot_scatter(
        "fig_object_progress.png",
        [to_float(r.get("object_goal_distance_improvement")) for r in object_rows],
        [to_float(r.get("wrong_direction_push_rate")) for r in object_rows],
        "Object-goal distance improvement",
        "Wrong direction",
    )
    coverage_rows = collect_diag_csv(reports_dir.parent.parent / "outputs" / "e2e_gap", "eval_goal_to_replay_knn.csv")
    if not coverage_rows:
        coverage_rows = collect_diag_csv(Path("outputs/e2e_gap"), "eval_goal_to_replay_knn.csv")
    plot_scatter(
        "fig_coverage_eval_goal_knn.png",
        [to_float(r.get("env_step")) for r in coverage_rows],
        [to_float(r.get("eval_goal_to_replay_knn_distance_k1")) for r in coverage_rows],
        "Env step",
        "Eval goal replay kNN distance",
    )
    topology_rows = collect_diag_csv(Path("outputs/e2e_gap"), "topology_candidates.csv")
    plot_scatter(
        "fig_topology_score_vs_euclidean.png",
        [to_float(r.get("score")) for r in topology_rows],
        [to_float(r.get("euclidean_distance")) for r in topology_rows],
        "Score",
        "Euclidean distance",
    )


def core_problem(rows: list[dict[str, Any]], grouped: list[dict[str, Any]]) -> str:
    if not rows:
        return "protocol/scale: no completed Stage A runs found"
    if any("DEBUG_ONLY" in str(row.get("reliability_flags", "")) for row in rows):
        return "protocol/scale: debug-only artifacts cannot test the E2E gap"
    if any("PROBE_COUNT_LOW" in str(row.get("reliability_flags", "")) for row in rows):
        return "protocol/scale: probe count too low for high-score failure conclusions"
    hsf = mean(row.get("filtered_high_score_failure_rate/mean") for row in grouped)
    support = mean(row.get("support_distance/mean") for row in grouped)
    obj = mean(row.get("object_improvement/mean") for row in grouped)
    obj_nontrivial = mean(row.get("object_nontrivial_candidate_fraction/mean") for row in grouped)
    near_object = mean(row.get("near_object_fraction/mean") for row in grouped)
    covered = mean(row.get("eval_goal_covered_fraction/mean") for row in grouped)
    if math.isfinite(hsf) and hsf > 0.5 and math.isfinite(support) and support > 0.5:
        return "possible actor support mismatch, but only after reliability gates pass"
    if math.isfinite(hsf) and hsf > 0.5 and math.isfinite(obj) and obj <= 0.0:
        return "possible manipulation execution/contact issue, but only after reliability gates pass"
    if math.isfinite(covered) and covered < 0.50:
        return "coverage/frontier: desired object goals are not covered by replay object states"
    if math.isfinite(obj_nontrivial) and obj_nontrivial < 0.05:
        return "coverage/frontier: replay/hindsight object candidates are mostly trivial"
    if math.isfinite(near_object) and near_object < 0.05:
        return "manipulation contact execution: replay/eval candidates rarely place the gripper near the object"
    return "protocol/scale remains the main issue"


def completeness_lines(rows: list[dict[str, Any]]) -> list[str]:
    envs = sorted(set(str(r.get("env_name", "")) for r in rows if r.get("env_name")))
    seeds = sorted(set(str(r.get("seed", "")) for r in rows if r.get("seed")))
    steps = [int(x) for x in finite(r.get("completed_steps") for r in rows)]
    missing = [f"{r.get('env_name')} seed {r.get('seed')}: {r.get('missing_diagnostics_files')}" for r in rows if r.get("missing_diagnostics_files")]
    classifications = sorted(set(str(r.get("classification", "")) for r in rows if r.get("classification")))
    included = sum(1 for r in rows if r.get("artifact_group") == "included_stageA_runs")
    excluded = sum(1 for r in rows if r.get("artifact_group") == "excluded_debug_runs")
    failed = sum(1 for r in rows if r.get("artifact_group") == "failed_runs")
    empty = sum(1 for r in rows if r.get("artifact_group") == "empty_artifacts")
    missing_envs = [env for env in EXPECTED_STAGEA_ENVS if env not in envs]
    lines = [
        "## 2. Artifact Completeness",
        f"- included_stageA_runs: {included}",
        f"- excluded_debug_runs: {excluded}",
        f"- failed_runs: {failed}",
        f"- empty_artifacts: {empty}",
        f"- envs found: {', '.join(envs) if envs else 'none'}",
        f"- seeds found: {', '.join(seeds) if seeds else 'none'}",
        f"- completed steps: {min(steps)}-{max(steps)}" if steps else "- completed steps: none",
        f"- missing diagnostics files: {'; '.join(missing) if missing else 'none detected'}",
        f"- missing envs: {', '.join(missing_envs) if missing_envs else 'none'}",
        f"- missing ant_big_maze: {'yes' if 'ant_big_maze' not in envs else 'no'}",
        f"- debug/smoke/stageA classification: {', '.join(classifications) if classifications else 'none'}",
    ]
    return lines


def gate_payload(rows: list[dict[str, Any]], throughput_decisions: dict[str, Any] | None = None) -> dict[str, Any]:
    throughput_decisions = throughput_decisions or {}
    included = [r for r in rows if r.get("artifact_group") == "included_stageA_runs"]
    backend_failed = any("BACKEND_FAILED" in str(r.get("reliability_flags", "")) for r in rows)
    ant_missing = not any(str(r.get("env_name", "")) == "ant_big_maze" and r.get("artifact_group") != "failed_runs" for r in rows)
    any_debug = any(r.get("artifact_group") == "excluded_debug_runs" for r in rows)
    probe_low = any("PROBE_COUNT_LOW" in str(r.get("reliability_flags", "")) for r in included) or not included
    bins_collapsed = any("SCORE_BIN_COLLAPSED" in str(r.get("reliability_flags", "")) for r in included) or not included
    q_proxy = any("ACTION_Q_IS_PROXY" in str(r.get("reliability_flags", "")) for r in rows) or not included
    need_fast = str(throughput_decisions.get("need_fast_vectorized_diagnostics", "YES")).upper() == "YES"
    object_trivial = any("OBJECT_CANDIDATES_TRIVIAL" in str(r.get("reliability_flags", "")) for r in included)
    contact_absent = any("CONTACT_CANDIDATES_ABSENT" in str(r.get("reliability_flags", "")) for r in included)
    frontier_uncovered = any("FRONTIER_GOALS_UNCOVERED" in str(r.get("reliability_flags", "")) for r in included)
    stage_go = bool(
        not backend_failed
        and str(throughput_decisions.get("stageA_100k", "HOLD")).upper() == "GO"
    )
    main = "protocol/scale"
    if backend_failed:
        main = "protocol/scale: backend/runtime unavailable"
    elif need_fast:
        main = "protocol/scale: fast/vectorized diagnostics not ready"
    elif not included:
        main = "protocol/scale: no non-debug Stage A runs"
    elif frontier_uncovered:
        main = "coverage/frontier: desired object goals are not covered by replay object states"
    elif object_trivial:
        main = "coverage/frontier: arm_push replay/hindsight object evidence is mostly trivial"
    elif contact_absent:
        main = "manipulation contact execution: arm_push candidates rarely start near contact"
    return {
        "phaseB_go": False,
        "stageA_100k_go": stage_go,
        "need_backend_fix": bool(backend_failed or str(throughput_decisions.get("need_backend_fix", "NO")).upper() == "YES"),
        "need_fast_diagnostics": bool(need_fast),
        "need_analyzer_fix": False,
        "main_problem_classification": main,
        "included_stageA_runs": len(included),
        "excluded_debug_runs": sum(1 for r in rows if r.get("artifact_group") == "excluded_debug_runs"),
        "failed_runs": sum(1 for r in rows if r.get("artifact_group") == "failed_runs"),
        "missing_envs": [env for env in EXPECTED_STAGEA_ENVS if env not in {str(r.get("env_name", "")) for r in rows}],
        "any_debug": any_debug,
        "probe_low": probe_low,
        "score_bins_collapsed": bins_collapsed,
        "q_action_is_proxy": q_proxy,
        "topology_blocked": ant_missing,
        "object_candidates_trivial": object_trivial,
        "contact_candidates_absent": contact_absent,
        "frontier_goals_uncovered": frontier_uncovered,
    }


def write_stage_summary(
    path: Path,
    rows: list[dict[str, Any]],
    grouped: list[dict[str, Any]],
    *,
    smoke: bool = False,
    gates: dict[str, Any] | None = None,
) -> None:
    title = "Stage A Smoke Summary" if smoke else "Stage A Diagnostic Summary"
    lines: list[str] = [f"# {title}", ""]
    lines.append("## 1. Baseline Protocol Status")
    lines.append("- Current ECGCRL standalone runs are reduced-protocol unless launched through strong JaxGCRL settings.")
    lines.append("- V0 diagnostics are flag-gated and should not alter actor/critic losses.")
    lines.append("- Q/action gap is treated as an action-conditioned score proxy unless the audit verifies Bellman-Q semantics.")
    lines.append("")
    lines.extend(completeness_lines(rows))
    lines.append("")
    lines.append("## 3. Main Performance")
    lines.append("| env | method | runs | class | final_success | best_success | AUC_success |")
    lines.append("|---|---|---:|---|---:|---:|---:|")
    for row in grouped:
        lines.append(
            "| {env} | {method} | {runs} | {cls} | {final:.4g} | {best:.4g} | {auc:.4g} |".format(
                env=row.get("env_name", ""),
                method=row.get("method_name", ""),
                runs=row.get("num_runs", 0),
                cls=row.get("classifications", ""),
                final=to_float(row.get("final_success/mean")),
                best=to_float(row.get("best_success/mean")),
                auc=to_float(row.get("auc_success/mean")),
            )
        )
    if not grouped:
        lines.append("| NO_INCLUDED_STAGEA_RUNS | none | 0 | none | nan | nan | nan |")
    lines.append("")
    lines.append("## 4. Evidence-To-Execution Diagnostics")
    lines.append("| env | method | raw_HSF | filtered_HSF | ECE | score_action_proxy_gap | action_l2 | support_distance | support_violation |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for row in grouped:
        lines.append(
            "| {env} | {method} | {raw:.4g} | {filt:.4g} | {ece:.4g} | {gap:.4g} | {l2:.4g} | {support:.4g} | {viol:.4g} |".format(
                env=row.get("env_name", ""),
                method=row.get("method_name", ""),
                raw=to_float(row.get("raw_high_score_failure_rate/mean")),
                filt=to_float(row.get("filtered_high_score_failure_rate/mean")),
                ece=to_float(row.get("ece/mean")),
                gap=to_float(row.get("score_action_proxy_gap/mean")),
                l2=to_float(row.get("policy_action_l2/mean")),
                support=to_float(row.get("support_distance/mean")),
                viol=to_float(row.get("support_violation_rate/mean")),
            )
        )
    if not grouped:
        lines.append("| NO_INCLUDED_STAGEA_RUNS | none | nan | nan | nan | nan | nan | nan | nan |")
    lines.append("")
    lines.append("## 4B. Manipulation Object/Contact Diagnostics")
    lines.append("| env | method | object_nontrivial_frac | object_goal_dist_p95 | near_object_frac | eval_goal_covered_frac | goal_knn_p95 | frontier_frac | wasted_probe_ratio |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for row in grouped:
        lines.append(
            "| {env} | {method} | {nontriv:.4g} | {dist95:.4g} | {near:.4g} | {covered:.4g} | {knn95:.4g} | {frontier:.4g} | {wasted:.4g} |".format(
                env=row.get("env_name", ""),
                method=row.get("method_name", ""),
                nontriv=to_float(row.get("object_nontrivial_candidate_fraction/mean")),
                dist95=to_float(row.get("object_future_goal_distance_p95/mean")),
                near=to_float(row.get("near_object_fraction/mean")),
                covered=to_float(row.get("eval_goal_covered_fraction/mean")),
                knn95=to_float(row.get("desired_goal_to_replay_object_knn_p95/mean")),
                frontier=to_float(row.get("frontier_candidate_fraction/mean")),
                wasted=to_float(row.get("wasted_probe_candidate_ratio/mean")),
            )
        )
    if not grouped:
        lines.append("| NO_INCLUDED_STAGEA_RUNS | none | nan | nan | nan | nan | nan | nan | nan |")
    lines.append("")
    lines.append("## 5. Reliability Flags")
    lines.append("| env | method | flags |")
    lines.append("|---|---|---|")
    for row in grouped:
        lines.append(f"| {row.get('env_name', '')} | {row.get('method_name', '')} | {row.get('reliability_flags', '')} |")
    if not grouped:
        lines.append("| NO_INCLUDED_STAGEA_RUNS | none | no included Stage A runs |")
    lines.append("")
    lines.append("## 6. Gate Logic")
    any_debug = any("DEBUG_ONLY" in str(row.get("reliability_flags", "")) for row in rows)
    ant_missing = not any(str(row.get("env_name", "")) == "ant_big_maze" for row in rows)
    probe_low = any("PROBE_COUNT_LOW" in str(row.get("reliability_flags", "")) for row in rows) or not rows
    bins_collapsed = any("SCORE_BIN_COLLAPSED" in str(row.get("reliability_flags", "")) for row in rows)
    q_unverified = any("ACTION_Q_IS_PROXY" in str(row.get("reliability_flags", "")) for row in rows) or not rows
    lines.append(f"- if any result is DEBUG_ONLY: Phase B NO-GO -> {'triggered' if any_debug else 'not triggered'}")
    lines.append(f"- if ant_big_maze missing: no topology conclusion -> {'triggered' if ant_missing else 'not triggered'}")
    lines.append(f"- if probe_count low: no high-score failure conclusion -> {'triggered' if probe_low else 'not triggered'}")
    lines.append(f"- if score bins collapsed: no calibration conclusion -> {'triggered' if bins_collapsed else 'not triggered'}")
    lines.append(f"- if Q semantics unverified: no Q-gap conclusion -> {'triggered' if q_unverified else 'not triggered'}")
    if gates:
        lines.append(f"- backend fix needed -> {'triggered' if gates.get('need_backend_fix') else 'not triggered'}")
        lines.append(f"- fast diagnostics needed -> {'triggered' if gates.get('need_fast_diagnostics') else 'not triggered'}")
    lines.append("")
    lines.append("## 7. Core Problem Classification")
    lines.append(f"- {gates.get('main_problem_classification') if gates else core_problem(rows, grouped)}")
    lines.append("")
    lines.append("## 8. Phase B Decision")
    lines.append("- Phase B: NO-GO.")
    lines.append("- SC-Actor: DO NOT IMPLEMENT.")
    lines.append("- X head: DO NOT IMPLEMENT.")
    lines.append("- Next valid work: throughput/protocol bridge, artifact QA, and coverage/topology diagnostics.")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=str, default="outputs/e2e_gap")
    parser.add_argument("--extra-root", action="append", default=[])
    parser.add_argument("--reports-dir", type=str, default="reports/e2e_gap")
    parser.add_argument("--smoke-run-dir", type=str, default="")
    args = parser.parse_args()

    roots = [Path(args.root)] + [Path(x) for x in args.extra_root]
    reports_dir = Path(args.reports_dir)
    rows: list[dict[str, Any]] = []
    failed_rows: list[dict[str, Any]] = []
    for root in roots:
        rows.extend(collect_runs(root))
        failed_rows.extend(collect_failed_runs(root))
    seen_runs: set[str] = set()
    all_rows: list[dict[str, Any]] = []
    for row in rows + failed_rows:
        run_dir = str(row.get("run_dir", ""))
        if run_dir in seen_runs:
            continue
        seen_runs.add(run_dir)
        all_rows.append(row)
    included_rows = [row for row in all_rows if row.get("artifact_group") == "included_stageA_runs"]
    grouped = grouped_rows(included_rows)
    if not grouped:
        grouped = [
            {
                "env_name": "NO_INCLUDED_STAGEA_RUNS",
                "method_name": "none",
                "num_runs": 0,
                "seeds": "",
                "classifications": "",
                "reliability_flags": "no included Stage A runs",
            }
        ]
    write_csv(reports_dir / "stageA_run_artifact_qa.csv", all_rows)
    write_csv(reports_dir / "stageA_tables.csv", grouped)

    score_bins: list[dict[str, str]] = []
    probe_rows: list[dict[str, str]] = []
    object_rows: list[dict[str, str]] = []
    for root in roots:
        score_bins.extend(collect_diag_csv(root, "score_bins.csv"))
        score_bins.extend(collect_diag_csv(root, "score_bins_fixed.csv"))
        score_bins.extend(collect_diag_csv(root, "score_quantile_bins.csv"))
        score_bins.extend(collect_diag_csv(root, "score_bins_quantile.csv"))
        probe_rows.extend(collect_diag_csv(root, "probe_results.csv"))
        object_rows.extend(collect_diag_csv(root, "object_metrics.csv"))
    maybe_plot(reports_dir, score_bins, probe_rows, object_rows)

    throughput_decisions = read_json(reports_dir / "throughput_protocol_bridge_decisions.json")
    gates = gate_payload(all_rows, throughput_decisions)
    write_json(reports_dir / "stageA_gate_decisions.json", gates)
    write_json(reports_dir / "stageA_gate_decision.json", gates)
    write_json(
        reports_dir / "stageA_core_problem_classification.json",
        {
            "main_problem_classification": gates.get("main_problem_classification", core_problem(all_rows, grouped)),
            "included_stageA_runs": gates.get("included_stageA_runs", 0),
            "reliability_blockers": {
                "probe_low": gates.get("probe_low", True),
                "score_bins_collapsed": gates.get("score_bins_collapsed", True),
                "q_action_is_proxy": gates.get("q_action_is_proxy", True),
                "topology_blocked": gates.get("topology_blocked", True),
                "object_candidates_trivial": gates.get("object_candidates_trivial", False),
                "contact_candidates_absent": gates.get("contact_candidates_absent", False),
                "frontier_goals_uncovered": gates.get("frontier_goals_uncovered", False),
            },
        },
    )
    write_stage_summary(reports_dir / "stageA_diagnostic_summary.md", all_rows, grouped, smoke=False, gates=gates)
    if args.smoke_run_dir:
        smoke_rows = collect_runs(Path(args.smoke_run_dir))
        smoke_failed = collect_failed_runs(Path(args.smoke_run_dir))
        smoke_all = smoke_rows + smoke_failed
        smoke_grouped = grouped_rows([row for row in smoke_all if row.get("artifact_group") == "included_stageA_runs"])
        if not smoke_grouped:
            smoke_grouped = [
                {
                    "env_name": "NO_INCLUDED_STAGEA_RUNS",
                    "method_name": "none",
                    "num_runs": 0,
                    "seeds": "",
                    "classifications": "",
                    "reliability_flags": "no included Stage A runs",
                }
            ]
        write_stage_summary(reports_dir / "stageA_smoke_summary.md", smoke_all, smoke_grouped, smoke=True, gates=gate_payload(smoke_all, throughput_decisions))
    print(
        f"runs={len(all_rows)} grouped={len(grouped)} reports_dir={reports_dir} "
        f"score_bins={len(score_bins)} probes={len(probe_rows)} object_rows={len(object_rows)}"
    )


if __name__ == "__main__":
    main()
