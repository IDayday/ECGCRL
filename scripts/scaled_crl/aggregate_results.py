#!/usr/bin/env python3
"""Aggregate converted Scaled CRL metrics and make lightweight plots."""

from __future__ import annotations

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Dict, List

from common import METRIC_COLUMNS, read_csv_rows, write_csv_rows
from convert_logs import convert

PER_SEED_CORE_FIELDS = [
    "env",
    "method",
    "seed",
    "num_eval_points",
    "final_eval_step",
    "final_success_rate",
    "best_success_rate",
    "final_time_at_goal",
    "best_time_at_goal",
    "final_time_near_goal",
    "final_distance",
    "auc_success",
    "auc_time_at_goal",
    "wall_clock_time",
]

CORE_GROUP_METRICS = [
    "final_success_rate",
    "best_success_rate",
    "final_time_at_goal",
    "best_time_at_goal",
    "final_time_near_goal",
    "final_distance",
    "auc_success",
    "auc_time_at_goal",
    "wall_clock_time",
]

CORE_SOURCE_METRICS = {
    "success_rate",
    "time_at_goal",
    "time_near_goal",
    "final_distance",
    "auc_success",
    "auc_time_at_goal",
    "wall_clock_time",
}


def final_metric_fields() -> List[str]:
    return [f"final_{m}" for m in METRIC_COLUMNS if m not in CORE_SOURCE_METRICS]


def fnum(value: object) -> float:
    try:
        x = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return float("nan")
    return x


def finite_values(rows: List[Dict[str, str]], key: str) -> List[float]:
    vals = [fnum(r.get(key)) for r in rows]
    return [v for v in vals if math.isfinite(v)]


def maybe_plot(rows: List[Dict[str, str]], out_dir: Path, metric: str, ylabel: str) -> None:
    try:
        import matplotlib.pyplot as plt
    except Exception:
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    groups = defaultdict(list)
    for row in rows:
        groups[(row.get("env", ""), row.get("method", ""), row.get("seed", ""))].append(row)
    for (env, method, seed), items in groups.items():
        xs = [fnum(r.get("eval_step")) for r in items]
        ys = [fnum(r.get(metric)) for r in items]
        points = sorted((x, y) for x, y in zip(xs, ys) if math.isfinite(x) and math.isfinite(y))
        if not points:
            continue
        plt.plot([p[0] for p in points], [p[1] for p in points], label=f"{method}/seed{seed}")
    if not plt.gca().lines:
        plt.close()
        return
    plt.xlabel("env steps")
    plt.ylabel(ylabel)
    plt.legend(fontsize=7)
    plt.tight_layout()
    safe = metric.replace("/", "_")
    plt.savefig(out_dir / f"{safe}.png", dpi=150)
    plt.close()


def aggregate(results_dir: Path) -> None:
    metrics_path = results_dir / "metrics.csv"
    if not metrics_path.exists():
        convert(results_dir)
    rows = read_csv_rows(metrics_path)
    write_csv_rows(results_dir / "eval_curves.csv", rows, rows[0].keys() if rows else [])

    by_seed = defaultdict(list)
    for row in rows:
        by_seed[(row["env"], row["method"], row["seed"])].append(row)
    per_seed = []
    for (env, method, seed), items in sorted(by_seed.items()):
        items = sorted(items, key=lambda r: fnum(r.get("eval_step")))
        final = items[-1]
        per_seed.append(
            {
                "env": env,
                "method": method,
                "seed": seed,
                "num_eval_points": len(items),
                "final_eval_step": final.get("eval_step", "NaN"),
                "final_success_rate": final.get("success_rate", "NaN"),
                "best_success_rate": max(finite_values(items, "success_rate") or [float("nan")]),
                "final_time_at_goal": final.get("time_at_goal", "NaN"),
                "best_time_at_goal": max(finite_values(items, "time_at_goal") or [float("nan")]),
                "final_time_near_goal": final.get("time_near_goal", "NaN"),
                "final_distance": final.get("final_distance", "NaN"),
                "auc_success": final.get("auc_success", "NaN"),
                "auc_time_at_goal": final.get("auc_time_at_goal", "NaN"),
                "wall_clock_time": final.get("wall_clock_time", "NaN"),
                **{
                    f"final_{metric}": final.get(metric, "NaN")
                    for metric in METRIC_COLUMNS
                    if metric not in CORE_SOURCE_METRICS
                },
            }
        )
    per_seed_fields = PER_SEED_CORE_FIELDS + final_metric_fields()
    write_csv_rows(results_dir / "per_seed_summary.csv", per_seed, per_seed_fields)

    by_group = defaultdict(list)
    for row in per_seed:
        by_group[(row["env"], row["method"])].append(row)
    grouped = []
    for (env, method), items in sorted(by_group.items()):
        out = {"env": env, "method": method, "num_seeds": len(items)}
        for key in CORE_GROUP_METRICS + final_metric_fields():
            vals = [fnum(r.get(key)) for r in items]
            vals = [v for v in vals if math.isfinite(v)]
            out[f"{key}_mean"] = mean(vals) if vals else float("nan")
            out[f"{key}_num_non_nan"] = len(vals)
        grouped.append(out)
    fieldnames = list(grouped[0].keys()) if grouped else ["env", "method", "num_seeds"]
    write_csv_rows(results_dir / "grouped_summary.csv", grouped, fieldnames)

    maybe_plot(rows, results_dir / "plots_success", "success_rate", "success rate")
    maybe_plot(rows, results_dir / "plots_time_at_goal", "time_at_goal", "time at goal")
    maybe_plot(rows, results_dir / "plots_final_distance", "final_distance", "final distance")

    report = [
        "# Diagnostic Report",
        "",
        f"- metrics rows: {len(rows)}",
        f"- per-seed rows: {len(per_seed)}",
        f"- grouped rows: {len(grouped)}",
        "- success_rate maps to upstream `eval/episode_success_any`.",
        "- time_at_goal maps to upstream `eval/episode_success`; these are accumulated episode metric values, not success rates.",
        "- Missing metrics are emitted as NaN and counted in `metric_num_non_nan.csv`.",
    ]
    (results_dir / "diagnostic_report.md").write_text("\n".join(report) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_dir", required=True)
    args = parser.parse_args()
    aggregate(Path(args.results_dir))
    print(f"aggregated {args.results_dir}")


if __name__ == "__main__":
    main()
