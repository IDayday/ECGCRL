#!/usr/bin/env python3
"""Analyze baseline reproduction stdout/stderr logs."""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import statistics
from pathlib import Path


METRIC_RE = re.compile(r"step:\s*(?P<step>\d+),\s*(?P<metric>[^:]+):\s*(?P<value>[-+0-9.eE]+)")


def parse_log(path: Path) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    if not path.exists():
        return rows
    for line in path.read_text(errors="replace").splitlines():
        match = METRIC_RE.search(line)
        if match:
            rows.append(
                {
                    "run": path.parent.name,
                    "step": match.group("step"),
                    "metric": match.group("metric").strip(),
                    "value": match.group("value"),
                    "source_log": str(path),
                }
            )
    return rows


def to_float(value: str) -> float:
    try:
        return float(value)
    except Exception:
        return math.nan


def summarize(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    by_run_metric: dict[tuple[str, str], list[tuple[int, float]]] = {}
    for row in rows:
        key = (row["run"], row["metric"])
        by_run_metric.setdefault(key, []).append((int(row["step"]), to_float(row["value"])))

    out: list[dict[str, str]] = []
    for (run, metric), values in sorted(by_run_metric.items()):
        values = sorted(values)
        finite = [(s, v) for s, v in values if math.isfinite(v)]
        if not finite:
            continue
        last = finite[-1][1]
        best = max(v for _, v in finite)
        last5_vals = [v for _, v in finite[-5:]]
        auc = sum(v for _, v in finite) / len(finite)
        out.append(
            {
                "run": run,
                "metric": metric,
                "num_points": str(len(finite)),
                "last_step": str(finite[-1][0]),
                "last": f"{last:.8g}",
                "best": f"{best:.8g}",
                "mean_all_points": f"{auc:.8g}",
                "last_five_mean": f"{sum(last5_vals) / len(last5_vals):.8g}",
            }
        )
    return out


def summarize_across_runs(summary: list[dict[str, str]]) -> list[dict[str, str]]:
    by_metric: dict[str, list[dict[str, str]]] = {}
    for row in summary:
        by_metric.setdefault(row["metric"], []).append(row)

    out: list[dict[str, str]] = []
    for metric, rows in sorted(by_metric.items()):
        record: dict[str, str] = {"metric": metric, "num_runs": str(len(rows))}
        for field in ["last", "best", "mean_all_points", "last_five_mean"]:
            values = [to_float(row[field]) for row in rows]
            values = [value for value in values if math.isfinite(value)]
            if not values:
                record[f"{field}_mean"] = "nan"
                record[f"{field}_std"] = "nan"
                continue
            record[f"{field}_mean"] = f"{statistics.fmean(values):.8g}"
            record[f"{field}_std"] = f"{statistics.pstdev(values):.8g}" if len(values) > 1 else "0"
        out.append(record)
    return out


def write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("")
        return
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="outputs/baseline_validity/reproduction")
    parser.add_argument("--out", default="reports/baseline_validity")
    parser.add_argument(
        "--include-archived",
        action="store_true",
        help="Include failed/interrupted archived run directories in the metric summary.",
    )
    args = parser.parse_args()

    root = Path(args.root)
    out = Path(args.out)
    rows: list[dict[str, str]] = []
    skipped_runs: set[str] = set()
    for log in sorted(root.glob("*/*.log")):
        run_name = log.parent.name
        is_archived = "_failed_" in run_name or "_interrupted_" in run_name
        if is_archived and not args.include_archived:
            skipped_runs.add(run_name)
            continue
        if log.name in {"stdout.log", "stderr.log"}:
            rows.extend(parse_log(log))

    summary = summarize(rows)
    group_summary = summarize_across_runs(summary)
    write_csv(out / "baseline_ladder_metrics_long.csv", rows)
    write_csv(out / "baseline_ladder_summary.csv", summary)
    write_csv(out / "baseline_ladder_group_summary.csv", group_summary)

    payload = {
        "root": str(root),
        "num_metric_rows": len(rows),
        "num_summary_rows": len(summary),
        "num_group_summary_rows": len(group_summary),
        "runs_seen": sorted({row["run"] for row in rows}),
        "skipped_archived_runs": sorted(skipped_runs),
        "near_goal_metric": "eval/episode_success",
        "notes": [
            "eval/episode_success is treated as near-goal time proxy for JaxGCRL/Brax accumulated success metrics.",
            "No public comparison is allowed unless the run scale and metric mapping pass the gate.",
        ],
    }
    (out / "baseline_ladder_analysis.json").write_text(json.dumps(payload, indent=2) + "\n")


if __name__ == "__main__":
    main()
