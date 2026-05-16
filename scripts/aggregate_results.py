#!/usr/bin/env python
from __future__ import annotations

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path
from typing import Iterable

import yaml


METRICS = [
    "summary/final_success_rate_last_n",
    "summary/auc_success_rate",
    "summary/final_time_near_goal_last_n",
    "summary/final_high_score_failure_rate_last_n",
    "wall_clock_sec",
    "calibration_env_steps",
    "summary/calibration_budget_consumed_ratio",
]


def _to_float(value: str | None) -> float:
    if value in (None, ""):
        return float("nan")
    try:
        return float(value)
    except ValueError:
        return float("nan")


def _mean(values: Iterable[float]) -> float:
    xs = [x for x in values if math.isfinite(x)]
    return sum(xs) / len(xs) if xs else float("nan")


def _sem(values: Iterable[float]) -> float:
    xs = [x for x in values if math.isfinite(x)]
    if len(xs) <= 1:
        return 0.0 if xs else float("nan")
    mean = _mean(xs)
    var = sum((x - mean) ** 2 for x in xs) / (len(xs) - 1)
    return math.sqrt(var / len(xs))


def _iqm(values: Iterable[float]) -> float:
    xs = sorted(x for x in values if math.isfinite(x))
    if not xs:
        return float("nan")
    if len(xs) < 4:
        return _mean(xs)
    lo = len(xs) // 4
    hi = len(xs) - lo
    trimmed = xs[lo:hi]
    return _mean(trimmed)


def _count_finite(values: Iterable[float]) -> int:
    return sum(1 for value in values if math.isfinite(value))


def load_latest_summary(path: Path) -> dict[str, str] | None:
    # Only treat real run directories as summaries. Generated analysis folders
    # such as tables/ also contain summary.csv but do not have run artifacts.
    if not (path.parent / "config.resolved.yaml").exists() and not (path.parent / "metrics.csv").exists():
        return None
    with open(path, "r", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return None
    row = dict(rows[-1])
    config_path = path.parent / "config.resolved.yaml"
    config_data = {}
    if config_path.exists():
        with open(config_path, "r", encoding="utf-8") as f:
            config_data = yaml.safe_load(f) or {}
    config_name = row.get("config_name") or row.get("config_path", "")
    config_name = Path(config_name).stem if config_name else path.parent.parent.name
    if not row.get("env_name"):
        row["env_name"] = str(config_data.get("env", {}).get("name", ""))
    if not row.get("method_name"):
        row["method_name"] = infer_method_name(config_name, config_data)
    if not row.get("seed"):
        row["seed"] = str(config_data.get("train", {}).get("seed", ""))
    row["config_name"] = config_name
    row["summary_path"] = str(path)
    return row


def infer_method_name(config_name: str, config_data: dict) -> str:
    explicit = str(config_data.get("train", {}).get("method_name", "") or "").strip()
    if explicit:
        return explicit
    mapping = {
        "base_point": "CRL_default",
        "stage0_baseline_no_anchor": "CRL_default",
        "stage1_evidence_semantics": "E1_evidence_only",
        "stage2_policy_split_anchor": "E2_policy_split",
        "stage3_anchor": "E3_anchor",
        "stage3_online_calibration": "E4_calibration",
        "stage4_online_calibration": "E4_calibration",
        "stage4_safe_closure": "E5_safe_closure",
    }
    return mapping.get(config_name, config_name)


def aggregate(root: Path, output: Path, grouped_output: Path, exclude_config_names: set[str] | None = None) -> tuple[int, int]:
    exclude_config_names = exclude_config_names or set()
    summaries = sorted(root.glob("**/summary.csv"))
    run_rows = []
    for row in (load_latest_summary(path) for path in summaries):
        if not row:
            continue
        if row.get("config_name", "") in exclude_config_names:
            continue
        run_rows.append(row)
    if not run_rows:
        return 0, 0

    run_fieldnames: list[str] = []
    for row in run_rows:
        for key in row.keys():
            if key not in run_fieldnames:
                run_fieldnames.append(key)
    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=run_fieldnames)
        writer.writeheader()
        for row in run_rows:
            writer.writerow({key: row.get(key, "") for key in run_fieldnames})

    grouped: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for row in run_rows:
        grouped[(row.get("env_name", ""), row.get("method_name", ""))].append(row)

    grouped_rows: list[dict[str, str | float]] = []
    for (env_name, method_name), rows in sorted(grouped.items()):
        grouped_row: dict[str, str | float] = {
            "env_name": env_name,
            "method_name": method_name,
            "num_seeds": len(rows),
            "seeds": "|".join(str(row.get("seed", "")) for row in rows),
        }
        for metric in METRICS:
            values = [_to_float(row.get(metric)) for row in rows]
            grouped_row[f"{metric}/mean"] = _mean(values)
            grouped_row[f"{metric}/sem"] = _sem(values)
            grouped_row[f"{metric}/iqm"] = _iqm(values)
            grouped_row[f"{metric}/num_non_nan"] = _count_finite(values)
        grouped_rows.append(grouped_row)

    grouped_fieldnames: list[str] = []
    for row in grouped_rows:
        for key in row.keys():
            if key not in grouped_fieldnames:
                grouped_fieldnames.append(key)
    with open(grouped_output, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=grouped_fieldnames)
        writer.writeheader()
        for row in grouped_rows:
            writer.writerow({key: row.get(key, "") for key in grouped_fieldnames})
    return len(run_rows), len(grouped_rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Aggregate ECG-CRL run summaries into run-level and grouped CSVs.")
    parser.add_argument("--root", type=str, default="runs", help="Directory to scan for summary.csv files.")
    parser.add_argument("--output", type=str, default=None, help="Run-level output CSV path. Defaults to <root>/experiment_results.csv.")
    parser.add_argument(
        "--grouped-output",
        type=str,
        default=None,
        help="Grouped output CSV path. Defaults to <root>/grouped_results.csv.",
    )
    parser.add_argument(
        "--exclude-configs",
        type=str,
        default="",
        help="Comma-separated config stems to exclude, e.g. stage4_safe_closure.",
    )
    args = parser.parse_args()
    root = Path(args.root)
    output = Path(args.output) if args.output else root / "experiment_results.csv"
    grouped_output = Path(args.grouped_output) if args.grouped_output else root / "grouped_results.csv"
    exclude = {part.strip() for part in args.exclude_configs.split(",") if part.strip()}
    run_count, grouped_count = aggregate(root, output, grouped_output, exclude_config_names=exclude)
    print(f"aggregated_runs={run_count} grouped_rows={grouped_count} output={output} grouped_output={grouped_output}")


if __name__ == "__main__":
    main()
