#!/usr/bin/env python
from __future__ import annotations

import argparse
import csv
from pathlib import Path


TABLE_METRICS = [
    ("Final Success", "summary/final_success_rate_last_n/mean", "summary/final_success_rate_last_n/sem"),
    ("AUC Success", "summary/auc_success_rate/mean", "summary/auc_success_rate/sem"),
    ("Time Near Goal", "summary/final_time_near_goal_last_n/mean", "summary/final_time_near_goal_last_n/sem"),
    ("High-Score Failure", "summary/final_high_score_failure_rate_last_n/mean", "summary/final_high_score_failure_rate_last_n/sem"),
    ("Wall Clock (s)", "wall_clock_sec/mean", "wall_clock_sec/sem"),
    ("Calibration Budget", "summary/calibration_budget_consumed_ratio/mean", "summary/calibration_budget_consumed_ratio/sem"),
]


def load_rows(path: Path) -> list[dict[str, str]]:
    with open(path, "r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_markdown(rows: list[dict[str, str]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write("| Environment | Method | Metric | Mean | SEM |\n")
        f.write("|---|---|---|---:|---:|\n")
        for row in rows:
            env_name = row.get("env_name", "")
            method_name = row.get("method_name", "")
            for label, mean_key, sem_key in TABLE_METRICS:
                f.write(
                    f"| {env_name} | {method_name} | {label} | {row.get(mean_key, '')} | {row.get(sem_key, '')} |\n"
                )


def write_csv(rows: list[dict[str, str]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    flat_rows: list[dict[str, str]] = []
    for row in rows:
        for label, mean_key, sem_key in TABLE_METRICS:
            flat_rows.append(
                {
                    "env_name": row.get("env_name", ""),
                    "method_name": row.get("method_name", ""),
                    "metric": label,
                    "mean": row.get(mean_key, ""),
                    "sem": row.get(sem_key, ""),
                }
            )
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["env_name", "method_name", "metric", "mean", "sem"])
        writer.writeheader()
        writer.writerows(flat_rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Create markdown and CSV summary tables from grouped ECG-CRL results.")
    parser.add_argument("--input", type=str, required=True, help="Input grouped_results.csv path.")
    parser.add_argument("--output-dir", type=str, default="runs/tables", help="Directory to write markdown/csv tables.")
    args = parser.parse_args()
    rows = load_rows(Path(args.input))
    output_dir = Path(args.output_dir)
    write_markdown(rows, output_dir / "summary.md")
    write_csv(rows, output_dir / "summary.csv")
    print(f"rows={len(rows)} output_dir={output_dir}")


if __name__ == "__main__":
    main()
