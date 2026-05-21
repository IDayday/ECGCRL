#!/usr/bin/env python3
"""Summarize a JaxGCRL official-reproduction suite.

The launcher keeps one run directory per env/seed under a suite root.  JaxGCRL
logs metrics to stderr, so this parser intentionally reads stdout and stderr.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import statistics
from pathlib import Path


METRIC_RE = re.compile(r"step:\s*(?P<step>\d+),\s*(?P<metric>[^:]+):\s*(?P<value>[-+0-9.eE]+)")
TOTAL_RE = re.compile(r"total steps:\s*(?P<steps>\d+)")
ERROR_RE = re.compile(r"Traceback|AssertionError|Exception|ERROR")


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("")
        return
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def to_float(value: str) -> float:
    try:
        return float(value)
    except Exception:
        return math.nan


def process_matches(pid: str, marker: str) -> bool:
    if not pid:
        return False
    cmdline = Path(f"/proc/{pid}/cmdline")
    if not cmdline.exists():
        return False
    try:
        text = cmdline.read_bytes().replace(b"\x00", b" ").decode(errors="replace")
    except OSError:
        return False
    return marker in text


def parse_log(path: Path, run: dict[str, str]) -> tuple[list[dict[str, str]], int | None, bool]:
    rows: list[dict[str, str]] = []
    if not path.exists():
        return rows, None, False
    text = path.read_text(errors="replace")
    total_steps: int | None = None
    has_error = bool(ERROR_RE.search(text))
    for line in text.splitlines():
        total_match = TOTAL_RE.search(line)
        if total_match:
            total_steps = int(total_match.group("steps"))
        metric_match = METRIC_RE.search(line)
        if metric_match:
            rows.append(
                {
                    "run_id": run["run_id"],
                    "env": run["env"],
                    "seed": run["seed"],
                    "step": metric_match.group("step"),
                    "metric": metric_match.group("metric").strip(),
                    "value": metric_match.group("value"),
                    "source_log": str(path),
                }
            )
    return rows, total_steps, has_error


def summarize_per_run(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    grouped: dict[tuple[str, str], list[tuple[int, float]]] = {}
    run_info: dict[str, dict[str, str]] = {}
    for row in rows:
        key = (row["run_id"], row["metric"])
        grouped.setdefault(key, []).append((int(row["step"]), to_float(row["value"])))
        run_info[row["run_id"]] = {"env": row["env"], "seed": row["seed"]}

    out: list[dict[str, str]] = []
    for (run_id, metric), values in sorted(grouped.items()):
        finite = sorted((step, value) for step, value in values if math.isfinite(value))
        if not finite:
            continue
        vals = [value for _, value in finite]
        last5 = vals[-5:]
        out.append(
            {
                "run_id": run_id,
                "env": run_info[run_id]["env"],
                "seed": run_info[run_id]["seed"],
                "metric": metric,
                "num_points": str(len(vals)),
                "last_step": str(finite[-1][0]),
                "last": f"{vals[-1]:.8g}",
                "best": f"{max(vals):.8g}",
                "mean_all_points": f"{statistics.fmean(vals):.8g}",
                "last_five_mean": f"{statistics.fmean(last5):.8g}",
            }
        )
    return out


def summarize_by_env(per_run: list[dict[str, str]]) -> list[dict[str, str]]:
    grouped: dict[tuple[str, str], list[dict[str, str]]] = {}
    for row in per_run:
        grouped.setdefault((row["env"], row["metric"]), []).append(row)

    out: list[dict[str, str]] = []
    for (env, metric), rows in sorted(grouped.items()):
        record = {"env": env, "metric": metric, "num_seeds": str(len(rows))}
        for field in ["last", "best", "mean_all_points", "last_five_mean"]:
            values = [to_float(row[field]) for row in rows]
            values = [value for value in values if math.isfinite(value)]
            record[f"{field}_mean"] = f"{statistics.fmean(values):.8g}" if values else "nan"
            record[f"{field}_std"] = f"{statistics.pstdev(values):.8g}" if len(values) > 1 else "0"
        out.append(record)
    return out


def status_rows(root: Path, manifest: list[dict[str, str]]) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    metric_rows: list[dict[str, str]] = []
    statuses: list[dict[str, str]] = []
    for run in manifest:
        run_dir = Path(run["run_dir"])
        total_steps: int | None = None
        has_error = False
        for log_name in ["stderr.log", "stdout.log"]:
            rows, log_total_steps, log_has_error = parse_log(run_dir / log_name, run)
            metric_rows.extend(rows)
            total_steps = log_total_steps if log_total_steps is not None else total_steps
            has_error = has_error or log_has_error
        status_file = run_dir / "status"
        file_status = status_file.read_text().strip() if status_file.exists() else ""
        pid_file = run_dir / "pid"
        pid = pid_file.read_text().strip() if pid_file.exists() else run.get("pid", "")
        live = process_matches(pid, str(run_dir))
        expected_final = int(run["expected_final_env_steps"])
        requested = int(run["requested_total_env_steps"])
        if total_steps is not None and total_steps >= requested:
            status = "complete"
        elif live:
            status = "running"
        elif file_status == "running":
            status = "interrupted_or_stale"
        elif file_status:
            status = file_status
        elif run.get("status"):
            status = run["status"]
        elif has_error:
            status = "failed"
        else:
            status = "not_running_no_completion"
        statuses.append(
            {
                "run_id": run["run_id"],
                "env": run["env"],
                "seed": run["seed"],
                "gpu": run["gpu"],
                "pid": pid,
                "status": status,
                "requested_total_env_steps": str(requested),
                "expected_final_env_steps": str(expected_final),
                "observed_total_steps": "" if total_steps is None else str(total_steps),
                "run_dir": str(run_dir),
            }
        )
    return statuses, metric_rows


def write_report(path: Path, statuses: list[dict[str, str]], env_summary: list[dict[str, str]]) -> None:
    key_metrics = {"eval/episode_success", "eval/episode_success_any", "eval/episode_success_easy"}
    lines = [
        "# JaxGCRL Official Suite Report",
        "",
        "## Run Status",
        "",
        "| env | seed | gpu | status | observed / requested steps |",
        "|---|---:|---:|---|---:|",
    ]
    for row in statuses:
        observed = row["observed_total_steps"] or "NA"
        lines.append(
            f"| `{row['env']}` | {row['seed']} | {row['gpu']} | {row['status']} | {observed} / {row['requested_total_env_steps']} |"
        )
    lines += [
        "",
        "## Key Metrics",
        "",
        "| env | metric | seeds | last mean | last std | best mean | last-five mean |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for row in env_summary:
        if row["metric"] not in key_metrics:
            continue
        lines.append(
            f"| `{row['env']}` | `{row['metric']}` | {row['num_seeds']} | {row['last_mean']} | {row['last_std']} | {row['best_mean']} | {row['last_five_mean_mean']} |"
        )
    path.write_text("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True, help="Suite output root created by launch_jaxgcrl_official_suite.sh")
    parser.add_argument("--out", default="", help="Analysis output directory. Defaults to <root>/analysis.")
    args = parser.parse_args()

    root = Path(args.root)
    out = Path(args.out) if args.out else root / "analysis"
    manifest = read_csv(root / "manifest.csv")
    statuses, metric_rows = status_rows(root, manifest)
    per_run = summarize_per_run(metric_rows)
    env_summary = summarize_by_env(per_run)

    write_csv(out / "status.csv", statuses)
    write_csv(out / "metrics_long.csv", metric_rows)
    write_csv(out / "per_run_summary.csv", per_run)
    write_csv(out / "env_summary.csv", env_summary)
    write_report(out / "report.md", statuses, env_summary)
    (out / "analysis.json").write_text(
        json.dumps(
            {
                "root": str(root),
                "num_runs": len(manifest),
                "num_metric_rows": len(metric_rows),
                "outputs": {
                    "status": str(out / "status.csv"),
                    "metrics_long": str(out / "metrics_long.csv"),
                    "per_run_summary": str(out / "per_run_summary.csv"),
                    "env_summary": str(out / "env_summary.csv"),
                    "report": str(out / "report.md"),
                },
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
