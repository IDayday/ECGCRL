#!/usr/bin/env python
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any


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


def to_float(value: Any) -> float:
    if value in (None, ""):
        return float("nan")
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def to_int(value: Any, default: int = 0) -> int:
    x = to_float(value)
    return int(x) if math.isfinite(x) else int(default)


def latest_row(path: Path) -> dict[str, str]:
    rows = read_csv(path)
    return rows[-1] if rows else {}


def collect_train_rows(root: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for summary_path in sorted(root.glob("**/summary.csv")):
        summary = latest_row(summary_path)
        if not summary:
            continue
        run_dir = summary_path.parent
        marker = read_json(run_dir / "throughput_case.json")
        diagnostics = marker.get("diagnostics")
        if diagnostics is None:
            diagnostics = "diagnostics" in str(run_dir)
        rows.append(
            {
                "env": marker.get("env", summary.get("env_name", "")),
                "path": marker.get("path", "standard"),
                "diagnostics": str(bool(diagnostics)).lower(),
                "num_envs": to_int(summary.get("rollout_envs", marker.get("num_envs", 1)), 1),
                "steps": to_int(summary.get("completed_env_steps", summary.get("env_step", marker.get("steps", 0))), 0),
                "env_steps_per_sec": to_float(summary.get("env_steps_per_sec", summary.get("time/env_steps_per_sec"))),
                "updates_per_sec": to_float(summary.get("updates_per_sec", summary.get("time/updates_per_sec"))),
                "status": "ok",
                "notes": marker.get("notes", str(run_dir)),
                "run_dir": str(run_dir),
            }
        )
    return rows


def collect_status_rows(root: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in sorted(root.glob("**/*_status.json")):
        payload = read_json(path)
        if not payload:
            continue
        rows.append(
            {
                "env": payload.get("env", ""),
                "path": payload.get("path", ""),
                "diagnostics": str(payload.get("diagnostics", "")).lower(),
                "num_envs": int(payload.get("num_envs", 1) or 1),
                "steps": int(payload.get("steps", 0) or 0),
                "env_steps_per_sec": to_float(payload.get("env_steps_per_sec")),
                "updates_per_sec": to_float(payload.get("updates_per_sec")),
                "status": payload.get("status", "unknown"),
                "notes": payload.get("notes", ""),
                "run_dir": str(path),
            }
        )
    return rows


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fieldnames = ["env", "path", "diagnostics", "num_envs", "steps", "env_steps_per_sec", "updates_per_sec", "status", "notes", "run_dir"]
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fieldnames})


def fmt_float(value: Any) -> str:
    x = to_float(value)
    return f"{x:.4g}" if math.isfinite(x) else "N/A"


def bridge_decisions(rows: list[dict[str, Any]], repo_root: Path) -> dict[str, str]:
    arm_diag = [
        r
        for r in rows
        if r.get("env") == "arm_push_easy"
        and str(r.get("diagnostics")).lower() == "true"
        and r.get("status") == "ok"
        and r.get("path") in {"standard", "standard_vectorized"}
    ]
    arm_diag_speed = max([to_float(r.get("env_steps_per_sec")) for r in arm_diag if math.isfinite(to_float(r.get("env_steps_per_sec")))] or [float("nan")])
    ant_create = [r for r in rows if r.get("env") == "ant_big_maze" and r.get("path") == "env_creation"]
    vector_rows = [r for r in rows if r.get("path") == "standard_vectorized"]
    fast_file = repo_root / "ecgcrl" / "fast_jaxgcrl.py"
    fast_text = fast_file.read_text(encoding="utf-8") if fast_file.exists() else ""
    fast_has_diagnostics = "enable_e2e_diagnostics" in fast_text and "run_high_score_probe_evaluator" in fast_text
    return {
        "stageA_100k": "GO" if math.isfinite(arm_diag_speed) and arm_diag_speed >= 20.0 else "HOLD",
        "need_fast_vectorized_diagnostics": "NO" if math.isfinite(arm_diag_speed) and arm_diag_speed >= 20.0 else "YES",
        "arm_push_diag_speed": fmt_float(arm_diag_speed),
        "ant_big_maze_env": "ok" if any(r.get("status") == "ok" for r in ant_create) else "missing_or_failed",
        "topology_conclusions": "allowed" if any(r.get("status") == "ok" for r in ant_create) else "blocked",
        "vectorized_adapter": "supported" if any(r.get("status") == "ok" and int(r.get("num_envs", 1)) > 1 for r in vector_rows) else "non-vectorized bottleneck or untested",
        "fast_path_diagnostics": "present" if fast_has_diagnostics else "missing",
    }


def write_report(path: Path, rows: list[dict[str, Any]], decisions: dict[str, str]) -> None:
    lines = [
        "# Throughput / Protocol Bridge",
        "",
        "## Benchmark Table",
        "",
        "| env | path | diagnostics | num_envs | steps | env_steps_per_sec | updates_per_sec | status | notes |",
        "|---|---|---|---:|---:|---:|---:|---|---|",
    ]
    for row in rows:
        lines.append(
            "| {env} | {path_} | {diag} | {num_envs} | {steps} | {eps} | {ups} | {status} | {notes} |".format(
                env=row.get("env", ""),
                path_=row.get("path", ""),
                diag=row.get("diagnostics", ""),
                num_envs=row.get("num_envs", ""),
                steps=row.get("steps", ""),
                eps=fmt_float(row.get("env_steps_per_sec")),
                ups=fmt_float(row.get("updates_per_sec")),
                status=row.get("status", ""),
                notes=str(row.get("notes", "")).replace("|", "/"),
            )
        )
    lines.extend(
        [
            "",
            "## Gate Decisions",
            "",
            f"- Stage A 100k: {decisions['stageA_100k']}.",
            f"- Need fast/vectorized diagnostics: {decisions['need_fast_vectorized_diagnostics']}.",
            f"- arm_push_easy diagnostics speed: {decisions['arm_push_diag_speed']} env steps/sec.",
            f"- ant_big_maze env creation: {decisions['ant_big_maze_env']}.",
            f"- topology conclusions: {decisions['topology_conclusions']}.",
            f"- vectorized adapter: {decisions['vectorized_adapter']}.",
            f"- fast path diagnostics: {decisions['fast_path_diagnostics']}.",
            "",
            "## Rules Applied",
            "",
            "- If arm_push_easy diagnostics path < 20 env_steps/sec: do not run 100k/1M; port diagnostics to fast/vectorized path first.",
            "- If ant_big_maze cannot be created: do not make topology conclusions; fix env registry / adapter first.",
            "- If num_envs>1 unsupported: mark current adapter as non-vectorized bottleneck.",
            "- If fast path has no diagnostics: implement minimal diagnostics hooks on fast path before Stage A.",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=str, default="outputs/e2e_gap/throughput")
    parser.add_argument("--reports-dir", type=str, default="reports/e2e_gap")
    args = parser.parse_args()

    root = Path(args.root)
    repo_root = Path(__file__).resolve().parents[2]
    rows = collect_train_rows(root) + collect_status_rows(root)
    rows.sort(key=lambda r: (str(r.get("env", "")), str(r.get("path", "")), str(r.get("diagnostics", "")), str(r.get("run_dir", ""))))
    decisions = bridge_decisions(rows, repo_root)
    reports_dir = Path(args.reports_dir)
    write_csv(reports_dir / "throughput_protocol_bridge.csv", rows)
    write_report(reports_dir / "throughput_protocol_bridge.md", rows, decisions)
    (reports_dir / "throughput_protocol_bridge_decisions.json").write_text(json.dumps(decisions, indent=2), encoding="utf-8")
    print(f"rows={len(rows)} report={reports_dir / 'throughput_protocol_bridge.md'} stageA_100k={decisions['stageA_100k']}")


if __name__ == "__main__":
    main()
