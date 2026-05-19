#!/usr/bin/env python3
"""Monitor Scaled CRL run manifests until completion or failure."""

from __future__ import annotations

import argparse
import csv
import math
import re
import subprocess
import time
from pathlib import Path
from typing import Dict, List

from common import command_contains_nan, latest_mtime, pid_running, read_csv_rows, read_pid, tail, utcish_now, write_csv_rows


def max_envsteps(stdout: Path) -> float:
    if not stdout.exists():
        return float("nan")
    vals = []
    for m in re.finditer(r"'training/envsteps': (?:Array\()?([0-9.]+)", stdout.read_text(errors="replace")):
        try:
            vals.append(float(m.group(1)))
        except ValueError:
            pass
    return max(vals) if vals else float("nan")


def completed_by_log(stdout: Path) -> bool:
    if not stdout.exists():
        return False
    matches = re.findall(
        r"epoch\s+(\d+)\s+out of\s+(\d+)\s+complete",
        stdout.read_text(errors="replace"),
    )
    if not matches:
        return False
    last_epoch, total_epochs = matches[-1]
    return int(last_epoch) >= int(total_epochs) - 1


def gpu_processes() -> str:
    try:
        return subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=pid,used_memory,process_name", "--format=csv,noheader"],
            text=True,
            stderr=subprocess.DEVNULL,
        )
    except Exception:
        return ""


def append_failure(path: Path, row: Dict[str, str], reason: str, stderr_tail: Path) -> None:
    exists = path.exists()
    fieldnames = ["run_id", "method", "env", "seed", "total_env_steps", "stage", "status", "exit_code", "reason", "min_repro_command", "stderr_tail_path"]
    rows = read_csv_rows(path) if exists else []
    if any(r.get("run_id") == row.get("run_id") and r.get("reason") == reason for r in rows):
        return
    cmd = Path(row.get("command_file", "")).read_text(errors="replace").strip() if row.get("command_file") else ""
    rows.append(
        {
            "run_id": row.get("run_id", ""),
            "method": row.get("method", ""),
            "env": row.get("env", ""),
            "seed": row.get("seed", ""),
            "total_env_steps": row.get("total_env_steps", ""),
            "stage": "monitor",
            "status": "failed",
            "exit_code": row.get("exit_code", ""),
            "reason": reason,
            "min_repro_command": cmd.replace(",", ";"),
            "stderr_tail_path": str(stderr_tail),
        }
    )
    write_csv_rows(path, rows, fieldnames)


def monitor_once(results_dir: Path, stalled_seconds: int) -> bool:
    manifest = results_dir / "run_manifest.csv"
    rows = read_csv_rows(manifest)
    if not rows:
        print("no runs found")
        return True
    failures = results_dir / "failure_manifest.csv"
    gpu_info = gpu_processes()
    all_done = True
    changed = False
    for row in rows:
        status = row.get("status", "pending")
        if status in {"completed", "failed"}:
            continue
        all_done = False
        run_dir = Path(row["run_dir"])
        stdout = run_dir / "stdout.log"
        stderr = run_dir / "stderr.log"
        pid = read_pid(run_dir)
        running = pid_running(pid or -1)
        log_text = (stdout.read_text(errors="replace") if stdout.exists() else "") + "\n" + (stderr.read_text(errors="replace") if stderr.exists() else "")
        steps = max_envsteps(stdout)
        total = float(row.get("total_env_steps") or "nan")
        if command_contains_nan(log_text):
            row["status"] = "failed"
            row["exit_code"] = row.get("exit_code") or "nan_or_inf"
            row["end_time"] = utcish_now()
            tail_path = run_dir / "stderr_tail_monitor.txt"
            tail_path.write_text(tail(stderr, 100) + "\n" + tail(stdout, 40))
            append_failure(failures, row, "NaN/Inf detected in logs", tail_path)
            changed = True
            continue
        if "Traceback" in log_text or "out of memory" in log_text.lower() or "oom" in log_text.lower():
            row["status"] = "failed"
            row["exit_code"] = row.get("exit_code") or "log_error"
            row["end_time"] = utcish_now()
            tail_path = run_dir / "stderr_tail_monitor.txt"
            tail_path.write_text(tail(stderr, 100) + "\n" + tail(stdout, 40))
            append_failure(failures, row, "error signature detected in logs", tail_path)
            changed = True
            continue
        if completed_by_log(stdout) or (math.isfinite(steps) and math.isfinite(total) and steps >= total):
            row["status"] = "completed"
            row["end_time"] = utcish_now()
            row["exit_code"] = row.get("exit_code") or "0"
            changed = True
            continue
        last = latest_mtime([stdout, stderr])
        if status in {"running", "stalled"} and not running and last > 0:
            row["status"] = "completed" if completed_by_log(stdout) else "failed"
            row["end_time"] = utcish_now()
            row["exit_code"] = row.get("exit_code") or ("0" if row["status"] == "completed" else "process_died")
            if row["status"] == "failed":
                tail_path = run_dir / "stderr_tail_monitor.txt"
                tail_path.write_text(tail(stderr, 100) + "\n" + tail(stdout, 40))
                append_failure(failures, row, "process died before completion", tail_path)
            changed = True
            continue
        if status == "stalled" and running and last > 0 and time.time() - last <= stalled_seconds:
            row["status"] = "running"
            changed = True
            continue
        if status == "running" and last > 0 and time.time() - last > stalled_seconds:
            row["status"] = "stalled"
            tail_path = run_dir / "stderr_tail_stalled.txt"
            tail_path.write_text(tail(stderr, 100) + "\n" + tail(stdout, 40))
            changed = True
    if changed:
        write_csv_rows(manifest, rows, rows[0].keys())
    counts = {}
    for row in rows:
        counts[row.get("status", "pending")] = counts.get(row.get("status", "pending"), 0) + 1
    print(f"status {counts}; gpu_processes={gpu_info.strip()[:200]}")
    return all_done


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_dir", required=True)
    parser.add_argument("--poll_seconds", type=int, default=60)
    parser.add_argument("--stalled_seconds", type=int, default=1800)
    parser.add_argument("--until_all_finished", action="store_true")
    args = parser.parse_args()
    results_dir = Path(args.results_dir)
    while True:
        done = monitor_once(results_dir, args.stalled_seconds)
        if done or not args.until_all_finished:
            break
        time.sleep(args.poll_seconds)


if __name__ == "__main__":
    main()
