#!/usr/bin/env python
from __future__ import annotations

import argparse
import csv
import os
import subprocess
import sys
import time
from collections import deque
from pathlib import Path


DEFAULT_CONFIGS = [
    "configs/stage0_baseline_no_anchor.yaml",
    "configs/stage1_evidence_semantics.yaml",
    "configs/stage2_policy_split_anchor.yaml",
    "configs/stage3_online_calibration.yaml",
    "configs/stage4_safe_closure.yaml",
]


def parse_csv_list(raw: str) -> list[str]:
    return [part.strip() for part in raw.split(",") if part.strip()]


def write_manifest_row(path: Path, rows: list[dict[str, object]]) -> None:
    fieldnames: list[str] = []
    for row in rows:
        for key in row.keys():
            if key not in fieldnames:
                fieldnames.append(key)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fieldnames})


def job_name(config_path: str, seed: int) -> str:
    return f"{Path(config_path).stem}_seed{seed}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch ECG-CRL experiments across multiple GPUs.")
    parser.add_argument("--configs", nargs="*", default=DEFAULT_CONFIGS, help="Config paths to run.")
    parser.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2], help="Seeds to run per config.")
    parser.add_argument("--gpus", type=str, required=True, help="Comma-separated GPU indices, e.g. 2,3,6,4,5")
    parser.add_argument("--jobs-per-gpu", type=int, default=1, help="Concurrent jobs per visible GPU.")
    parser.add_argument("--output-root", type=str, default="runs/parallel_matrix", help="Root directory for launched runs.")
    parser.add_argument("--extra-set", action="append", default=[], help="Additional --set overrides passed to train.py.")
    parser.add_argument("--poll-seconds", type=float, default=5.0, help="Polling interval while jobs are running.")
    args = parser.parse_args()

    gpu_ids = parse_csv_list(args.gpus)
    if not gpu_ids:
        raise ValueError("At least one GPU must be provided")
    slots = deque([gpu for gpu in gpu_ids for _ in range(max(1, args.jobs_per_gpu))])
    output_root = Path(args.output_root)
    logs_root = output_root / "_launcher_logs"
    manifest_path = output_root / "launcher_manifest.csv"

    pending_jobs: deque[dict[str, object]] = deque()
    for config_path in args.configs:
        for seed in args.seeds:
            name = job_name(config_path, seed)
            out_dir = output_root / Path(config_path).stem / f"seed_{seed}"
            log_path = logs_root / f"{name}.log"
            pending_jobs.append(
                {
                    "name": name,
                    "config_path": config_path,
                    "seed": seed,
                    "output_dir": str(out_dir),
                    "log_path": str(log_path),
                    "status": "pending",
                }
            )

    running: list[dict[str, object]] = []
    finished: list[dict[str, object]] = []

    while pending_jobs or running:
        while pending_jobs and slots:
            job = pending_jobs.popleft()
            gpu = slots.popleft()
            out_dir = Path(str(job["output_dir"]))
            log_path = Path(str(job["log_path"]))
            out_dir.parent.mkdir(parents=True, exist_ok=True)
            log_path.parent.mkdir(parents=True, exist_ok=True)
            cmd = [
                sys.executable,
                "-m",
                "ecgcrl.train",
                "--config",
                str(job["config_path"]),
                "--set",
                f"train.seed={job['seed']}",
                "--set",
                f"train.output_dir={out_dir}",
            ]
            for override in args.extra_set:
                cmd.extend(["--set", override])
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = str(gpu)
            env["ECGCRL_ASSIGNED_GPU"] = str(gpu)
            env.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
            env.setdefault("JAX_PLATFORMS", "cuda")
            log_file = open(log_path, "w", encoding="utf-8")
            process = subprocess.Popen(cmd, stdout=log_file, stderr=subprocess.STDOUT, env=env)
            job["status"] = "running"
            job["assigned_gpu"] = gpu
            job["pid"] = process.pid
            job["start_time"] = time.strftime("%Y-%m-%d %H:%M:%S")
            job["_process"] = process
            job["_log_file"] = log_file
            running.append(job)
            print(f"launched {job['name']} gpu={gpu} pid={process.pid}")
            write_manifest_row(manifest_path, pending_jobs_list(pending_jobs, running, finished))

        time.sleep(max(args.poll_seconds, 0.5))
        still_running: list[dict[str, object]] = []
        for job in running:
            process = job["_process"]
            ret = process.poll()
            if ret is None:
                still_running.append(job)
                continue
            job["status"] = "completed" if ret == 0 else "failed"
            job["returncode"] = ret
            job["end_time"] = time.strftime("%Y-%m-%d %H:%M:%S")
            job["_log_file"].close()
            slots.append(str(job["assigned_gpu"]))
            del job["_process"]
            del job["_log_file"]
            finished.append(job)
            print(f"finished {job['name']} gpu={job['assigned_gpu']} returncode={ret}")
            write_manifest_row(manifest_path, pending_jobs_list(pending_jobs, still_running, finished))
        running = still_running

    aggregate_cmd = [
        sys.executable,
        "scripts/aggregate_results.py",
        "--root",
        str(output_root),
        "--output",
        str(output_root / "experiment_results.csv"),
    ]
    subprocess.run(aggregate_cmd, check=True)
    print(f"all_jobs_finished root={output_root}")


def pending_jobs_list(
    pending_jobs: deque[dict[str, object]],
    running: list[dict[str, object]],
    finished: list[dict[str, object]],
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for collection in (list(pending_jobs), running, finished):
        for job in collection:
            row = {k: v for k, v in job.items() if not k.startswith("_")}
            rows.append(row)
    return rows


if __name__ == "__main__":
    main()
