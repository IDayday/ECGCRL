#!/usr/bin/env python
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import time
from collections import deque
from pathlib import Path

import yaml

from ecgcrl.config import load_config


DEFAULT_CONFIGS = [
    "configs/stage0_baseline_no_anchor.yaml",
    "configs/stage1_evidence_semantics.yaml",
    "configs/stage2_policy_split_anchor.yaml",
    "configs/stage3_anchor.yaml",
    "configs/stage4_online_calibration.yaml",
]

METHOD_CONFIGS = {
    "CRL_default": "configs/stage0_baseline_no_anchor.yaml",
    "E1_evidence_only": "configs/stage1_evidence_semantics.yaml",
    "E2_policy_split": "configs/stage2_policy_split_anchor.yaml",
    "E3_anchor": "configs/stage3_anchor.yaml",
    "E4_calibration": "configs/stage4_online_calibration.yaml",
}


def parse_csv_list(raw: str) -> list[str]:
    return [part.strip() for part in raw.split(",") if part.strip()]


def parse_seed_args(raw_items: list[str]) -> list[int]:
    seeds: list[int] = []
    for item in raw_items:
        for part in parse_csv_list(str(item)):
            seeds.append(int(part))
    return seeds


def load_env_overrides(env_name: str) -> dict[str, object]:
    path = Path("configs") / "envs" / f"{env_name}.yaml"
    if not path.exists():
        return {"name": env_name}
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    env_data = dict(data.get("env", {}) or {})
    env_data["name"] = env_name
    return env_data


def format_override_value(value: object) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if value is None:
        return "null"
    if isinstance(value, (int, float, str)):
        return str(value)
    return yaml.safe_dump(value, default_flow_style=True).strip().splitlines()[0]


def parse_override_value(raw: str) -> object:
    try:
        parsed = yaml.safe_load(raw)
        return raw if parsed is None and raw.lower() not in {"none", "null"} else parsed
    except Exception:
        return raw


def merge_dotted_override(root: dict[str, object], item: str) -> None:
    if "=" not in item:
        raise ValueError(f"Override must be key=value, got {item!r}")
    key, raw = item.split("=", 1)
    cur = root
    parts = key.split(".")
    for part in parts[:-1]:
        nxt = cur.setdefault(part, {})
        if not isinstance(nxt, dict):
            raise ValueError(f"Cannot merge nested override {item!r}; {part!r} is already scalar")
        cur = nxt
    cur[parts[-1]] = parse_override_value(raw)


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


def write_command_manifest(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [str(row.get("command", "")) for row in rows]
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def write_failure_manifest(path: Path, rows: list[dict[str, object]]) -> None:
    failed_rows = [row for row in rows if str(row.get("status", "")) == "failed"]
    fieldnames: list[str] = []
    for row in failed_rows:
        for key in row.keys():
            if key not in fieldnames:
                fieldnames.append(key)
    if not fieldnames:
        fieldnames = ["name", "config_path", "seed", "status", "returncode", "log_path", "output_dir"]
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in failed_rows:
            writer.writerow({key: row.get(key, "") for key in fieldnames})


def write_run_metadata(path: Path, row: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    serializable = {k: v for k, v in row.items() if not k.startswith("_")}
    path.write_text(json.dumps(serializable, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def job_name(config_path: str, seed: int) -> str:
    return f"{Path(config_path).stem}_seed{seed}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch ECG-CRL experiments across multiple GPUs.")
    parser.add_argument("--configs", nargs="*", default=None, help="Config paths to run.")
    parser.add_argument("--methods", type=str, default="", help="Comma-separated method aliases, e.g. CRL_default,E1_evidence_only.")
    parser.add_argument("--envs", type=str, default="", help="Comma-separated environment names to pass as env.name overrides.")
    parser.add_argument("--seeds", nargs="*", default=["0", "1", "2"], help="Seeds to run per config; accepts spaces or comma lists.")
    parser.add_argument(
        "--gpus",
        type=str,
        default=None,
        help="Comma-separated GPU indices, e.g. 2,3,6,4,5. Repeat an index such as 1,1,2 to assign extra slots to one GPU.",
    )
    parser.add_argument("--jobs-per-gpu", type=int, default=1, help="Concurrent jobs per visible GPU.")
    parser.add_argument("--output-root", "--output_dir", dest="output_root", type=str, default="runs/parallel_matrix", help="Root directory for launched runs.")
    parser.add_argument("--total-env-steps", "--total_env_steps", dest="total_env_steps", type=int, default=None)
    parser.add_argument("--extra-set", action="append", default=[], help="Additional --set overrides passed to train.py.")
    parser.add_argument("--poll-seconds", type=float, default=5.0, help="Polling interval while jobs are running.")
    parser.add_argument("--dry-run", action="store_true", help="Print the commands that would run and exit without launching jobs.")
    args = parser.parse_args()

    configs = list(args.configs) if args.configs else list(DEFAULT_CONFIGS)
    if args.methods:
        configs = []
        for method in parse_csv_list(args.methods):
            if method not in METHOD_CONFIGS:
                raise ValueError(f"Unknown method {method!r}. Available methods: {', '.join(METHOD_CONFIGS)}")
            configs.append(METHOD_CONFIGS[method])
    envs = parse_csv_list(args.envs) or [""]
    seeds = parse_seed_args(args.seeds)
    if not seeds:
        raise ValueError("At least one seed must be provided")

    gpus = args.gpus
    if gpus is None:
        gpus = os.environ.get("CUDA_VISIBLE_DEVICES", "0")
    gpu_ids = parse_csv_list(gpus)
    if not gpu_ids:
        raise ValueError("At least one GPU must be provided")
    slots = deque([gpu for gpu in gpu_ids for _ in range(max(1, args.jobs_per_gpu))])
    output_root = Path(args.output_root)
    logs_root = output_root / "_launcher_logs"
    manifest_path = output_root / "run_manifest.csv"
    legacy_manifest_path = output_root / "launcher_manifest.csv"
    failure_manifest_path = output_root / "failure_manifest.csv"
    command_manifest_path = output_root / "command_manifest.txt"
    commit_hash = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()

    pending_jobs: deque[dict[str, object]] = deque()
    for env_name in envs:
        for config_path in configs:
            for seed in seeds:
                base_name = job_name(config_path, seed)
                name = f"{env_name}_{base_name}" if env_name else base_name
                if env_name:
                    out_dir = output_root / env_name / Path(config_path).stem / f"seed_{seed}"
                    log_path = logs_root / env_name / f"{base_name}.log"
                else:
                    out_dir = output_root / Path(config_path).stem / f"seed_{seed}"
                    log_path = logs_root / f"{base_name}.log"
                overrides = {
                    "train": {
                        "seed": seed,
                        "output_dir": str(out_dir),
                    }
                }
                if env_name:
                    overrides["env"] = load_env_overrides(env_name)
                if args.total_env_steps is not None:
                    overrides["train"]["total_env_steps"] = int(args.total_env_steps)
                for override in args.extra_set:
                    merge_dotted_override(overrides, override)
                cfg = load_config(config_path, overrides=overrides)
                cmd = [
                    sys.executable,
                    "-m",
                    "ecgcrl.train",
                    "--config",
                    str(config_path),
                    "--set",
                    f"train.seed={seed}",
                    "--set",
                    f"train.output_dir={out_dir}",
                ]
                if env_name:
                    for key, value in load_env_overrides(env_name).items():
                        cmd.extend(["--set", f"env.{key}={format_override_value(value)}"])
                if args.total_env_steps is not None:
                    cmd.extend(["--set", f"train.total_env_steps={int(args.total_env_steps)}"])
                for override in args.extra_set:
                    cmd.extend(["--set", override])
                pending_jobs.append(
                    {
                        "name": name,
                        "config_path": config_path,
                        "seed": seed,
                        "output_dir": str(out_dir),
                        "log_path": str(log_path),
                        "status": "pending",
                        "command": " ".join(str(part) for part in cmd),
                        "commit_hash": commit_hash,
                        "method_name": cfg.train.method_name,
                        "env_name": cfg.env.name,
                        "total_env_steps": cfg.train.total_env_steps,
                        "_command_args": cmd,
                    }
                )

    initial_rows = pending_jobs_list(pending_jobs, [], [])
    write_manifest_row(manifest_path, initial_rows)
    write_manifest_row(legacy_manifest_path, initial_rows)
    write_failure_manifest(failure_manifest_path, initial_rows)
    write_command_manifest(command_manifest_path, initial_rows)

    if args.dry_run:
        for job in pending_jobs:
            print(job["command"])
        return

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
            cmd = list(job["_command_args"])
            write_run_metadata(out_dir / "run_metadata.json", job)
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
            rows = pending_jobs_list(pending_jobs, running, finished)
            write_manifest_row(manifest_path, rows)
            write_manifest_row(legacy_manifest_path, rows)
            write_failure_manifest(failure_manifest_path, rows)
            write_command_manifest(command_manifest_path, rows)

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
            write_run_metadata(Path(str(job["output_dir"])) / "run_metadata.json", job)
            rows = pending_jobs_list(pending_jobs, still_running, finished)
            write_manifest_row(manifest_path, rows)
            write_manifest_row(legacy_manifest_path, rows)
            write_failure_manifest(failure_manifest_path, rows)
            write_command_manifest(command_manifest_path, rows)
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
