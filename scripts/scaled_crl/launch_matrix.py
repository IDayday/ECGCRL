#!/usr/bin/env python3
"""Launch Scaled CRL experiment matrices with per-run manifests."""

from __future__ import annotations

import argparse
import itertools
import os
import re
import shlex
import subprocess
import time
from pathlib import Path
from typing import Dict, List

from common import git_hash, pid_running, read_csv_rows, read_pid, tail, utcish_now, write_csv_rows


def split_csv(value: str) -> List[str]:
    return [x.strip() for x in value.split(",") if x.strip()]


def method_depth(method: str, default_depth: int) -> int:
    for token in method.split("_"):
        if token.upper().startswith("D") and token[1:].isdigit():
            return int(token[1:])
    return default_depth


def method_algo_flags(method: str) -> List[str]:
    """Maps manifest method labels onto the config flags used by scaling_crl_ours."""
    lower = method.lower()
    if lower.startswith("upstream"):
        return []
    if "e4" in lower or "calibration" in lower:
        return [
            "--algo-method",
            "ScaledCRL_E4_calibration",
            "--algo-enable-evidence-lower-bound",
            "--algo-enable-weak-negatives",
            "--algo-use-policy-score-head",
            "--algo-actor-uses-policy-score",
            "--no-algo-actor-uses-evidence-score",
            "--algo-enable-action-anchor",
            "--algo-enable-online-calibration",
            "--algo-enable-extra-diagnostics",
        ]
    if "e3" in lower or "anchor" in lower:
        return [
            "--algo-method",
            "ScaledCRL_E3_anchor",
            "--algo-enable-evidence-lower-bound",
            "--algo-enable-weak-negatives",
            "--algo-use-policy-score-head",
            "--algo-actor-uses-policy-score",
            "--no-algo-actor-uses-evidence-score",
            "--algo-enable-action-anchor",
            "--algo-enable-extra-diagnostics",
        ]
    if "e2" in lower or "policy_score" in lower:
        return [
            "--algo-method",
            "ScaledCRL_E2_policy_score",
            "--algo-enable-evidence-lower-bound",
            "--algo-enable-weak-negatives",
            "--algo-use-policy-score-head",
            "--algo-actor-uses-policy-score",
            "--no-algo-actor-uses-evidence-score",
            "--algo-enable-extra-diagnostics",
        ]
    if "e1" in lower or "evidence" in lower:
        return [
            "--algo-method",
            "ScaledCRL_E1_evidence",
            "--algo-enable-evidence-lower-bound",
            "--algo-enable-weak-negatives",
            "--algo-enable-extra-diagnostics",
        ]
    return [
        "--algo-method",
        "ScaledCRL_base",
        "--algo-enable-extra-diagnostics",
    ]


def build_command(args: argparse.Namespace, run_dir: Path, env: str, method: str, seed: int, cuda_visible_devices: str) -> str:
    depth = method_depth(method, args.depth)
    python_bin = args.python_bin
    cmd = [
        "PYTHONDONTWRITEBYTECODE=1",
        f"CUDA_VISIBLE_DEVICES={cuda_visible_devices}",
        "XLA_PYTHON_CLIENT_PREALLOCATE=false",
        "MUJOCO_GL=egl",
        shlex.quote(python_bin),
        "train.py",
        "--env-id",
        env,
        "--eval-env-id",
        env,
        "--seed",
        str(seed),
        "--total-env-steps",
        str(args.total_env_steps),
        "--num-epochs",
        str(args.num_epochs),
        "--num-envs",
        str(args.num_envs),
        "--num-eval-envs",
        str(args.num_eval_envs),
        "--min-replay-size",
        str(args.min_replay_size),
        "--max-replay-size",
        str(args.max_replay_size),
        "--batch-size",
        str(args.batch_size),
        "--num-sgd-batches-per-training-step",
        str(args.num_sgd_batches_per_training_step),
        "--actor-depth",
        str(depth),
        "--critic-depth",
        str(depth),
        "--actor-skip-connections",
        str(args.actor_skip_connections),
        "--critic-skip-connections",
        str(args.critic_skip_connections),
        "--wandb-mode",
        args.wandb_mode,
        "--wandb-dir",
        str(run_dir),
        "--wandb-project-name",
        args.wandb_project_name,
        "--wandb-group",
        args.wandb_group or method,
        "--no-capture-vis",
        "--vis-length",
        str(args.vis_length),
        "--save-buffer",
        "0",
    ]
    cmd.extend(method_algo_flags(method))
    for extra in args.extra_arg:
        cmd.append(extra)
    return " ".join(shlex.quote(x) if " " in x else x for x in cmd)


def write_failure(results_dir: Path, row: Dict[str, object], reason: str) -> None:
    path = results_dir / "failure_manifest.csv"
    rows = read_csv_rows(path)
    run_dir = Path(str(row["run_dir"]))
    tail_path = run_dir / "stderr_tail_launcher.txt"
    tail_path.write_text(tail(run_dir / "stderr.log", 100) + "\n")
    cmd = Path(str(row["command_file"])).read_text(errors="replace").strip().replace(",", ";")
    rows.append(
        {
            "run_id": row["run_id"],
            "method": row["method"],
            "env": row["env"],
            "seed": row["seed"],
            "total_env_steps": row["total_env_steps"],
            "stage": "launcher",
            "status": "failed",
            "exit_code": row.get("exit_code", ""),
            "reason": reason,
            "min_repro_command": cmd,
            "stderr_tail_path": str(tail_path),
        }
    )
    write_csv_rows(
        path,
        rows,
        ["run_id", "method", "env", "seed", "total_env_steps", "stage", "status", "exit_code", "reason", "min_repro_command", "stderr_tail_path"],
    )


def completed_by_log(run_dir: Path) -> bool:
    stdout = run_dir / "stdout.log"
    if not stdout.exists():
        return False
    text = stdout.read_text(errors="replace")
    matches = re.findall(r"epoch\s+(\d+)\s+out of\s+(\d+)\s+complete", text)
    if not matches:
        return False
    last_epoch, total_epochs = matches[-1]
    return int(last_epoch) >= int(total_epochs) - 1


def refresh_existing_running(
    rows: List[Dict[str, object]],
    manifest_path: Path,
    results_dir: Path,
) -> int:
    live = 0
    changed = False
    for row in rows:
        if row.get("status") != "running":
            continue
        run_dir = Path(str(row["run_dir"]))
        pid = read_pid(run_dir)
        if pid_running(pid or -1):
            live += 1
            continue
        if completed_by_log(run_dir):
            row["status"] = "completed"
            row["exit_code"] = row.get("exit_code") or 0
        else:
            row["status"] = "failed"
            row["exit_code"] = row.get("exit_code") or "process_died"
            write_failure(results_dir, row, "process died before final epoch")
        row["end_time"] = row.get("end_time") or utcish_now()
        changed = True
    if changed and rows:
        write_csv_rows(manifest_path, rows, rows[0].keys())
    return live


def reap_finished(
    running: List[Dict[str, object]],
    rows: List[Dict[str, object]],
    manifest_path: Path,
    results_dir: Path,
) -> None:
    for item in list(running):
        proc = item["proc"]
        assert isinstance(proc, subprocess.Popen)
        code = proc.poll()
        if code is None:
            continue
        row = item["row"]
        assert isinstance(row, dict)
        run_dir = Path(str(row["run_dir"]))
        row["status"] = "completed" if code == 0 or completed_by_log(run_dir) else "failed"
        row["exit_code"] = code
        row["end_time"] = utcish_now()
        if row["status"] == "failed":
            write_failure(results_dir, row, "train.py exited nonzero")
        running.remove(item)
    if rows:
        write_csv_rows(manifest_path, rows, rows[0].keys())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_dir", required=True)
    parser.add_argument("--code_dir", default="third_party/scaling_crl_upstream")
    parser.add_argument("--upstream_code_dir", default="third_party/scaling_crl_upstream")
    parser.add_argument("--python_bin", default="/root/anaconda3/envs/scaling-crl/bin/python")
    parser.add_argument("--envs", default="arm_push_easy")
    parser.add_argument("--methods", default="Upstream_ScaledCRL_D4")
    parser.add_argument("--seeds", default="0")
    parser.add_argument("--total_env_steps", type=int, default=100000)
    parser.add_argument("--depth", type=int, default=4)
    parser.add_argument("--num_epochs", type=int, default=4)
    parser.add_argument("--num_envs", type=int, default=64)
    parser.add_argument("--num_eval_envs", type=int, default=16)
    parser.add_argument("--min_replay_size", type=int, default=1000)
    parser.add_argument("--max_replay_size", type=int, default=2000)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--num_sgd_batches_per_training_step", type=int, default=16)
    parser.add_argument("--actor_skip_connections", type=int, default=0)
    parser.add_argument("--critic_skip_connections", type=int, default=0)
    parser.add_argument("--wandb_mode", default="offline")
    parser.add_argument("--wandb_project_name", default="scaled_crl")
    parser.add_argument("--wandb_group", default="")
    parser.add_argument("--vis_length", type=int, default=100)
    parser.add_argument("--cuda_visible_devices", default="0")
    parser.add_argument("--cuda_device_pool", default="")
    parser.add_argument("--extra_arg", action="append", default=[])
    parser.add_argument("--dry_run", action="store_true")
    parser.add_argument("--background", action="store_true")
    parser.add_argument("--max_parallel", type=int, default=1)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    results_dir = Path(args.results_dir).resolve()
    code_dir = Path(args.code_dir).resolve()
    upstream_code_dir = Path(args.upstream_code_dir).resolve()
    results_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = results_dir / "run_manifest.csv"
    failure_path = results_dir / "failure_manifest.csv"
    existing = {row["run_id"]: row for row in read_csv_rows(manifest_path)}
    rows: List[Dict[str, object]] = []
    commands: List[str] = []
    planned_run_ids = set()
    cuda_pool = split_csv(args.cuda_device_pool) if args.cuda_device_pool else [args.cuda_visible_devices]
    for run_index, (env, method, seed_text) in enumerate(itertools.product(split_csv(args.envs), split_csv(args.methods), split_csv(args.seeds))):
        seed = int(seed_text)
        depth = method_depth(method, args.depth)
        run_id = f"{method}_{env}_seed{seed}_{args.total_env_steps}".replace("/", "_")
        planned_run_ids.add(run_id)
        run_dir = results_dir / run_id
        command_file = run_dir / "command.txt"
        existing_row = existing.get(run_id, {})
        status = existing_row.get("status", "pending")
        if args.resume and status == "completed":
            rows.append(existing[run_id])
            continue
        cuda_for_run = cuda_pool[run_index % len(cuda_pool)]
        run_code_dir = upstream_code_dir if method.lower().startswith("upstream") else code_dir
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "runs").mkdir(exist_ok=True)
        cmd = build_command(args, run_dir, env, method, seed, cuda_for_run)
        command_file.write_text(cmd + "\n")
        (run_dir / "config.resolved.yaml").write_text(
            "\n".join(
                [
                    f"method: {method}",
                    f"env_id: {env}",
                    f"eval_env_id: {env}",
                    f"seed: {seed}",
                    f"total_env_steps: {args.total_env_steps}",
                    f"num_epochs: {args.num_epochs}",
                    f"num_envs: {args.num_envs}",
                    f"num_eval_envs: {args.num_eval_envs}",
                    f"min_replay_size: {args.min_replay_size}",
                    f"max_replay_size: {args.max_replay_size}",
                    f"batch_size: {args.batch_size}",
                    f"num_sgd_batches_per_training_step: {args.num_sgd_batches_per_training_step}",
                    f"actor_depth: {depth}",
                    f"critic_depth: {depth}",
                    f"cuda_visible_devices: {cuda_for_run}",
                    f"code_dir: {run_code_dir}",
                    f"git_hash: {git_hash(run_code_dir)}",
                ]
            )
            + "\n"
        )
        commands.append(f"[{run_id}]\n{cmd}")
        rows.append(
            {
                "run_id": run_id,
                "method": method,
                "env": env,
                "seed": seed,
                "total_env_steps": args.total_env_steps,
                "actor_depth": depth,
                "critic_depth": depth,
                "cuda_visible_devices": cuda_for_run,
                "code_dir": str(run_code_dir),
                "status": status,
                "run_dir": str(run_dir),
                "command_file": str(command_file),
                "start_time": existing_row.get("start_time", ""),
                "end_time": existing_row.get("end_time", ""),
                "exit_code": existing_row.get("exit_code", ""),
            }
        )
    for run_id, row in existing.items():
        if run_id not in planned_run_ids:
            rows.append(row)
    write_csv_rows(
        manifest_path,
        rows,
        [
            "run_id",
            "method",
            "env",
            "seed",
            "total_env_steps",
            "actor_depth",
            "critic_depth",
            "cuda_visible_devices",
            "code_dir",
            "status",
            "run_dir",
            "command_file",
            "start_time",
            "end_time",
            "exit_code",
        ],
    )
    if not failure_path.exists():
        write_csv_rows(
            failure_path,
            [],
            ["run_id", "method", "env", "seed", "total_env_steps", "stage", "status", "exit_code", "reason", "min_repro_command", "stderr_tail_path"],
        )
    (results_dir / "dry_run_commands.txt").write_text("\n\n".join(commands) + ("\n" if commands else ""))
    if args.dry_run:
        print((results_dir / "dry_run_commands.txt").read_text())
        return

    running: List[Dict[str, object]] = []
    for row in rows:
        if row.get("status") in {"completed", "failed"}:
            continue
        live_pid = read_pid(Path(str(row["run_dir"])))
        if pid_running(live_pid or -1):
            row["status"] = "running"
            row["start_time"] = row.get("start_time") or utcish_now()
            continue
        run_dir = Path(str(row["run_dir"]))
        while len(running) + refresh_existing_running(rows, manifest_path, results_dir) >= args.max_parallel:
            reap_finished(running, rows, manifest_path, results_dir)
            time.sleep(5)
        if row.get("status") in {"completed", "failed"}:
            continue
        live_pid = read_pid(Path(str(row["run_dir"])))
        if pid_running(live_pid or -1):
            row["status"] = "running"
            row["start_time"] = row.get("start_time") or utcish_now()
            continue
        stdout = (run_dir / "stdout.log").open("w")
        stderr = (run_dir / "stderr.log").open("w")
        row["status"] = "running"
        row["start_time"] = utcish_now()
        write_csv_rows(manifest_path, rows, rows[0].keys())
        proc = subprocess.Popen(
            ["bash", str(row["command_file"])],
            cwd=str(row.get("code_dir") or code_dir),
            stdout=stdout,
            stderr=stderr,
            start_new_session=args.background,
        )
        (run_dir / "pid.txt").write_text(str(proc.pid) + "\n")
        running.append({"proc": proc, "row": row})
    while running:
        reap_finished(running, rows, manifest_path, results_dir)
        if running:
            time.sleep(5)


if __name__ == "__main__":
    main()
