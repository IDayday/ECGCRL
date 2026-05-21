#!/usr/bin/env python
from __future__ import annotations

import argparse
import csv
import importlib.util
import inspect
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
from typing import Any

import numpy as np

from ecgcrl.config import EnvConfig
from ecgcrl.envs import make_env
from ecgcrl.envs.jaxgcrl_adapter import candidate_jaxgcrl_roots, find_jaxgcrl_root


DEFAULT_ENVS = ["point_reach", "arm_push_easy", "arm_push_hard", "ant_big_maze", "ant_u4_maze"]


def bool_str(value: Any) -> str:
    return "true" if bool(value) else "false"


def import_origin(module_name: str) -> str:
    spec = importlib.util.find_spec(module_name)
    if spec is None:
        return ""
    return str(spec.origin or "")


def pip_show(package: str) -> dict[str, str]:
    try:
        proc = subprocess.run(
            [sys.executable, "-m", "pip", "show", package],
            check=False,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
        )
    except Exception:
        return {}
    out: dict[str, str] = {}
    for line in proc.stdout.splitlines():
        if ":" in line:
            key, value = line.split(":", 1)
            out[key.strip().lower()] = value.strip()
    return out


def editable_detected(package: str, origin: str) -> bool:
    show = pip_show(package)
    editable = show.get("editable project location", "")
    if editable:
        return True
    direct = show.get("location", "")
    if origin and direct and Path(origin).resolve().is_relative_to(Path(direct).resolve()):
        return False
    return False


def traceback_summary(exc: BaseException) -> str:
    lines = traceback.format_exception_only(type(exc), exc)
    return " ".join(line.strip() for line in lines if line.strip())[:1200]


def format_signature(obj: Any, name: str) -> str:
    if not hasattr(obj, name):
        return ""
    try:
        return str(inspect.signature(getattr(obj, name)))
    except Exception:
        return "signature_unavailable"


def env_episode_settings(env_name: str, default_steps: int) -> tuple[int, float]:
    if env_name.startswith("ant"):
        return max(default_steps, 32), 0.5
    if env_name.startswith("arm_push"):
        return max(default_steps, 32), 0.1
    return default_steps, 0.08


def detect_third_party_scaling(repo_root: Path) -> tuple[bool, str]:
    path = repo_root / "third_party" / "scaling_crl_ours"
    if not path.exists():
        return False, ""
    has_jaxgcrl_pkg = (path / "jaxgcrl" / "envs").is_dir()
    has_scaled_envs = (path / "envs").is_dir()
    if has_jaxgcrl_pkg:
        note = "contains jaxgcrl/envs"
    elif has_scaled_envs:
        note = "contains scaled_crl envs but not jaxgcrl/envs checkout layout"
    else:
        note = "exists but env layout not recognized"
    return True, note


def check_env(env_name: str, requested_backend: str, episode_steps: int, repo_root: Path) -> dict[str, Any]:
    jaxgcrl_path = os.environ.get("JAXGCRL_PATH", "")
    jaxgcrl_path_exists = bool(jaxgcrl_path and Path(jaxgcrl_path).expanduser().exists())
    jaxgcrl_root = find_jaxgcrl_root()
    jaxgcrl_import = import_origin("jaxgcrl")
    ecgcrl_import = import_origin("ecgcrl")
    brax_import = import_origin("brax")
    mujoco_import = import_origin("mujoco")
    mjx_import = import_origin("mujoco.mjx")
    third_party_exists, third_party_note = detect_third_party_scaling(repo_root)
    candidate_roots = "|".join(str(p) for p in candidate_jaxgcrl_roots())
    steps, threshold = env_episode_settings(env_name, episode_steps)
    row: dict[str, Any] = {
        "env_name": env_name,
        "requested_backend": requested_backend,
        "selected_backend": "",
        "status": "backend_failed",
        "JAXGCRL_PATH": jaxgcrl_path,
        "JAXGCRL_PATH_exists": bool_str(jaxgcrl_path_exists),
        "jaxgcrl_path_exists": bool_str(jaxgcrl_path_exists),
        "jaxgcrl_root_detected": str(jaxgcrl_root or ""),
        "jaxgcrl_candidate_roots": candidate_roots,
        "jaxgcrl_editable_install_detected": bool_str(editable_detected("jaxgcrl", jaxgcrl_import)),
        "jaxgcrl_import_path": jaxgcrl_import,
        "ecgcrl_import_path": ecgcrl_import,
        "brax_installed": bool_str(bool(brax_import)),
        "brax_import_path": brax_import,
        "mujoco_installed": bool_str(bool(mujoco_import)),
        "mujoco_import_path": mujoco_import,
        "mjx_installed": bool_str(bool(mjx_import)),
        "mjx_available": bool_str(bool(mjx_import)),
        "mjx_import_path": mjx_import,
        "scaling_crl_path_exists": bool_str((repo_root / "third_party" / "scaling_crl_ours").exists()),
        "third_party_scaling_crl_exists": bool_str(third_party_exists),
        "third_party_scaling_crl_note": third_party_note,
        "obs_dim": "",
        "action_dim": "",
        "goal_dim": "",
        "reset_signature": "",
        "step_signature": "",
        "success_info_source": "",
        "distance_info_source": "",
        "vectorized_support": "false",
        "import_smoke_ok": "true",
        "env_creation_ok": "false",
        "reset_ok": "false",
        "one_step_ok": "false",
        "one_episode_ok": "false",
        "failure_traceback_summary": "",
        "fix_recommendation": "",
        "elapsed_sec": 0.0,
    }
    start = time.perf_counter()
    stage = "env_creation"
    try:
        cfg = EnvConfig(
            name=env_name,
            backend=requested_backend,
            episode_length=steps,
            max_episode_steps=steps,
            success_threshold=threshold,
            goal_threshold=threshold,
        )
        env = make_env(cfg, seed=0)
        row["selected_backend"] = cfg.backend
        row["env_creation_ok"] = "true"
        row["obs_dim"] = int(getattr(env, "obs_dim", -1))
        row["action_dim"] = int(getattr(env, "action_dim", -1))
        row["goal_dim"] = int(getattr(env, "goal_dim", -1))
        row["reset_signature"] = format_signature(env, "reset")
        row["step_signature"] = format_signature(env, "step")
        row["vectorized_support"] = bool_str(hasattr(env, "reset_batch") and hasattr(env, "step_batch"))
        stage = "reset"
        obs, goal = env.reset()
        rng = np.random.default_rng(0)
        info: dict[str, Any] = {}
        done = False
        row["reset_ok"] = "true"
        stage = "step"
        for _ in range(max(1, steps)):
            if hasattr(env, "action_space"):
                action = env.action_space.sample(rng)
            else:
                action = rng.uniform(-1.0, 1.0, size=(int(row["action_dim"]),)).astype(np.float32)
            obs, _reward, done, info = env.step(action)
            row["one_step_ok"] = "true"
            if done:
                break
        row["status"] = "ok"
        row["one_episode_ok"] = "true"
        row["success_info_source"] = "yes:info.success" if "success" in info else "unknown:threshold_fallback_or_missing"
        row["distance_info_source"] = "yes:info.distance" if "distance" in info else ("yes:env.distance" if hasattr(env, "distance") else "no")
        if row["vectorized_support"] == "true":
            stage = "vectorized"
            try:
                obs_b, goal_b = env.reset_batch(2)
                if hasattr(env, "action_space"):
                    action_b = np.stack([env.action_space.sample(rng), env.action_space.sample(rng)], axis=0)
                else:
                    action_b = rng.uniform(-1.0, 1.0, size=(2, int(row["action_dim"]))).astype(np.float32)
                env.step_batch(action_b)
                row["vectorized_support"] = "true"
            except Exception as exc:
                row["vectorized_support"] = f"declared_but_failed:{traceback_summary(exc)}"
    except Exception as exc:
        if stage == "reset":
            row["status"] = "reset_failed"
        elif stage == "step":
            row["status"] = "step_failed"
        else:
            row["status"] = "backend_failed"
        row["failure_traceback_summary"] = traceback_summary(exc)
        lower = row["failure_traceback_summary"].lower()
        if "jaxgcrl" in lower and "not found" in lower:
            row["fix_recommendation"] = "Set JAXGCRL_PATH to /root/remote/JaxGCRL or third_party/scaling_crl_ours."
        elif "mjx" in lower or "mujoco" in lower:
            row["fix_recommendation"] = "Check MuJoCo/MJX runtime compatibility for this environment."
        elif "semantic goal-conditioned adapter" in lower:
            row["fix_recommendation"] = "Add or repair a semantic adapter for this env/backend; do not fall back to point env."
        else:
            row["fix_recommendation"] = "Inspect failure_traceback_summary and rerun this env alone with a longer timeout."
    row["elapsed_sec"] = round(time.perf_counter() - start, 3)
    return row


def timeout_row(
    env_name: str,
    requested_backend: str,
    repo_root: Path,
    timeout_sec: int,
    stdout: str,
    stderr: str,
) -> dict[str, Any]:
    jaxgcrl_path = os.environ.get("JAXGCRL_PATH", "")
    jaxgcrl_root = find_jaxgcrl_root()
    third_party_exists, third_party_note = detect_third_party_scaling(repo_root)
    return {
        "env_name": env_name,
        "requested_backend": requested_backend,
        "selected_backend": "",
        "status": "backend_failed",
        "JAXGCRL_PATH": jaxgcrl_path,
        "JAXGCRL_PATH_exists": bool_str(bool(jaxgcrl_path and Path(jaxgcrl_path).expanduser().exists())),
        "jaxgcrl_path_exists": bool_str(bool(jaxgcrl_path and Path(jaxgcrl_path).expanduser().exists())),
        "jaxgcrl_root_detected": str(jaxgcrl_root or ""),
        "jaxgcrl_import_path": import_origin("jaxgcrl"),
        "ecgcrl_import_path": import_origin("ecgcrl"),
        "scaling_crl_path_exists": bool_str((repo_root / "third_party" / "scaling_crl_ours").exists()),
        "third_party_scaling_crl_exists": bool_str(third_party_exists),
        "third_party_scaling_crl_note": third_party_note,
        "brax_installed": bool_str(bool(import_origin("brax"))),
        "mujoco_installed": bool_str(bool(import_origin("mujoco"))),
        "mjx_available": bool_str(bool(import_origin("mujoco.mjx"))),
        "obs_dim": "",
        "action_dim": "",
        "goal_dim": "",
        "reset_signature": "",
        "step_signature": "",
        "success_info_source": "unknown",
        "distance_info_source": "unknown",
        "vectorized_support": "unknown",
        "import_smoke_ok": "unknown",
        "env_creation_ok": "false",
        "reset_ok": "false",
        "one_step_ok": "false",
        "one_episode_ok": "false",
        "failure_traceback_summary": (
            f"timeout_after_{timeout_sec}s stdout_tail={stdout[-500:]} stderr_tail={stderr[-500:]}"
        )[:1200],
        "fix_recommendation": "Run this env alone with longer BACKEND_TIMEOUT_SEC; if still blocked, inspect MJX/Brax compile/runtime.",
        "elapsed_sec": timeout_sec,
    }


def check_env_subprocess(
    env_name: str,
    requested_backend: str,
    episode_steps: int,
    repo_root: Path,
    timeout_sec: int,
) -> dict[str, Any]:
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--child-env",
        env_name,
        "--backend",
        requested_backend,
        "--episode-steps",
        str(episode_steps),
        "--reports-dir",
        str(repo_root / "reports" / "e2e_gap"),
    ]
    try:
        proc = subprocess.run(
            cmd,
            check=False,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=max(1, int(timeout_sec)),
            cwd=str(repo_root),
            env=os.environ.copy(),
        )
    except subprocess.TimeoutExpired as exc:
        return timeout_row(env_name, requested_backend, repo_root, timeout_sec, exc.stdout or "", exc.stderr or "")
    stdout = proc.stdout.strip()
    if proc.returncode == 0 and stdout:
        last = stdout.splitlines()[-1]
        try:
            return json.loads(last)
        except json.JSONDecodeError:
            pass
    row = timeout_row(env_name, requested_backend, repo_root, timeout_sec, proc.stdout, proc.stderr)
    row["status"] = "backend_failed"
    row["failure_traceback_summary"] = (
        f"child_returncode={proc.returncode} stdout_tail={proc.stdout[-500:]} stderr_tail={proc.stderr[-700:]}"
    )[:1200]
    row["fix_recommendation"] = "Child readiness process failed before emitting JSON; inspect stdout/stderr tails."
    return row


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fieldnames})


def write_report(path: Path, rows: list[dict[str, Any]]) -> None:
    lines = [
        "# Backend Readiness Phase 1.6",
        "",
        "## Summary",
        "",
        "| env | requested backend | selected backend | status | env creation | reset | one step | episode smoke | vectorized | blocker |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for row in rows:
        blocker = str(row.get("failure_traceback_summary", "")).replace("|", "/")
        lines.append(
            f"| {row.get('env_name', '')} | {row.get('requested_backend', '')} | {row.get('selected_backend', '')} | "
            f"{row.get('status', '')} | {row.get('env_creation_ok', '')} | {row.get('reset_ok', '')} | "
            f"{row.get('one_step_ok', '')} | {row.get('one_episode_ok', '')} | {row.get('vectorized_support', '')} | {blocker} |"
        )
    lines.extend(["", "## Runtime", ""])
    if rows:
        first = rows[0]
        lines.extend(
            [
                f"- Python: `{sys.executable}`",
                f"- JAXGCRL_PATH: `{first.get('JAXGCRL_PATH', '')}`",
                f"- JAXGCRL path exists: {first.get('jaxgcrl_path_exists', '')}",
                f"- JaxGCRL root detected: `{first.get('jaxgcrl_root_detected', '')}`",
                f"- JaxGCRL import path: `{first.get('jaxgcrl_import_path', '')}`",
                f"- ECGCRL import path: `{first.get('ecgcrl_import_path', '')}`",
                f"- Brax installed: {first.get('brax_installed', '')}",
                f"- MuJoCo installed: {first.get('mujoco_installed', '')}",
                f"- MJX installed: {first.get('mjx_installed', '')}",
                f"- third_party/scaling_crl_ours: {first.get('third_party_scaling_crl_note', '')}",
            ]
        )
    arm_ok = any(row.get("env_name") == "arm_push_easy" and row.get("env_creation_ok") == "true" for row in rows)
    ant_ok = any(row.get("env_name") == "ant_big_maze" and row.get("env_creation_ok") == "true" for row in rows)
    lines.extend(
        [
            "",
            "## Gate",
            "",
            f"- arm_push_easy env creation ok: {'yes' if arm_ok else 'no'}",
            f"- ant_big_maze env creation ok: {'yes' if ant_ok else 'no'}",
            "- Stage A training may start only if backend readiness and throughput gates pass.",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--env", action="append", default=[], help="Environment to check; may be repeated.")
    parser.add_argument("--backend", type=str, default="auto")
    parser.add_argument("--episode-steps", type=int, default=16)
    parser.add_argument("--reports-dir", type=str, default="reports/e2e_gap")
    parser.add_argument("--timeout-sec", type=int, default=120)
    parser.add_argument("--child-env", type=str, default="", help=argparse.SUPPRESS)
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[2]
    if args.child_env:
        print(json.dumps(check_env(args.child_env, args.backend, args.episode_steps, repo_root), ensure_ascii=False))
        return
    envs = args.env or DEFAULT_ENVS
    rows = [
        check_env_subprocess(env_name, args.backend, args.episode_steps, repo_root, args.timeout_sec)
        for env_name in envs
    ]
    reports_dir = Path(args.reports_dir)
    write_csv(reports_dir / "backend_readiness_phase16.csv", rows)
    write_report(reports_dir / "backend_readiness_phase16.md", rows)
    (reports_dir / "backend_readiness_phase16.json").write_text(json.dumps({"rows": rows}, indent=2), encoding="utf-8")
    print(
        f"rows={len(rows)} report={reports_dir / 'backend_readiness_phase16.md'} "
        f"csv={reports_dir / 'backend_readiness_phase16.csv'}"
    )


if __name__ == "__main__":
    main()
