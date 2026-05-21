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


def root_cause_from_text(text: str) -> str:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        return ""
    for needle in [
        "ValueError: Unknown or unavailable environment",
        "RuntimeError: JaxGCRL source checkout not found",
        "JaxGCRL source checkout not found",
        "jaxgcrl unavailable",
        "No module named",
        "ModuleNotFoundError",
        "ImportError",
    ]:
        for line in lines:
            if needle in line:
                return line[:1200]
    return lines[-1][:1200]


def read_stderr_for_status(path: Path) -> str:
    candidates = []
    if path.name.endswith("_status.json"):
        candidates.append(path.with_name(path.name.replace("_status.json", "_stderr.log")))
    if path.name == "train_status.json":
        candidates.append(path.parent / "stderr.log")
    for candidate in candidates:
        if candidate.exists():
            return candidate.read_text(encoding="utf-8", errors="replace")
    return ""


def classify_status(status: str, root_cause: str, *, run_completed: bool = False) -> str:
    if run_completed:
        return "throughput_measured"
    if status == "diagnostics_missing":
        return "diagnostics_missing"
    lower = root_cause.lower()
    if (
        "unknown or unavailable environment" in lower
        or "jaxgcrl source checkout not found" in lower
        or "jaxgcrl unavailable" in lower
        or "semantic goal-conditioned adapter" in lower
    ):
        return "backend_failed"
    if status in {"failed", "missing_summary"}:
        return "train_failed"
    return status or "unknown"


def diagnostics_hooks_present_from_notes(notes: str) -> str:
    if "diagnostics_hooks=True" in notes or "diagnostics_hooks=true" in notes:
        return "true"
    if "diagnostics_hooks=False" in notes or "diagnostics_hooks=false" in notes:
        return "false"
    return ""


def base_runtime_fields(payload: dict[str, Any] | None = None) -> dict[str, Any]:
    payload = payload or {}
    jaxgcrl_path = payload.get("jaxgcrl_path", payload.get("JAXGCRL_PATH", ""))
    if not jaxgcrl_path:
        import os

        jaxgcrl_path = os.environ.get("JAXGCRL_PATH", "")
    return {
        "jaxgcrl_path": jaxgcrl_path,
        "jaxgcrl_path_exists": bool(Path(str(jaxgcrl_path)).expanduser().exists()) if jaxgcrl_path else False,
        "selected_backend": payload.get("selected_backend", ""),
    }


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
        diagnostics = bool(diagnostics)
        diag_dir = run_dir / "diagnostics"
        diagnostics_artifact_ok = (
            not diagnostics
            or (diag_dir / "diagnostics_summary.json").exists()
            or (diag_dir / "score_bins.csv").exists()
            or (diag_dir / "support_metrics.jsonl").exists()
        )
        runtime = base_runtime_fields(marker)
        status = "throughput_measured" if diagnostics_artifact_ok else "diagnostics_missing"
        rows.append(
            {
                "env": marker.get("env", summary.get("env_name", "")),
                "path": marker.get("path", "standard"),
                "diagnostics": str(diagnostics).lower(),
                "num_envs": to_int(summary.get("rollout_envs", marker.get("num_envs", 1)), 1),
                "steps": to_int(summary.get("completed_env_steps", summary.get("env_step", marker.get("steps", 0))), 0),
                "env_steps_per_sec": to_float(summary.get("env_steps_per_sec", summary.get("time/env_steps_per_sec"))),
                "updates_per_sec": to_float(summary.get("updates_per_sec", summary.get("time/updates_per_sec"))),
                "status": status,
                "notes": marker.get("notes", str(run_dir)) if diagnostics_artifact_ok else "training completed but diagnostics artifacts missing",
                "run_dir": str(run_dir),
                "jaxgcrl_path": runtime["jaxgcrl_path"],
                "jaxgcrl_path_exists": runtime["jaxgcrl_path_exists"],
                "selected_backend": runtime["selected_backend"],
                "backend_error_summary": "",
                "diagnostics_hooks_present": "",
                "run_completed": True,
            }
        )
    return rows


def collect_status_rows(root: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in sorted(root.glob("**/*_status.json")):
        if path.name == "artifact_status.json":
            continue
        payload = read_json(path)
        if not payload:
            continue
        stderr_text = read_stderr_for_status(path)
        root_cause = payload.get("backend_error_summary") or root_cause_from_text(stderr_text)
        notes = payload.get("notes", "")
        status = payload.get("status", "unknown")
        hooks = payload.get("diagnostics_hooks_present", diagnostics_hooks_present_from_notes(str(notes)))
        classified = classify_status(status, str(root_cause), run_completed=False)
        runtime = base_runtime_fields(payload)
        rows.append(
            {
                "env": payload.get("env", ""),
                "path": payload.get("path", ""),
                "diagnostics": str(payload.get("diagnostics", "")).lower(),
                "num_envs": int(payload.get("num_envs", 1) or 1),
                "steps": int(payload.get("steps", 0) or 0),
                "env_steps_per_sec": to_float(payload.get("env_steps_per_sec")),
                "updates_per_sec": to_float(payload.get("updates_per_sec")),
                "status": classified,
                "notes": notes,
                "run_dir": str(path),
                "jaxgcrl_path": runtime["jaxgcrl_path"],
                "jaxgcrl_path_exists": runtime["jaxgcrl_path_exists"],
                "selected_backend": runtime["selected_backend"],
                "backend_error_summary": root_cause,
                "diagnostics_hooks_present": hooks,
                "run_completed": False,
            }
        )
    return rows


def collect_marker_only_rows(root: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for marker_path in sorted(root.glob("**/throughput_case.json")):
        run_dir = marker_path.parent
        if (run_dir / "summary.csv").exists() or (run_dir / "train_status.json").exists():
            continue
        marker = read_json(marker_path)
        if not marker:
            continue
        runtime = base_runtime_fields(marker)
        rows.append(
            {
                "env": marker.get("env", ""),
                "path": marker.get("path", ""),
                "diagnostics": str(bool(marker.get("diagnostics", False))).lower(),
                "num_envs": int(marker.get("num_envs", 1) or 1),
                "steps": int(marker.get("steps", 0) or 0),
                "env_steps_per_sec": float("nan"),
                "updates_per_sec": float("nan"),
                "status": "train_failed",
                "notes": f"marker exists but no summary/status in {run_dir}",
                "run_dir": str(run_dir),
                "jaxgcrl_path": runtime["jaxgcrl_path"],
                "jaxgcrl_path_exists": runtime["jaxgcrl_path_exists"],
                "selected_backend": runtime["selected_backend"],
                "backend_error_summary": "",
                "diagnostics_hooks_present": "",
                "run_completed": False,
            }
        )
    return rows


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fieldnames = [
        "env",
        "path",
        "diagnostics",
        "num_envs",
        "steps",
        "env_steps_per_sec",
        "updates_per_sec",
        "status",
        "jaxgcrl_path",
        "jaxgcrl_path_exists",
        "selected_backend",
        "backend_error_summary",
        "diagnostics_hooks_present",
        "run_completed",
        "notes",
        "run_dir",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fieldnames})


def fmt_float(value: Any) -> str:
    x = to_float(value)
    return f"{x:.4g}" if math.isfinite(x) else "N/A"


def backend_env_ok(reports_dir: Path, env_name: str) -> bool:
    payload = read_json(reports_dir / "backend_readiness_phase16.json")
    for row in payload.get("rows", []):
        if row.get("env_name") == env_name and str(row.get("status", "")).lower() == "ok":
            return True
    for row in read_csv(reports_dir / "backend_readiness_phase16.csv"):
        if row.get("env_name") == env_name and str(row.get("status", "")).lower() == "ok":
            return True
    return False


def bridge_decisions(rows: list[dict[str, Any]], repo_root: Path, reports_dir: Path) -> dict[str, str]:
    selected_fast_paths = {"fast_jaxgcrl", "fast_jaxgcrl_vectorized", "selected_fast", "standard_vectorized"}
    arm_selected_diag = [
        r
        for r in rows
        if r.get("env") == "arm_push_easy"
        and str(r.get("diagnostics")).lower() == "true"
        and r.get("status") == "throughput_measured"
        and r.get("path") in selected_fast_paths
    ]
    arm_any_diag = [
        r
        for r in rows
        if r.get("env") == "arm_push_easy"
        and str(r.get("diagnostics")).lower() == "true"
        and r.get("status") == "throughput_measured"
    ]
    arm_selected_speed = max(
        [to_float(r.get("env_steps_per_sec")) for r in arm_selected_diag if math.isfinite(to_float(r.get("env_steps_per_sec")))]
        or [float("nan")]
    )
    arm_any_diag_speed = max(
        [to_float(r.get("env_steps_per_sec")) for r in arm_any_diag if math.isfinite(to_float(r.get("env_steps_per_sec")))]
        or [float("nan")]
    )
    ant_create = [r for r in rows if r.get("env") == "ant_big_maze" and r.get("path") == "env_creation"]
    ant_backend_ok = backend_env_ok(reports_dir, "ant_big_maze")
    vector_rows = [r for r in rows if "vectorized" in str(r.get("path", ""))]
    fast_file = repo_root / "ecgcrl" / "fast_jaxgcrl.py"
    fast_text = fast_file.read_text(encoding="utf-8") if fast_file.exists() else ""
    fast_has_diagnostics = "enable_e2e_diagnostics" in fast_text and "score_action_proxy_gap" in fast_text
    backend_failed = any(r.get("status") == "backend_failed" for r in rows if r.get("env") in {"arm_push_easy", "ant_big_maze"})
    selected_fast_missing = not fast_has_diagnostics or any(
        r.get("path") == "fast_jaxgcrl" and r.get("status") == "diagnostics_missing" for r in rows
    )
    diag_missing = any(
        r.get("status") == "diagnostics_missing"
        and r.get("env") in {"point_reach", "arm_push_easy", "ant_big_maze"}
        and str(r.get("diagnostics")).lower() == "true"
        for r in rows
    )
    if backend_failed:
        stage = "HOLD"
        action = "fix backend"
    elif diag_missing:
        stage = "HOLD"
        action = "fix diagnostics artifacts"
    elif selected_fast_missing:
        stage = "HOLD"
        action = "port diagnostics hooks"
    elif not math.isfinite(arm_selected_speed) or arm_selected_speed < 20.0:
        stage = "HOLD"
        action = "vectorize/fast path"
    else:
        stage = "GO"
        action = "run Stage A 100k"
    return {
        "stageA_100k": stage,
        "stageA_100k_action": action,
        "need_backend_fix": "YES" if backend_failed else "NO",
        "need_fast_vectorized_diagnostics": "YES"
        if selected_fast_missing or diag_missing or not math.isfinite(arm_selected_speed) or arm_selected_speed < 20.0
        else "NO",
        "arm_push_diag_speed": fmt_float(arm_any_diag_speed),
        "arm_push_selected_fast_diag_speed": fmt_float(arm_selected_speed),
        "arm_push_vectorized_diag_speed": fmt_float(arm_selected_speed),
        "ant_big_maze_env": "ok"
        if ant_backend_ok or any(r.get("status") in {"ok", "throughput_measured"} for r in ant_create)
        else "missing_or_failed",
        "topology_conclusions": "allowed"
        if ant_backend_ok or any(r.get("status") in {"ok", "throughput_measured"} for r in ant_create)
        else "blocked",
        "vectorized_adapter": "supported" if any(r.get("status") == "throughput_measured" and int(r.get("num_envs", 1)) > 1 for r in vector_rows) else "non-vectorized bottleneck or untested",
        "fast_path_diagnostics": "present" if fast_has_diagnostics else "missing",
        "diagnostics_artifacts": "missing" if diag_missing else "present_or_not_requested",
    }


def write_report(path: Path, rows: list[dict[str, Any]], decisions: dict[str, str]) -> None:
    lines = [
        "# Throughput / Protocol Bridge",
        "",
        "## Benchmark Table",
        "",
        "| env | path | diagnostics | num_envs | steps | env_steps_per_sec | updates_per_sec | status | backend_error_summary | diagnostics_hooks_present | notes |",
        "|---|---|---|---:|---:|---:|---:|---|---|---|---|",
    ]
    for row in rows:
        lines.append(
                "| {env} | {path_} | {diag} | {num_envs} | {steps} | {eps} | {ups} | {status} | {backend} | {hooks} | {notes} |".format(
                env=row.get("env", ""),
                path_=row.get("path", ""),
                diag=row.get("diagnostics", ""),
                num_envs=row.get("num_envs", ""),
                steps=row.get("steps", ""),
                eps=fmt_float(row.get("env_steps_per_sec")),
                ups=fmt_float(row.get("updates_per_sec")),
                status=row.get("status", ""),
                backend=str(row.get("backend_error_summary", "")).replace("|", "/"),
                hooks=row.get("diagnostics_hooks_present", ""),
                notes=str(row.get("notes", "")).replace("|", "/"),
            )
        )
    lines.extend(
        [
            "",
            "## Gate Decisions",
            "",
            f"- Stage A 100k: {decisions['stageA_100k']}.",
            f"- Stage A 100k action: {decisions['stageA_100k_action']}.",
            f"- Need backend fix: {decisions['need_backend_fix']}.",
            f"- Need fast/vectorized diagnostics: {decisions['need_fast_vectorized_diagnostics']}.",
            f"- arm_push_easy standard diagnostics speed: {decisions['arm_push_diag_speed']} env steps/sec.",
            f"- arm_push_easy selected fast diagnostics speed: {decisions['arm_push_selected_fast_diag_speed']} env steps/sec.",
            f"- arm_push_easy vectorized diagnostics speed: {decisions['arm_push_vectorized_diag_speed']} env steps/sec.",
            f"- ant_big_maze env creation: {decisions['ant_big_maze_env']}.",
            f"- topology conclusions: {decisions['topology_conclusions']}.",
            f"- vectorized adapter: {decisions['vectorized_adapter']}.",
            f"- fast path diagnostics: {decisions['fast_path_diagnostics']}.",
            f"- diagnostics artifacts: {decisions['diagnostics_artifacts']}.",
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
    rows = collect_train_rows(root) + collect_status_rows(root) + collect_marker_only_rows(root)
    rows.sort(key=lambda r: (str(r.get("env", "")), str(r.get("path", "")), str(r.get("diagnostics", "")), str(r.get("run_dir", ""))))
    reports_dir = Path(args.reports_dir)
    decisions = bridge_decisions(rows, repo_root, reports_dir)
    write_csv(reports_dir / "throughput_protocol_bridge.csv", rows)
    write_report(reports_dir / "throughput_protocol_bridge.md", rows, decisions)
    (reports_dir / "throughput_protocol_bridge_decisions.json").write_text(json.dumps(decisions, indent=2), encoding="utf-8")
    print(f"rows={len(rows)} report={reports_dir / 'throughput_protocol_bridge.md'} stageA_100k={decisions['stageA_100k']}")


if __name__ == "__main__":
    main()
