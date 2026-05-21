#!/usr/bin/env python
from __future__ import annotations

import argparse
import csv
import json
import math
import subprocess
import time
from pathlib import Path
from typing import Any


HYPOTHESES = [
    "protocol/scale/backend",
    "actor extraction/support mismatch",
    "manipulation contact execution",
    "coverage/frontier",
    "topology/stitching",
]


def read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with open(path, "r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def append_jsonl(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(payload, ensure_ascii=False) + "\n")


def to_float(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def git_status_short(repo_root: Path) -> list[str]:
    proc = subprocess.run(
        ["git", "status", "--short"],
        cwd=repo_root,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
        check=False,
    )
    return [line for line in proc.stdout.splitlines() if line.strip()]


def summarize_backend(reports_dir: Path) -> dict[str, Any]:
    rows = read_json(reports_dir / "backend_readiness_phase16.json").get("rows") or read_csv(
        reports_dir / "backend_readiness_phase16.csv"
    )
    by_env = {str(r.get("env_name", "")): r for r in rows}
    arm = by_env.get("arm_push_easy", {})
    ant = by_env.get("ant_big_maze", {})
    return {
        "rows": rows,
        "arm_push_easy_ok": str(arm.get("status", "")).lower() == "ok",
        "ant_big_maze_ok": str(ant.get("status", "")).lower() == "ok",
        "arm_push_easy_status": arm.get("status", "missing"),
        "ant_big_maze_status": ant.get("status", "missing"),
        "arm_push_easy_blocker": arm.get("failure_traceback_summary", ""),
        "ant_big_maze_blocker": ant.get("failure_traceback_summary", ""),
    }


def classify(backend: dict[str, Any], throughput: dict[str, Any], stage: dict[str, Any]) -> str:
    if not backend.get("arm_push_easy_ok") or not backend.get("ant_big_maze_ok"):
        return "protocol/scale/backend"
    if str(throughput.get("stageA_100k", "HOLD")).upper() != "GO":
        return "protocol/scale/backend"
    if int(stage.get("included_stageA_runs", 0) or 0) <= 0:
        return "inconclusive"
    raw = str(stage.get("main_problem_classification", "inconclusive")).split(":", 1)[0]
    if raw.startswith("protocol/scale"):
        return "protocol/scale/backend"
    return raw


def gates_from_inputs(backend: dict[str, Any], throughput: dict[str, Any], stage: dict[str, Any]) -> dict[str, str]:
    backend_ok = bool(backend.get("arm_push_easy_ok") and backend.get("ant_big_maze_ok"))
    throughput_go = str(throughput.get("stageA_100k", "HOLD")).upper() == "GO"
    stage100 = "GO" if backend_ok and throughput_go else "HOLD"
    included = int(stage.get("included_stageA_runs", 0) or 0)
    return {
        "StageA_100k": stage100,
        "StageA_1M": "HOLD" if included < 2 else "GO",
        "PhaseB": "GO" if bool(stage.get("phaseB_go", False)) else "NO-GO",
        "SCActor": "NO-GO",
        "XHead": "NO-GO",
        "CoveragePivot": "GO" if bool(stage.get("object_candidates_trivial", False)) else "NO-GO",
        "TopologyPivot": "NO-GO",
    }


def hypothesis_ranking(classification: str) -> list[dict[str, str]]:
    strengths = {h: "low" for h in HYPOTHESES}
    if classification == "protocol/scale/backend":
        strengths["protocol/scale/backend"] = "high"
    elif classification in strengths:
        strengths[classification] = "medium"
    else:
        strengths["protocol/scale/backend"] = "medium"
    return [
        {
            "hypothesis": h,
            "probability/strength": strengths[h],
            "evidence": "current gate/artifact state",
            "next_test": "smallest gated experiment",
        }
        for h in HYPOTHESES
    ]


def evidence_row(rows: list[dict[str, str]], env: str) -> dict[str, str]:
    candidates = [r for r in rows if r.get("env_name") == env and r.get("artifact_group") == "included_stageA_runs"]
    if not candidates:
        candidates = [r for r in rows if r.get("env_name") == env]
    indexed = list(enumerate(candidates))
    indexed.sort(key=lambda item: (to_float(item[1].get("completed_steps")), item[0]), reverse=True)
    return indexed[0][1] if indexed else {}


def evidence_value(rows: list[dict[str, str]], env: str, key: str) -> str:
    row = evidence_row(rows, env)
    if row:
        value = row.get(key, "")
        if value not in ("", None):
            return str(value)
    return ""


def active_blockers_from_stage(stage: dict[str, Any]) -> list[str]:
    blockers: list[str] = []
    if bool(stage.get("need_backend_fix", False)):
        blockers.append("backend/runtime readiness")
    if bool(stage.get("need_fast_diagnostics", False)):
        blockers.append("fast/vectorized diagnostics")
    if bool(stage.get("score_bins_collapsed", False)):
        blockers.append("score calibration bins collapsed")
    if bool(stage.get("q_action_is_proxy", False)):
        blockers.append("action gap remains score-action proxy")
    if bool(stage.get("topology_blocked", False)):
        blockers.append("ant_big_maze Stage A/topology evidence missing")
    if bool(stage.get("object_candidates_trivial", False)):
        blockers.append("arm_push replay/hindsight object candidates trivial")
    if bool(stage.get("contact_candidates_absent", False)):
        blockers.append("arm_push contact candidates absent")
    if bool(stage.get("frontier_goals_uncovered", False)):
        blockers.append("arm_push desired goals uncovered by replay object states")
    return blockers


def write_round_summary(
    path: Path,
    *,
    round_id: str,
    round_name: str,
    commands: list[dict[str, Any]],
    files_changed: list[str],
    backend: dict[str, Any],
    throughput: dict[str, Any],
    stage: dict[str, Any],
    gates: dict[str, str],
    classification: str,
    next_action: str,
) -> None:
    stage_rows = read_csv(path.parent / "stageA_run_artifact_qa.csv")
    lines = [
        f"# Round {round_id} Summary",
        "",
        "## 1. Goal",
        f"{round_name}: establish whether infrastructure gates allow valid Stage A diagnostics.",
        "",
        "## 2. Commands run",
    ]
    if commands:
        lines.extend(
            f"- `{c.get('cmd', '')}` | exit={c.get('exit_code', 'unknown')} | wall={c.get('wall_time', 'unknown')}"
            for c in commands
        )
    else:
        lines.append("- No commands recorded for this update.")
    lines.extend(["", "## 3. Files changed"])
    lines.extend(f"- {line}" for line in files_changed[:80])
    if not files_changed:
        lines.append("- none")
    lines.extend(
        [
            "",
            "## 4. Artifacts generated",
            "- reports/e2e_gap/backend_readiness_phase16.md",
            "- reports/e2e_gap/backend_readiness_phase16.csv",
            "- reports/e2e_gap/backend_readiness_phase16.json",
            "- reports/e2e_gap/throughput_protocol_bridge.md",
            "- reports/e2e_gap/throughput_protocol_bridge.csv",
            "- reports/e2e_gap/throughput_protocol_bridge_decisions.json",
            "",
            "## 5. Valid metrics",
            f"- ant_big_maze backend readiness: {backend.get('ant_big_maze_status')}",
            f"- arm_push_easy backend readiness: {backend.get('arm_push_easy_status')}",
            "",
            "## 6. Invalid or unreliable metrics",
            "- DEBUG_ONLY diagnostics remain excluded from scientific conclusions.",
            "- score_action_proxy metrics are proxy scores unless action-Q semantics are verified.",
            "- H1/H4 conclusions require enough nontrivial probes; near-goal dominated probes are blocked.",
            "",
            "## 7. Evidence table",
            "",
            "| Evidence | arm_push_easy | ant_big_maze | conclusion |",
            "|---|---:|---:|---|",
            f"| completed_steps | {evidence_value(stage_rows, 'arm_push_easy', 'completed_steps')} | {evidence_value(stage_rows, 'ant_big_maze', 'completed_steps')} | prefer included non-debug rows |",
            f"| final_success | {evidence_value(stage_rows, 'arm_push_easy', 'final_success')} | {evidence_value(stage_rows, 'ant_big_maze', 'final_success')} | current observed policy success |",
            f"| AUC_success | {evidence_value(stage_rows, 'arm_push_easy', 'auc_success')} | {evidence_value(stage_rows, 'ant_big_maze', 'auc_success')} | current observed policy AUC |",
            f"| last_k_success/time_at_goal | {evidence_value(stage_rows, 'arm_push_easy', 'last_time_near_goal')} | {evidence_value(stage_rows, 'ant_big_maze', 'last_time_near_goal')} | available when eval emits time_near_goal |",
            f"| high_score_failure_rate_filtered | {evidence_value(stage_rows, 'arm_push_easy', 'filtered_high_score_failure_rate')} | {evidence_value(stage_rows, 'ant_big_maze', 'filtered_high_score_failure_rate')} | requires valid nontrivial probes |",
            f"| valid_h1_probe_rows | {evidence_value(stage_rows, 'arm_push_easy', 'valid_h1_probe_rows')} | {evidence_value(stage_rows, 'ant_big_maze', 'valid_h1_probe_rows')} | H1 requires >=50 |",
            f"| ECE_reliable | {evidence_value(stage_rows, 'arm_push_easy', 'ece_nonempty_bins')} bins | {evidence_value(stage_rows, 'ant_big_maze', 'ece_nonempty_bins')} bins | needs probe count and >=3 bins |",
            f"| score_action_proxy_gap | {evidence_value(stage_rows, 'arm_push_easy', 'score_action_proxy_gap')} | {evidence_value(stage_rows, 'ant_big_maze', 'score_action_proxy_gap')} | proxy unless Q semantics verified |",
            f"| policy_action_l2_to_replay_action | {evidence_value(stage_rows, 'arm_push_easy', 'policy_action_l2')} | {evidence_value(stage_rows, 'ant_big_maze', 'policy_action_l2')} | support/action mismatch proxy |",
            f"| support_distance | {evidence_value(stage_rows, 'arm_push_easy', 'support_distance')} | {evidence_value(stage_rows, 'ant_big_maze', 'support_distance')} | support diagnostic |",
            "| support_failure_correlation |  |  | unavailable |",
            f"| object_goal_distance_improvement | {evidence_value(stage_rows, 'arm_push_easy', 'object_improvement')} | {evidence_value(stage_rows, 'ant_big_maze', 'object_improvement')} | manipulation only |",
            f"| eval_goal_covered_fraction | {evidence_value(stage_rows, 'arm_push_easy', 'eval_goal_covered_fraction')} | {evidence_value(stage_rows, 'ant_big_maze', 'eval_goal_covered_fraction')} | desired/eval goal object-space coverage |",
            "| topology_score_success_corr |  |  | unavailable |",
            "",
            "## 8. Current hypothesis ranking",
            "",
            "| hypothesis | probability/strength | evidence | next test |",
            "|---|---:|---|---|",
        ]
    )
    for row in hypothesis_ranking(classification):
        lines.append(
            f"| {row['hypothesis']} | {row['probability/strength']} | {row['evidence']} | {row['next_test']} |"
        )
    lines.extend(["", "## 9. Gate decisions", "", "| Gate | Decision | Reason |", "|---|---|---|"])
    for gate, decision in gates.items():
        reason = "blocked by backend/throughput/analyzer gate" if decision in {"HOLD", "NO-GO"} else "gate inputs pass"
        lines.append(f"| {gate} | {decision} | {reason} |")
    lines.extend(
        [
            "",
            "## 10. Reflection",
            f"Scientific conclusion is still blocked by {classification}. The current evidence should be read through the listed reliability flags, not as a method signal.",
            "Actor extraction, SC-Actor, and X-head remain unsupported because Stage A has no valid non-debug diagnostic evidence.",
            "",
            "## 11. Next experiment",
            next_action,
            "Execute automatically if gates allow.",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--round-id", default="000")
    parser.add_argument("--round-name", default="round_000_backend_readiness")
    parser.add_argument("--reports-dir", default="reports/e2e_gap")
    parser.add_argument("--commands-json", default="[]")
    parser.add_argument("--next-action", default="Run the next gated infrastructure experiment.")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[2]
    reports_dir = Path(args.reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)
    backend = summarize_backend(reports_dir)
    throughput = read_json(reports_dir / "throughput_protocol_bridge_decisions.json")
    stage = read_json(reports_dir / "stageA_gate_decisions.json")
    classification = classify(backend, throughput, stage)
    gates = gates_from_inputs(backend, throughput, stage)
    files_changed = git_status_short(repo_root)
    try:
        commands = json.loads(args.commands_json)
    except json.JSONDecodeError:
        commands = []
    if not isinstance(commands, list):
        commands = []
    timestamp = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    blockers = active_blockers_from_stage(stage)
    if gates["StageA_100k"] != "GO":
        blockers.append("Stage A 100k throughput/backend gate")
    state = {
        "updated_at": timestamp,
        "current_round": args.round_name,
        "current_main_hypothesis": classification,
        "rejected_hypotheses": [],
        "active_blockers": blockers,
        "completed_experiments": [args.round_name],
        "pending_experiments": [args.next_action],
        "gates": gates,
        "next_action": args.next_action,
        "confidence_level": "medium" if classification == "protocol/scale/backend" else "low",
    }
    state["active_blockers"] = [x for x in state["active_blockers"] if x]
    write_json(reports_dir / "research_state.json", state)
    append_jsonl(
        reports_dir / "experiment_manifest.jsonl",
        {
            "timestamp": timestamp,
            "round": args.round_name,
            "commands": commands,
            "classification": classification,
            "gates": gates,
            "artifacts": [
                "reports/e2e_gap/backend_readiness_phase16.md",
                "reports/e2e_gap/backend_readiness_phase16.csv",
                "reports/e2e_gap/backend_readiness_phase16.json",
            ],
        },
    )
    timeline = reports_dir / "research_timeline.md"
    with open(timeline, "a", encoding="utf-8") as f:
        f.write(f"\n## {timestamp} {args.round_name}\n")
        f.write(f"- classification: {classification}\n")
        f.write(f"- gates: {json.dumps(gates, ensure_ascii=False)}\n")
        f.write(f"- next: {args.next_action}\n")
    (reports_dir / "current_hypothesis.md").write_text(
        "# Current Hypothesis\n\n"
        f"Primary classification: **{classification}**.\n\n"
        "Current evidence does not support actor extraction yet. Phase B, SC-Actor, and X-head remain gated off until valid Stage A evidence isolates actor/support mismatch.\n",
        encoding="utf-8",
    )
    (reports_dir / "next_experiment_plan.md").write_text(
        "# Next Experiment Plan\n\n"
        f"{args.next_action}\n\n"
        "Gate rule: execute only diagnostics or gated Stage A runs; do not enter Phase B/SC-Actor/X-head without the preceding gate.\n",
        encoding="utf-8",
    )
    write_json(
        reports_dir / "stop_or_continue_decision.json",
        {
            "terminal_condition_reached": False,
            "continue": True,
            "reason": "No scientific terminal condition; continue infrastructure gate work.",
            "next_action": args.next_action,
        },
    )
    round_prefix = reports_dir / f"round_{args.round_id}"
    write_round_summary(
        round_prefix.with_name(f"round_{args.round_id}_summary.md"),
        round_id=args.round_id,
        round_name=args.round_name,
        commands=commands,
        files_changed=files_changed,
        backend=backend,
        throughput=throughput,
        stage=stage,
        gates=gates,
        classification=classification,
        next_action=args.next_action,
    )
    write_json(
        round_prefix.with_name(f"round_{args.round_id}_decision.json"),
        {
            "round": args.round_name,
            "classification": classification,
            "gates": gates,
            "next_action": args.next_action,
            "terminal_condition_reached": False,
        },
    )
    round_prefix.with_name(f"round_{args.round_id}_next_plan.md").write_text(
        "# Next Plan\n\n" + args.next_action + "\n",
        encoding="utf-8",
    )
    print(f"updated research loop state: round={args.round_name} classification={classification}")


if __name__ == "__main__":
    main()
