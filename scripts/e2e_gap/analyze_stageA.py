#!/usr/bin/env python
from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable


EXPECTED_DIAG_FILES = [
    "score_bins.csv",
    "probe_results.csv",
    "diagnostics_ece.json",
]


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


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames or ["empty"])
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fieldnames})


def to_float(value: Any) -> float:
    if value in (None, ""):
        return float("nan")
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def to_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes"}


def finite(values: Iterable[Any]) -> list[float]:
    return [x for x in (to_float(v) for v in values) if math.isfinite(x)]


def mean(values: Iterable[Any]) -> float:
    xs = finite(values)
    return sum(xs) / len(xs) if xs else float("nan")


def latest_csv_row(path: Path) -> dict[str, str]:
    rows = read_csv(path)
    return rows[-1] if rows else {}


def run_classification(steps: float) -> str:
    if not math.isfinite(steps) or steps < 100_000:
        return "DEBUG_ONLY"
    if steps < 1_000_000:
        return "STAGE_A_100K_OR_SMOKE"
    return "STAGE_A_1M"


def find_diag_dir(run_dir: Path, row: dict[str, str]) -> Path | None:
    candidates = []
    explicit = row.get("diagnostics_output_dir") or row.get("diag_output_dir")
    if explicit:
        candidates.append(Path(explicit))
    candidates.extend(
        [
            run_dir / "diagnostics",
            run_dir.parent / "diagnostics",
            run_dir.parent.parent / "diagnostics",
        ]
    )
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def collect_runs(root: Path) -> list[dict[str, Any]]:
    runs = []
    for summary_path in sorted(root.glob("**/summary.csv")):
        if "reports" in summary_path.parts:
            continue
        row = latest_csv_row(summary_path)
        if not row:
            continue
        run_dir = summary_path.parent
        diag_dir = find_diag_dir(run_dir, row)
        probe_rows = read_csv(diag_dir / "probe_results.csv") if diag_dir else []
        score_bins = read_csv(diag_dir / "score_bins.csv") if diag_dir else []
        ece_payload = read_json(diag_dir / "diagnostics_ece.json") if diag_dir else {}
        completed_steps = to_float(row.get("completed_env_steps", row.get("env_step", row.get("total_env_steps"))))
        probe_count = to_float(row.get("diag/probe_count"))
        if not math.isfinite(probe_count):
            probe_count = float(len(probe_rows))
        nonempty_bins = to_float(row.get("diag/ece_num_nonempty_bins", row.get("diag/ece_num_probe_rows")))
        if not math.isfinite(nonempty_bins):
            nonempty_bins = to_float(ece_payload.get("ece_num_nonempty_bins", ece_payload.get("num_nonempty_bins")))
        if not math.isfinite(nonempty_bins):
            nonempty_bins = float(sum(1 for r in score_bins if to_float(r.get("count")) > 0))
        near_goal_fraction = to_float(row.get("diag/near_goal_initial_fraction", row.get("diag/near_goal_initial_rate")))
        if not math.isfinite(near_goal_fraction) and probe_rows:
            near_goal_fraction = mean(to_bool(r.get("near_goal_initial")) for r in probe_rows)
        q_semantics_verified = to_bool(row.get("diag/action_q_semantics_verified"))
        missing_diag = []
        if diag_dir is None:
            missing_diag = list(EXPECTED_DIAG_FILES)
        else:
            missing_diag = [name for name in EXPECTED_DIAG_FILES if not (diag_dir / name).exists()]
        flags = reliability_flags(
            steps=completed_steps,
            probe_count=probe_count,
            nonempty_bins=nonempty_bins,
            near_goal_fraction=near_goal_fraction,
            q_semantics_verified=q_semantics_verified,
        )
        runs.append(
            {
                "run_dir": str(run_dir),
                "diag_dir": str(diag_dir) if diag_dir else "",
                "summary_path": str(summary_path),
                "env_name": row.get("env_name", ""),
                "method_name": row.get("method_name", ""),
                "seed": row.get("seed", ""),
                "completed_steps": completed_steps,
                "classification": run_classification(completed_steps),
                "missing_diagnostics_files": "|".join(missing_diag),
                "probe_count": probe_count,
                "ece_nonempty_bins": nonempty_bins,
                "near_goal_initial_fraction": near_goal_fraction,
                "action_q_semantics_verified": q_semantics_verified,
                "reliability_flags": "|".join(flags),
                "final_success": to_float(row.get("summary/final_success_rate_last_n", row.get("eval/success_rate"))),
                "best_success": to_float(row.get("best_eval/success_rate")),
                "auc_success": to_float(row.get("summary/auc_success_rate")),
                "last_time_near_goal": to_float(row.get("summary/final_time_near_goal_last_n")),
                "raw_high_score_failure_rate": to_float(row.get("diag/raw_high_score_failure_rate")),
                "filtered_high_score_failure_rate": to_float(
                    row.get(
                        "diag/filtered_high_score_failure_rate",
                        row.get("summary/final_high_score_failure_rate_last_n", row.get("diag/high_score_failure_rate")),
                    )
                ),
                "ece": to_float(row.get("diag/ece")),
                "score_action_proxy_gap": to_float(
                    row.get("diag/score_action_proxy_gap", row.get("diag/score_action_gap", row.get("diag/score_gap")))
                ),
                "abs_score_action_proxy_gap": to_float(
                    row.get("diag/abs_score_action_proxy_gap", row.get("diag/abs_score_action_gap"))
                ),
                "policy_action_l2": to_float(row.get("diag/policy_action_l2_to_replay_action")),
                "support_distance": to_float(row.get("diag/action_support_distance")),
                "support_violation_rate": to_float(row.get("diag/support_violation_rate")),
                "proxy_contact_frequency": to_float(row.get("diag/object/proxy_contact_frequency")),
                "object_improvement": to_float(row.get("diag/object/object_goal_distance_improvement")),
                "wrong_direction_push_rate": to_float(row.get("diag/object/wrong_direction_push_rate")),
            }
        )
    return runs


def reliability_flags(
    *,
    steps: float,
    probe_count: float,
    nonempty_bins: float,
    near_goal_fraction: float,
    q_semantics_verified: bool,
) -> list[str]:
    flags: list[str] = []
    if not math.isfinite(steps) or steps < 100_000:
        flags.append("DEBUG_ONLY")
    if not math.isfinite(probe_count) or probe_count < 100:
        flags.append("PROBE_COUNT_LOW")
    if not math.isfinite(probe_count) or probe_count < 100 or not math.isfinite(nonempty_bins) or nonempty_bins < 3:
        flags.append("ECE_UNRELIABLE")
    if not math.isfinite(nonempty_bins) or nonempty_bins < 3:
        flags.append("SCORE_BIN_COLLAPSED")
    if math.isfinite(near_goal_fraction) and near_goal_fraction > 0.5:
        flags.append("NEAR_GOAL_PROBE_DOMINANT")
    if not q_semantics_verified:
        flags.append("ACTION_Q_SEMANTICS_UNVERIFIED")
    return flags


def grouped_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[(str(row.get("env_name", "")), str(row.get("method_name", "")))].append(row)
    out = []
    metrics = [
        "completed_steps",
        "final_success",
        "best_success",
        "auc_success",
        "last_time_near_goal",
        "raw_high_score_failure_rate",
        "filtered_high_score_failure_rate",
        "ece",
        "score_action_proxy_gap",
        "abs_score_action_proxy_gap",
        "policy_action_l2",
        "support_distance",
        "support_violation_rate",
        "proxy_contact_frequency",
        "object_improvement",
        "wrong_direction_push_rate",
    ]
    for (env_name, method_name), group in sorted(groups.items()):
        flags_set: set[str] = set()
        for item in group:
            flags_set.update(part for part in str(item.get("reliability_flags", "")).split("|") if part)
        row: dict[str, Any] = {
            "env_name": env_name,
            "method_name": method_name,
            "num_runs": len(group),
            "seeds": "|".join(str(x.get("seed", "")) for x in group),
            "classifications": "|".join(sorted(set(str(x.get("classification", "")) for x in group))),
            "reliability_flags": "|".join(sorted(flags_set)),
        }
        for metric in metrics:
            row[f"{metric}/mean"] = mean(x.get(metric) for x in group)
            row[f"{metric}/num_non_nan"] = len(finite(x.get(metric) for x in group))
        out.append(row)
    return out


def collect_diag_csv(root: Path, filename: str) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for path in sorted(root.glob(f"**/{filename}")):
        for row in read_csv(path):
            row = dict(row)
            row["artifact_path"] = str(path)
            rows.append(row)
    return rows


def maybe_plot(
    reports_dir: Path,
    score_bins: list[dict[str, str]],
    probe_rows: list[dict[str, str]],
    object_rows: list[dict[str, str]],
) -> None:
    try:
        import matplotlib.pyplot as plt
    except Exception:
        return
    reports_dir.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(5, 4))
    xs = [to_float(r.get("avg_score")) for r in score_bins if r.get("source") == "probe_rollout_success"]
    ys = [to_float(r.get("success_rate")) for r in score_bins if r.get("source") == "probe_rollout_success"]
    if not xs:
        xs = [to_float(r.get("avg_score")) for r in score_bins]
        ys = [to_float(r.get("success_rate")) for r in score_bins]
    plt.scatter(xs, ys, s=20)
    plt.plot([0, 1], [0, 1], color="black", linewidth=1)
    plt.xlabel("Average score")
    plt.ylabel("Success rate")
    plt.tight_layout()
    plt.savefig(reports_dir / "fig_score_success_calibration.png", dpi=160)
    plt.close()

    plt.figure(figsize=(5, 4))
    scores = [to_float(r.get("score")) for r in probe_rows]
    failures = [to_float(r.get("failure")) for r in probe_rows]
    plt.scatter(scores, failures, s=12, alpha=0.7)
    plt.xlabel("Candidate score")
    plt.ylabel("Failure")
    plt.tight_layout()
    plt.savefig(reports_dir / "fig_probe_score_vs_failure.png", dpi=160)
    plt.close()

    plt.figure(figsize=(5, 4))
    gaps = [
        to_float(r.get("score_action_proxy_gap", r.get("score_action_gap", r.get("Q_replay_action - Q_policy_action"))))
        for r in probe_rows
    ]
    y_values = [to_float(r.get("failure")) for r in probe_rows]
    if not finite(gaps):
        gaps = [to_float(r.get("score_action_proxy_gap", r.get("score_action_gap"))) for r in probe_rows]
        y_values = [to_float(r.get("action_support_distance")) for r in probe_rows]
    plt.scatter(gaps, y_values, s=12, alpha=0.7)
    plt.xlabel("Score action proxy gap")
    plt.ylabel("Failure or support distance")
    plt.tight_layout()
    plt.savefig(reports_dir / "fig_score_action_gap_vs_failure.png", dpi=160)
    plt.close()

    plt.figure(figsize=(5, 4))
    support = [to_float(r.get("action_support_distance")) for r in probe_rows]
    failures = [to_float(r.get("failure")) for r in probe_rows]
    plt.scatter(support, failures, s=12, alpha=0.7)
    plt.xlabel("Action support distance")
    plt.ylabel("Failure")
    plt.tight_layout()
    plt.savefig(reports_dir / "fig_support_distance_vs_failure.png", dpi=160)
    plt.close()

    plt.figure(figsize=(5, 4))
    improvement = [to_float(r.get("object_goal_distance_improvement")) for r in object_rows]
    wrong = [to_float(r.get("wrong_direction_push_rate")) for r in object_rows]
    plt.scatter(improvement, wrong, s=12, alpha=0.7)
    plt.xlabel("Object-goal distance improvement")
    plt.ylabel("Wrong direction")
    plt.tight_layout()
    plt.savefig(reports_dir / "fig_object_progress.png", dpi=160)
    plt.close()


def core_problem(rows: list[dict[str, Any]], grouped: list[dict[str, Any]]) -> str:
    if not rows:
        return "protocol/scale: no completed Stage A runs found"
    if any("DEBUG_ONLY" in str(row.get("reliability_flags", "")) for row in rows):
        return "protocol/scale: debug-only artifacts cannot test the E2E gap"
    if any("PROBE_COUNT_LOW" in str(row.get("reliability_flags", "")) for row in rows):
        return "protocol/scale: probe count too low for high-score failure conclusions"
    hsf = mean(row.get("filtered_high_score_failure_rate/mean") for row in grouped)
    support = mean(row.get("support_distance/mean") for row in grouped)
    obj = mean(row.get("object_improvement/mean") for row in grouped)
    if math.isfinite(hsf) and hsf > 0.5 and math.isfinite(support) and support > 0.5:
        return "possible actor support mismatch, but only after reliability gates pass"
    if math.isfinite(hsf) and hsf > 0.5 and math.isfinite(obj) and obj <= 0.0:
        return "possible manipulation execution/contact issue, but only after reliability gates pass"
    return "protocol/scale remains the main issue"


def completeness_lines(rows: list[dict[str, Any]]) -> list[str]:
    envs = sorted(set(str(r.get("env_name", "")) for r in rows if r.get("env_name")))
    seeds = sorted(set(str(r.get("seed", "")) for r in rows if r.get("seed")))
    steps = [int(x) for x in finite(r.get("completed_steps") for r in rows)]
    missing = [f"{r.get('env_name')} seed {r.get('seed')}: {r.get('missing_diagnostics_files')}" for r in rows if r.get("missing_diagnostics_files")]
    classifications = sorted(set(str(r.get("classification", "")) for r in rows if r.get("classification")))
    lines = [
        "## 2. Artifact Completeness",
        f"- envs found: {', '.join(envs) if envs else 'none'}",
        f"- seeds found: {', '.join(seeds) if seeds else 'none'}",
        f"- completed steps: {min(steps)}-{max(steps)}" if steps else "- completed steps: none",
        f"- missing diagnostics files: {'; '.join(missing) if missing else 'none detected'}",
        f"- missing ant_big_maze: {'yes' if 'ant_big_maze' not in envs else 'no'}",
        f"- debug/smoke/stageA classification: {', '.join(classifications) if classifications else 'none'}",
    ]
    return lines


def write_stage_summary(path: Path, rows: list[dict[str, Any]], grouped: list[dict[str, Any]], *, smoke: bool = False) -> None:
    title = "Stage A Smoke Summary" if smoke else "Stage A Diagnostic Summary"
    lines: list[str] = [f"# {title}", ""]
    lines.append("## 1. Baseline Protocol Status")
    lines.append("- Current ECGCRL standalone runs are reduced-protocol unless launched through strong JaxGCRL settings.")
    lines.append("- V0 diagnostics are flag-gated and should not alter actor/critic losses.")
    lines.append("- Q/action gap is treated as an action-conditioned score proxy unless the audit verifies Bellman-Q semantics.")
    lines.append("")
    lines.extend(completeness_lines(rows))
    lines.append("")
    lines.append("## 3. Main Performance")
    lines.append("| env | method | runs | class | final_success | best_success | AUC_success |")
    lines.append("|---|---|---:|---|---:|---:|---:|")
    for row in grouped:
        lines.append(
            "| {env} | {method} | {runs} | {cls} | {final:.4g} | {best:.4g} | {auc:.4g} |".format(
                env=row.get("env_name", ""),
                method=row.get("method_name", ""),
                runs=row.get("num_runs", 0),
                cls=row.get("classifications", ""),
                final=to_float(row.get("final_success/mean")),
                best=to_float(row.get("best_success/mean")),
                auc=to_float(row.get("auc_success/mean")),
            )
        )
    lines.append("")
    lines.append("## 4. Evidence-To-Execution Diagnostics")
    lines.append("| env | method | raw_HSF | filtered_HSF | ECE | score_action_proxy_gap | action_l2 | support_distance | support_violation |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for row in grouped:
        lines.append(
            "| {env} | {method} | {raw:.4g} | {filt:.4g} | {ece:.4g} | {gap:.4g} | {l2:.4g} | {support:.4g} | {viol:.4g} |".format(
                env=row.get("env_name", ""),
                method=row.get("method_name", ""),
                raw=to_float(row.get("raw_high_score_failure_rate/mean")),
                filt=to_float(row.get("filtered_high_score_failure_rate/mean")),
                ece=to_float(row.get("ece/mean")),
                gap=to_float(row.get("score_action_proxy_gap/mean")),
                l2=to_float(row.get("policy_action_l2/mean")),
                support=to_float(row.get("support_distance/mean")),
                viol=to_float(row.get("support_violation_rate/mean")),
            )
        )
    lines.append("")
    lines.append("## 5. Reliability Flags")
    lines.append("| env | method | flags |")
    lines.append("|---|---|---|")
    for row in grouped:
        lines.append(f"| {row.get('env_name', '')} | {row.get('method_name', '')} | {row.get('reliability_flags', '')} |")
    lines.append("")
    lines.append("## 6. Gate Logic")
    any_debug = any("DEBUG_ONLY" in str(row.get("reliability_flags", "")) for row in rows)
    ant_missing = not any(str(row.get("env_name", "")) == "ant_big_maze" for row in rows)
    probe_low = any("PROBE_COUNT_LOW" in str(row.get("reliability_flags", "")) for row in rows) or not rows
    bins_collapsed = any("SCORE_BIN_COLLAPSED" in str(row.get("reliability_flags", "")) for row in rows)
    q_unverified = any("ACTION_Q_SEMANTICS_UNVERIFIED" in str(row.get("reliability_flags", "")) for row in rows) or not rows
    lines.append(f"- if any result is DEBUG_ONLY: Phase B NO-GO -> {'triggered' if any_debug else 'not triggered'}")
    lines.append(f"- if ant_big_maze missing: no topology conclusion -> {'triggered' if ant_missing else 'not triggered'}")
    lines.append(f"- if probe_count low: no high-score failure conclusion -> {'triggered' if probe_low else 'not triggered'}")
    lines.append(f"- if score bins collapsed: no calibration conclusion -> {'triggered' if bins_collapsed else 'not triggered'}")
    lines.append(f"- if Q semantics unverified: no Q-gap conclusion -> {'triggered' if q_unverified else 'not triggered'}")
    lines.append("")
    lines.append("## 7. Core Problem Classification")
    lines.append(f"- {core_problem(rows, grouped)}")
    lines.append("")
    lines.append("## 8. Phase B Decision")
    lines.append("- Phase B: NO-GO.")
    lines.append("- SC-Actor: DO NOT IMPLEMENT.")
    lines.append("- X head: DO NOT IMPLEMENT.")
    lines.append("- Next valid work: throughput/protocol bridge, artifact QA, and coverage/topology diagnostics.")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=str, default="outputs/e2e_gap")
    parser.add_argument("--reports-dir", type=str, default="reports/e2e_gap")
    parser.add_argument("--smoke-run-dir", type=str, default="")
    args = parser.parse_args()

    root = Path(args.root)
    reports_dir = Path(args.reports_dir)
    rows = collect_runs(root)
    grouped = grouped_rows(rows)
    write_csv(reports_dir / "stageA_run_artifact_qa.csv", rows)
    write_csv(reports_dir / "stageA_tables.csv", grouped)

    score_bins = collect_diag_csv(root, "score_bins.csv")
    probe_rows = collect_diag_csv(root, "probe_results.csv")
    object_rows = collect_diag_csv(root, "object_metrics.csv")
    maybe_plot(reports_dir, score_bins, probe_rows, object_rows)

    write_stage_summary(reports_dir / "stageA_diagnostic_summary.md", rows, grouped, smoke=False)
    if args.smoke_run_dir:
        smoke_rows = collect_runs(Path(args.smoke_run_dir))
        smoke_grouped = grouped_rows(smoke_rows)
        write_stage_summary(reports_dir / "stageA_smoke_summary.md", smoke_rows, smoke_grouped, smoke=True)
    print(
        f"runs={len(rows)} grouped={len(grouped)} reports_dir={reports_dir} "
        f"score_bins={len(score_bins)} probes={len(probe_rows)} object_rows={len(object_rows)}"
    )


if __name__ == "__main__":
    main()
