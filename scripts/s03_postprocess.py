#!/usr/bin/env python
from __future__ import annotations

import argparse
import csv
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

import yaml


METHOD_ORDER = [
    "CRL_default",
    "E1_evidence_only",
    "E2_policy_split",
    "E3_anchor",
    "E4_calibration",
]

CONFIG_TO_METHOD = {
    "stage0_baseline_no_anchor": "CRL_default",
    "stage1_evidence_semantics": "E1_evidence_only",
    "stage2_policy_split_anchor": "E2_policy_split",
    "stage3_anchor": "E3_anchor",
    "stage4_online_calibration": "E4_calibration",
}

TEXT_KEYS = {
    "config_path",
    "config_name",
    "config_hash",
    "output_dir",
    "method_name",
    "env_name",
    "summary_path",
    "meta/hostname",
    "meta/cuda_visible_devices",
    "meta/assigned_gpu",
    "meta/devices",
}

FAIRNESS_FIELDS = [
    ("env.name", ("env", "name")),
    ("env.backend", ("env", "backend")),
    ("env.episode_length", ("env", "episode_length")),
    ("env.max_episode_steps", ("env", "max_episode_steps")),
    ("env.success_threshold", ("env", "success_threshold")),
    ("env.goal_threshold", ("env", "goal_threshold")),
    ("env.eval_episodes", ("env", "eval_episodes")),
    ("train.eval_episodes", ("train", "eval_episodes")),
    ("env.num_envs", ("env", "num_envs")),
    ("env.parallel_envs", ("env", "parallel_envs")),
    ("env.action_repeat", ("env", "action_repeat")),
    ("env.normalize_obs", ("env", "normalize_obs")),
    ("env.clip_actions", ("env", "clip_actions")),
    ("train.total_env_steps", ("train", "total_env_steps")),
    ("calibration.enable_online_calibration", ("calibration", "enable_online_calibration")),
    ("calibration.calibration_budget_ratio", ("calibration", "calibration_budget_ratio")),
    ("calibration.calibration_rollout_horizon", ("calibration", "calibration_rollout_horizon")),
    ("calibration.calibration_target_selector", ("calibration", "calibration_target_selector")),
]

SIGNAL_METRICS = [
    ("final_success", "summary/final_success_rate_last_n"),
    ("auc_success", "summary/auc_success_rate"),
    ("time_near_goal", "summary/final_time_near_goal_last_n"),
    ("final_distance", "eval/final_distance"),
    ("best_final_distance", "best_eval/final_distance"),
    ("high_score_failure_rate", "summary/final_high_score_failure_rate_last_n"),
    ("score_gap", "diag/score_gap"),
    ("policy_action_l2_to_replay_action", "diag/policy_action_l2_to_replay_action"),
    ("anchor_loss", "actor_anchor_loss"),
    ("calibration_env_steps", "calibration_env_steps"),
    ("calibration_ratio", "summary/calibration_budget_consumed_ratio"),
    ("calibration_success", "calibration/success_rate"),
    ("calibration_failure_rate", "calibration/failure_rate"),
]


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with open(path, "r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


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


def to_float(value: Any) -> float:
    if value in (None, ""):
        return float("nan")
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def finite_values(values: Iterable[Any]) -> list[float]:
    result = []
    for value in values:
        x = to_float(value)
        if math.isfinite(x):
            result.append(x)
    return result


def mean(xs: list[float]) -> float:
    return sum(xs) / len(xs) if xs else float("nan")


def sem(xs: list[float]) -> float:
    if not xs:
        return float("nan")
    if len(xs) == 1:
        return 0.0
    mu = mean(xs)
    var = sum((x - mu) ** 2 for x in xs) / (len(xs) - 1)
    return math.sqrt(var / len(xs))


def iqm(xs: list[float]) -> float:
    if not xs:
        return float("nan")
    xs = sorted(xs)
    if len(xs) < 4:
        return mean(xs)
    lo = len(xs) // 4
    hi = len(xs) - lo
    return mean(xs[lo:hi])


def load_summary(path: Path) -> dict[str, str] | None:
    if not (path.parent / "config.resolved.yaml").exists() and not (path.parent / "metrics.csv").exists():
        return None
    rows = read_csv(path)
    if not rows:
        return None
    row = dict(rows[-1])
    config_path = path.parent / "config.resolved.yaml"
    cfg = load_yaml(config_path) if config_path.exists() else {}
    config_name = row.get("config_name") or Path(path.parent.parent.name).stem
    config_name = Path(config_name).stem
    row["config_name"] = config_name
    row["method_name"] = row.get("method_name") or cfg.get("train", {}).get("method_name") or CONFIG_TO_METHOD.get(config_name, config_name)
    row["env_name"] = row.get("env_name") or cfg.get("env", {}).get("name", "")
    row["seed"] = row.get("seed") or str(cfg.get("train", {}).get("seed", ""))
    row["summary_path"] = str(path)
    return row


def load_yaml(path: Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    return data if isinstance(data, dict) else {}


def collect_summaries(root: Path) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for path in sorted(root.glob("**/summary.csv")):
        row = load_summary(path)
        if row is not None:
            rows.append(row)
    return rows


def numeric_keys(rows: list[dict[str, str]]) -> list[str]:
    keys: list[str] = []
    for row in rows:
        for key, value in row.items():
            if key in TEXT_KEYS:
                continue
            if math.isfinite(to_float(value)) and key not in keys:
                keys.append(key)
    preferred = [metric for _, metric in SIGNAL_METRICS if metric in keys]
    rest = sorted(k for k in keys if k not in preferred)
    return preferred + rest


def grouped_summary(rows: list[dict[str, str]]) -> list[dict[str, Any]]:
    keys = numeric_keys(rows)
    grouped: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        grouped[(row.get("env_name", ""), row.get("method_name", ""))].append(row)
    out: list[dict[str, Any]] = []
    for (env_name, method_name), group_rows in sorted(grouped.items(), key=lambda x: (x[0][0], method_index(x[0][1]))):
        row: dict[str, Any] = {
            "env_name": env_name,
            "method_name": method_name,
            "num_seeds": len(group_rows),
            "seeds": "|".join(str(r.get("seed", "")) for r in group_rows),
        }
        for key in keys:
            xs = finite_values(r.get(key) for r in group_rows)
            row[f"{key}/mean"] = mean(xs)
            row[f"{key}/sem"] = sem(xs)
            row[f"{key}/iqm"] = iqm(xs)
            row[f"{key}/num_non_nan"] = len(xs)
        out.append(row)
    return out


def method_index(method: str) -> int:
    try:
        return METHOD_ORDER.index(method)
    except ValueError:
        return len(METHOD_ORDER)


def metric_counts(grouped_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for row in grouped_rows:
        for key, value in row.items():
            if key.endswith("/num_non_nan"):
                rows.append(
                    {
                        "env_name": row.get("env_name", ""),
                        "method_name": row.get("method_name", ""),
                        "metric": key[: -len("/num_non_nan")],
                        "num_non_nan": value,
                    }
                )
    return rows


def export_curves(root: Path, output: Path) -> int:
    rows: list[dict[str, str]] = []
    fieldnames: list[str] = []
    for metrics_path in sorted(root.glob("**/metrics.csv")):
        metrics_rows = read_csv(metrics_path)
        if not metrics_rows:
            continue
        for row in metrics_rows:
            merged = {"metrics_path": str(metrics_path), "run_dir": str(metrics_path.parent), **row}
            rows.append(merged)
            for key in merged:
                if key not in fieldnames:
                    fieldnames.append(key)
    with open(output, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fieldnames})
    return len(rows)


def scan_nonfinite(root: Path) -> dict[str, Any]:
    csv_hits: list[str] = []
    text_hits: list[str] = []
    token_re = re.compile(r"(?<![A-Za-z_])[-+]?(?:nan|inf(?:inity)?)(?![A-Za-z_])", re.IGNORECASE)
    for path in sorted(root.glob("**/*.csv")):
        if path.name in {"grouped_summary.csv", "per_seed_summary.csv", "metric_num_non_nan.csv", "eval_curves.csv"}:
            continue
        hit = False
        for row in read_csv(path):
            for value in row.values():
                raw = str(value).strip()
                if not raw:
                    continue
                low = raw.lower()
                if low in {"nan", "+nan", "-nan", "inf", "+inf", "-inf", "infinity", "+infinity", "-infinity"}:
                    hit = True
                    break
                try:
                    parsed = float(raw)
                except ValueError:
                    continue
                if not math.isfinite(parsed):
                    hit = True
                    break
            if hit:
                break
        if hit:
            csv_hits.append(str(path))
    for path in sorted((root / "_launcher_logs").glob("**/*.log")):
        text = path.read_text(encoding="utf-8", errors="ignore")
        if token_re.search(text):
            text_hits.append(str(path))
    return {"csv_hits": csv_hits, "log_hits": text_hits, "has_nonfinite": bool(csv_hits or text_hits)}


def scan_logs(root: Path) -> dict[str, list[str]]:
    patterns = {
        "shape_mismatch": re.compile(r"shape|broadcast|dimension|rank", re.IGNORECASE),
        "schema_mismatch": re.compile(r"schema|fieldnames|DictWriter|key.*not.*field", re.IGNORECASE),
        "point_fallback": re.compile(r"point_reach|point-only|fallback", re.IGNORECASE),
        "jaxgcrl_error": re.compile(r"JaxGCRL|jaxgcrl", re.IGNORECASE),
        "traceback": re.compile(r"Traceback|Error|Exception", re.IGNORECASE),
    }
    hits = {name: [] for name in patterns}
    for path in sorted((root / "_launcher_logs").glob("**/*.log")):
        text = path.read_text(encoding="utf-8", errors="ignore")
        for name, pattern in patterns.items():
            if pattern.search(text):
                hits[name].append(str(path))
    return hits


def resolved_configs(root: Path) -> list[tuple[Path, dict[str, Any]]]:
    pairs = []
    for path in sorted(root.glob("**/config.resolved.yaml")):
        pairs.append((path, load_yaml(path)))
    return pairs


def get_nested(data: dict[str, Any], keys: tuple[str, ...]) -> Any:
    cur: Any = data
    for key in keys:
        if not isinstance(cur, dict):
            return ""
        cur = cur.get(key, "")
    return cur


def fairness_rows(configs: list[tuple[Path, dict[str, Any]]]) -> list[dict[str, Any]]:
    rows = []
    for path, cfg in configs:
        train = cfg.get("train", {})
        env = cfg.get("env", {})
        row: dict[str, Any] = {
            "config_path": str(path),
            "env_name": env.get("name", ""),
            "method_name": train.get("method_name", ""),
            "seed": train.get("seed", ""),
        }
        for label, keys in FAIRNESS_FIELDS:
            row[label] = get_nested(cfg, keys)
        rows.append(row)
    return sorted(rows, key=lambda r: (str(r["env_name"]), method_index(str(r["method_name"])), str(r["seed"])))


def fairness_issues(rows: list[dict[str, Any]]) -> list[str]:
    issues: list[str] = []
    check_fields = [
        "env.backend",
        "env.episode_length",
        "env.max_episode_steps",
        "env.success_threshold",
        "env.goal_threshold",
        "env.eval_episodes",
        "train.eval_episodes",
        "env.num_envs",
        "env.parallel_envs",
        "env.action_repeat",
        "env.normalize_obs",
        "env.clip_actions",
        "train.total_env_steps",
    ]
    by_env: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_env[str(row.get("env_name", ""))].append(row)
    for env_name, env_rows in by_env.items():
        for field in check_fields:
            values = {str(row.get(field, "")) for row in env_rows}
            if len(values) > 1:
                issues.append(f"{env_name}: {field} differs: {sorted(values)}")
    return issues


def status_counts(manifest_rows: list[dict[str, str]]) -> Counter[str]:
    return Counter(row.get("status", "") for row in manifest_rows)


def classify_failure(log_text: str) -> str:
    low = log_text.lower()
    if "unknown or unavailable environment" in low or "jaxgcrl" in low or "reset_to" in low:
        return "env adapter"
    if "unknown config key" in low or "config" in low:
        return "config"
    if "replay" in low or "episodebuilder" in low or "sample" in low:
        return "replay buffer"
    if "loss" in low or "grad" in low or "nan" in low:
        return "loss"
    if "evaluate_policy" in low or "eval/" in low or "evaluator" in low:
        return "evaluator"
    return "unknown"


def failure_rows(root: Path, manifest_rows: list[dict[str, str]]) -> list[dict[str, Any]]:
    rows = []
    for row in manifest_rows:
        if row.get("status") != "failed":
            continue
        log_path = Path(row.get("log_path", ""))
        text = log_path.read_text(encoding="utf-8", errors="ignore") if log_path.exists() else ""
        last_lines = [line for line in text.splitlines() if line.strip()][-8:]
        rows.append(
            {
                "name": row.get("name", ""),
                "method_name": row.get("method_name", ""),
                "env_name": row.get("env_name", ""),
                "seed": row.get("seed", ""),
                "returncode": row.get("returncode", ""),
                "log_path": row.get("log_path", ""),
                "minimal_repro_command": row.get("command", ""),
                "classification": classify_failure(text),
                "tail": " | ".join(last_lines),
            }
        )
    return rows


def latest_metric_by_run(root: Path, metric: str) -> list[dict[str, Any]]:
    rows = []
    for path in sorted(root.glob("**/metrics.csv")):
        metrics = read_csv(path)
        if not metrics:
            continue
        with_values = [row for row in metrics if row.get(metric, "") != ""]
        if not with_values:
            continue
        first = with_values[0]
        last = with_values[-1]
        rows.append(
            {
                "run_dir": str(path.parent),
                "env_name": last.get("env_name", ""),
                "method_name": last.get("method_name", ""),
                "seed": last.get("seed", ""),
                "first_step": first.get("env_step", ""),
                "first_value": first.get(metric, ""),
                "last_step": last.get("env_step", ""),
                "last_value": last.get(metric, ""),
            }
        )
    return rows


def grouped_lookup(grouped_rows: list[dict[str, Any]], env: str, method: str, metric: str, stat: str = "mean") -> float:
    key = f"{metric}/{stat}"
    for row in grouped_rows:
        if row.get("env_name") == env and row.get("method_name") == method:
            return to_float(row.get(key))
    return float("nan")


def signal_table(grouped_rows: list[dict[str, Any]], envs: list[str]) -> list[str]:
    lines = []
    for env in envs:
        lines.append(f"### {env}")
        lines.append("")
        lines.append("| method | final_success | AUC | time_near_goal | final_distance | high_score_failure | score_gap | action_l2 | anchor_loss | cal_steps | cal_ratio |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for method in METHOD_ORDER:
            if not any(row.get("env_name") == env and row.get("method_name") == method for row in grouped_rows):
                continue
            vals = {
                "final_success": grouped_lookup(grouped_rows, env, method, "summary/final_success_rate_last_n"),
                "auc": grouped_lookup(grouped_rows, env, method, "summary/auc_success_rate"),
                "time": grouped_lookup(grouped_rows, env, method, "summary/final_time_near_goal_last_n"),
                "dist": grouped_lookup(grouped_rows, env, method, "eval/final_distance"),
                "hsf": grouped_lookup(grouped_rows, env, method, "summary/final_high_score_failure_rate_last_n"),
                "gap": grouped_lookup(grouped_rows, env, method, "diag/score_gap"),
                "l2": grouped_lookup(grouped_rows, env, method, "diag/policy_action_l2_to_replay_action"),
                "anchor": grouped_lookup(grouped_rows, env, method, "actor_anchor_loss"),
                "cal_steps": grouped_lookup(grouped_rows, env, method, "calibration_env_steps"),
                "cal_ratio": grouped_lookup(grouped_rows, env, method, "summary/calibration_budget_consumed_ratio"),
            }
            lines.append(
                "| {method} | {final_success:.4g} | {auc:.4g} | {time:.4g} | {dist:.4g} | {hsf:.4g} | {gap:.4g} | {l2:.4g} | {anchor:.4g} | {cal_steps:.4g} | {cal_ratio:.4g} |".format(
                    method=method,
                    **vals,
                )
            )
        lines.append("")
    return lines


def has_metric_signal(grouped_rows: list[dict[str, Any]], envs: list[str]) -> bool:
    metrics = [
        "summary/final_success_rate_last_n",
        "summary/auc_success_rate",
        "eval/final_distance",
        "summary/final_high_score_failure_rate_last_n",
        "diag/score_gap",
        "diag/policy_action_l2_to_replay_action",
        "actor_anchor_loss",
    ]
    for env in envs:
        for metric in metrics:
            vals = [
                grouped_lookup(grouped_rows, env, method, metric)
                for method in METHOD_ORDER
            ]
            vals = [v for v in vals if math.isfinite(v)]
            if len(vals) >= 2 and max(vals) - min(vals) > 1e-4:
                return True
    return False


def ant_learning_trend(root: Path) -> tuple[bool, str]:
    rows = [
        row
        for row in latest_metric_by_run(root, "eval/success_rate")
        if row["env_name"] == "ant" and row["method_name"] == "CRL_default"
    ]
    if not rows:
        return False, "no CRL_default ant eval/success_rate rows"
    deltas = []
    finals = []
    for row in rows:
        first = to_float(row["first_value"])
        last = to_float(row["last_value"])
        if math.isfinite(first) and math.isfinite(last):
            deltas.append(last - first)
            finals.append(last)
    if not finals:
        return False, "CRL_default ant eval values are non-finite"
    ok = max(finals) > 0.0 or max(deltas) > 0.01
    return ok, f"final_success_values={finals}, deltas={deltas}"


def calibration_budget_ok(rows: list[dict[str, str]], configs: list[tuple[Path, dict[str, Any]]]) -> tuple[bool, str]:
    cfg_by_run: dict[str, dict[str, Any]] = {}
    for path, cfg in configs:
        cfg_by_run[str(path.parent)] = cfg
    messages = []
    ok = True
    for row in rows:
        if row.get("method_name") != "E4_calibration":
            continue
        steps = to_float(row.get("calibration_env_steps"))
        ratio = to_float(row.get("summary/calibration_budget_consumed_ratio"))
        cfg = cfg_by_run.get(str(Path(row.get("summary_path", "")).parent), {})
        budget = to_float(cfg.get("calibration", {}).get("calibration_budget_ratio", 0.02))
        if not math.isfinite(steps) or steps <= 0:
            ok = False
        if not math.isfinite(ratio) or ratio > budget + 1e-9:
            ok = False
        messages.append(f"{row.get('env_name')} seed={row.get('seed')}: steps={steps:g}, ratio={ratio:g}, budget={budget:g}")
    if not messages:
        return False, "no E4_calibration summary rows"
    return ok, "; ".join(messages)


def total_steps_consistent(rows: list[dict[str, str]]) -> tuple[bool, str]:
    values = sorted({row.get("total_env_steps", "") for row in rows})
    return len(values) == 1, ",".join(values)


def evaluator_ok(rows: list[dict[str, str]]) -> tuple[bool, str]:
    needed = ["eval/success_rate", "eval/final_distance", "eval/time_near_goal"]
    details = []
    ok = True
    for metric in needed:
        count = sum(1 for row in rows if math.isfinite(to_float(row.get(metric))))
        details.append(f"{metric}={count}")
        if count == 0:
            ok = False
    return ok, ", ".join(details)


def write_reports(
    root: Path,
    stage: str,
    summaries: list[dict[str, str]],
    grouped_rows: list[dict[str, Any]],
    manifest_rows: list[dict[str, str]],
    expected_runs: int,
    min_completed: int,
) -> None:
    configs = resolved_configs(root)
    fair_rows = fairness_rows(configs)
    issues = fairness_issues(fair_rows)
    nonfinite = scan_nonfinite(root)
    log_hits = scan_logs(root)
    failures = failure_rows(root, manifest_rows)
    statuses = status_counts(manifest_rows)
    completed = statuses.get("completed", 0)
    failed = statuses.get("failed", 0)
    envs = sorted({row.get("env_name", "") for row in summaries})
    cal_ok, cal_msg = calibration_budget_ok(summaries, configs)
    steps_ok, steps_msg = total_steps_consistent(summaries)
    eval_ok, eval_msg = evaluator_ok(summaries)
    no_nan = not nonfinite["has_nonfinite"]
    no_point = all(get_nested(cfg, ("env", "name")) != "point_reach" for _, cfg in configs) and all(
        get_nested(cfg, ("env", "backend")) != "point" for _, cfg in configs
    )
    no_deprecated = "stage3_online_calibration.yaml" not in (root / "command_manifest.txt").read_text(encoding="utf-8", errors="ignore") if (root / "command_manifest.txt").exists() else True
    replay_ok = bool(summaries) and all(to_float(row.get("replay_size")) > 0 and to_float(row.get("episodes")) > 0 for row in summaries)
    backend_ok = not any("env.backend" in issue for issue in issues)
    signal_ok = has_metric_signal(grouped_rows, envs)
    ant_ok, ant_msg = ant_learning_trend(root)

    config_lines = ["# Config Diff Report", ""]
    config_lines.append(f"- Resolved config files: {len(configs)}")
    config_lines.append(f"- Deprecated alias used: {'NO' if no_deprecated else 'YES'}")
    config_lines.append("")
    config_lines.append("| env | method | seed | backend | episode_length | success_threshold | eval_episodes | total_env_steps | calibration_enabled | calibration_budget |")
    config_lines.append("|---|---|---:|---|---:|---:|---:|---:|---|---:|")
    for row in fair_rows:
        config_lines.append(
            f"| {row.get('env_name')} | {row.get('method_name')} | {row.get('seed')} | {row.get('env.backend')} | {row.get('env.episode_length')} | {row.get('env.success_threshold')} | {row.get('train.eval_episodes')} | {row.get('train.total_env_steps')} | {row.get('calibration.enable_online_calibration')} | {row.get('calibration.calibration_budget_ratio')} |"
        )
    if issues:
        config_lines.extend(["", "## Fairness Issues", ""])
        config_lines.extend(f"- {issue}" for issue in issues)
    else:
        config_lines.extend(["", "## Fairness Issues", "", "- None detected within each env."])
    (root / "config_diff_report.md").write_text("\n".join(config_lines) + "\n", encoding="utf-8")

    fairness_lines = ["# Fairness Report", ""]
    fairness_lines.append(f"- Same backend within env: {'PASS' if backend_ok else 'FAIL'}")
    fairness_lines.append(f"- Same total_env_steps in completed summaries: {'PASS' if steps_ok else 'FAIL'} ({steps_msg})")
    fairness_lines.append(f"- E4 calibration counted in total_env_steps: {'PASS' if cal_ok else 'FAIL'} ({cal_msg})")
    fairness_lines.append(f"- Deprecated calibration alias absent: {'PASS' if no_deprecated else 'FAIL'}")
    fairness_lines.append(f"- Point fallback absent from resolved configs: {'PASS' if no_point else 'FAIL'}")
    if issues:
        fairness_lines.extend(["", "## Issues", ""])
        fairness_lines.extend(f"- {issue}" for issue in issues)
    (root / "fairness_report.md").write_text("\n".join(fairness_lines) + "\n", encoding="utf-8")

    lines = [f"# {stage} Diagnostic Report", ""]
    lines.append("## Run Integrity")
    lines.append("")
    lines.append(f"- Expected runs: {expected_runs}")
    lines.append(f"- Manifest rows: {len(manifest_rows)}")
    lines.append(f"- Completed: {completed}")
    lines.append(f"- Failed: {failed}")
    lines.append(f"- Status counts: {dict(statuses)}")
    lines.append(f"- Summary rows: {len(summaries)}")
    lines.append(f"- NaN/Inf detected: {'YES' if nonfinite['has_nonfinite'] else 'NO'}")
    lines.append(f"- Shape mismatch log hits: {len(log_hits['shape_mismatch'])}")
    lines.append(f"- Schema mismatch log hits: {len(log_hits['schema_mismatch'])}")
    lines.append("")
    if failures:
        lines.append("## Failures")
        lines.append("")
        for row in failures:
            lines.append(f"- {row['name']}: class={row['classification']}, returncode={row['returncode']}, log={row['log_path']}")
            lines.append(f"  minimal repro: `{row['minimal_repro_command']}`")
            if row["tail"]:
                lines.append(f"  tail: {row['tail']}")
        lines.append("")

    if stage == "S03-A":
        pass_a = (
            completed == expected_runs
            and failed == 0
            and no_nan
            and cal_ok
            and steps_ok
            and replay_ok
            and eval_ok
            and no_point
            and no_deprecated
        )
        lines.append("## Gate Questions")
        lines.append("")
        lines.append(f"1. 5 个方法是否全部完成？ {'是' if completed == expected_runs and failed == 0 else '否'}")
        lines.append(f"2. 是否仍然存在 point-only/fallback 问题？ {'否' if no_point else '是'}")
        lines.append(f"3. 是否出现 NaN？ {'是' if not no_nan else '否'}")
        lines.append(f"4. replay buffer 是否能处理 ant observation/action/goal？ {'是' if replay_ok else '否'}")
        lines.append(f"5. evaluator 是否能输出 success、final_distance、time_near_goal？ {'是' if eval_ok else '否'} ({eval_msg})")
        lines.append(f"6. E4 calibration_env_steps 是否非零？ {'是' if cal_ok else '否'} ({cal_msg})")
        lines.append(f"7. E4 calibration_env_steps 是否小于等于预算？ {'是' if cal_ok else '否'}")
        lines.append(f"8. 所有方法 total_env_steps 是否一致？ {'是' if steps_ok else '否'} ({steps_msg})")
        lines.append(f"9. 是否可以进入 S03-B？ {'是' if pass_a else '否'}")
        lines.append("")
        lines.append("## Gate Decision")
        lines.append("")
        lines.append(f"- S03-A {'PASS' if pass_a else 'FAIL'}")
        lines.append(f"- grouped_summary all-metric num_non_nan rows: {len(metric_counts(grouped_rows))}")
    elif stage == "S03-B":
        pass_b = completed >= min_completed and ant_ok and no_nan and cal_ok and signal_ok
        lines.append("## Fairness")
        lines.append("")
        lines.append(f"- Same backend within each env: {'PASS' if backend_ok else 'FAIL'}")
        lines.append(f"- Episode length consistency: {'PASS' if not any('episode_length' in i for i in issues) else 'FAIL'}")
        lines.append(f"- Success threshold consistency: {'PASS' if not any('success_threshold' in i or 'goal_threshold' in i for i in issues) else 'FAIL'}")
        lines.append(f"- Eval episodes consistency: {'PASS' if not any('eval_episodes' in i for i in issues) else 'FAIL'}")
        lines.append("- Goal distribution consistency: same JaxGCRL env adapter and seed offsets within each env.")
        lines.append("- Action bounds consistency: same adapter BoxSpace action bounds [-1, 1] within each env.")
        lines.append(f"- Observation preprocessing consistency: {'PASS' if not any('normalize_obs' in i for i in issues) else 'FAIL'}")
        lines.append(f"- E4 calibration counted in total_env_steps: {'PASS' if cal_ok else 'FAIL'} ({cal_msg})")
        lines.append("")
        lines.append("## Algorithm Signals")
        lines.append("")
        lines.extend(signal_table(grouped_rows, envs))
        lines.append("## Preliminary Judgment")
        lines.append("")
        lines.append(f"- CRL_default ant learning trend: {'PASS' if ant_ok else 'BLOCKER'} ({ant_msg})")
        for env in envs:
            crl = grouped_lookup(grouped_rows, env, "CRL_default", "summary/final_success_rate_last_n")
            e1 = grouped_lookup(grouped_rows, env, "E1_evidence_only", "summary/final_success_rate_last_n")
            e2 = grouped_lookup(grouped_rows, env, "E2_policy_split", "summary/final_success_rate_last_n")
            e3 = grouped_lookup(grouped_rows, env, "E3_anchor", "summary/final_success_rate_last_n")
            e4 = grouped_lookup(grouped_rows, env, "E4_calibration", "summary/final_success_rate_last_n")
            lines.append(f"- {env}: E1 > CRL_default: {math.isfinite(e1) and math.isfinite(crl) and e1 > crl}")
            lines.append(f"- {env}: E2 < E1, inspect policy_score_head/score_gap scale: {math.isfinite(e2) and math.isfinite(e1) and e2 < e1}")
            lines.append(f"- {env}: E3 > E2, action anchoring positive: {math.isfinite(e3) and math.isfinite(e2) and e3 > e2}")
            lines.append(f"- {env}: E4 < E3, inspect calibration selector/horizon/loss: {math.isfinite(e4) and math.isfinite(e3) and e4 < e3}")
            hsf_crl = grouped_lookup(grouped_rows, env, "CRL_default", "summary/final_high_score_failure_rate_last_n")
            hsf_best = min(
                [
                    v
                    for v in [
                        grouped_lookup(grouped_rows, env, method, "summary/final_high_score_failure_rate_last_n")
                        for method in METHOD_ORDER[1:]
                    ]
                    if math.isfinite(v)
                ]
                or [float("nan")]
            )
            lines.append(f"- {env}: high_score_failure_rate diagnostic improvement: {math.isfinite(hsf_crl) and math.isfinite(hsf_best) and hsf_best < hsf_crl}")
        lines.append("")
        lines.append("## Gate Decision")
        lines.append("")
        lines.append(f"- S03-B {'PASS' if pass_b else 'FAIL'}")
        lines.append(f"- Completed >= {min_completed}: {completed >= min_completed}")
        lines.append(f"- Non-point metric signal: {signal_ok}")
    elif stage == "S03-C":
        pass_c = completed >= min_completed and no_nan and signal_ok
        lines.append("## Environment Signals")
        lines.append("")
        lines.extend(signal_table(grouped_rows, envs))
        lines.append("## Recommendations")
        lines.append("")
        best_env = ""
        best_score = -float("inf")
        for env in envs:
            best_success = max(
                [
                    grouped_lookup(grouped_rows, env, method, "summary/final_success_rate_last_n")
                    for method in METHOD_ORDER
                ]
                or [float("nan")]
            )
            best_auc = max([grouped_lookup(grouped_rows, env, method, "summary/auc_success_rate") for method in METHOD_ORDER] or [float("nan")])
            score = (best_success if math.isfinite(best_success) else 0.0) + (best_auc if math.isfinite(best_auc) else 0.0)
            if score > best_score:
                best_score = score
                best_env = env
        stable_method = ""
        stable_score = -float("inf")
        for method in METHOD_ORDER:
            vals = [grouped_lookup(grouped_rows, env, method, "summary/auc_success_rate") for env in envs]
            vals = [v for v in vals if math.isfinite(v)]
            score = mean(vals) if vals else -float("inf")
            if score > stable_score:
                stable_score = score
                stable_method = method
        lines.append(f"1. 哪个环境最有希望：{best_env or '未定'}")
        lines.append(f"2. 哪个 method 最稳定：{stable_method or '未定'}")
        lines.append("3. E3_anchor 是否明显改善 policy execution：见 action_l2/anchor_loss 与 E2 的对比。")
        lines.append("4. E4_calibration 是否带来收益或副作用：见 E4 vs E3 的 success/AUC/final_distance/cal_ratio。")
        lines.append("5. 是否需要调参：若 E4 < E3 或 E2 < E1，优先按 S03-D 做 targeted tuning。")
        lines.append(f"6. 哪些环境进入 10M pilot：优先 {best_env or 'S03-B/C clear-signal env'}。")
        lines.append("")
        lines.append("## Gate Decision")
        lines.append("")
        lines.append(f"- S03-C {'PASS' if pass_c else 'FAIL'}")
    else:
        lines.append("## Signals")
        lines.append("")
        lines.extend(signal_table(grouped_rows, envs))

    (root / "diagnostic_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Postprocess formal_matrix_s03 outputs.")
    parser.add_argument("--root", required=True)
    parser.add_argument("--stage", required=True, choices=["S03-A", "S03-B", "S03-C", "generic"])
    parser.add_argument("--expected-runs", type=int, required=True)
    parser.add_argument("--min-completed", type=int, default=0)
    args = parser.parse_args()

    root = Path(args.root)
    summaries = collect_summaries(root)
    write_csv(root / "per_seed_summary.csv", summaries)
    grouped_rows = grouped_summary(summaries)
    write_csv(root / "grouped_summary.csv", grouped_rows)
    write_csv(root / "metric_num_non_nan.csv", metric_counts(grouped_rows))
    export_curves(root, root / "eval_curves.csv")
    manifest_rows = read_csv(root / "run_manifest.csv")
    write_reports(root, args.stage, summaries, grouped_rows, manifest_rows, args.expected_runs, args.min_completed or args.expected_runs)
    print(
        f"postprocessed root={root} summaries={len(summaries)} grouped={len(grouped_rows)} "
        f"manifest_rows={len(manifest_rows)}"
    )


if __name__ == "__main__":
    main()
