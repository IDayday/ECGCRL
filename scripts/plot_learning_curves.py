#!/usr/bin/env python
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def load_metrics(path: Path) -> list[dict[str, str]]:
    with open(path, "r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def to_float(row: dict[str, str], key: str, default: float = 0.0) -> float:
    try:
        return float(row.get(key, default))
    except (TypeError, ValueError):
        return default


def plot(root: Path, output_dir: Path, metric: str) -> int:
    grouped: dict[tuple[str, str], list[list[tuple[float, float]]]] = defaultdict(list)
    for metrics_path in sorted(root.glob("**/metrics.csv")):
        rows = load_metrics(metrics_path)
        if not rows:
            continue
        env_name = rows[-1].get("env_name", "unknown_env")
        method_name = rows[-1].get("method_name", metrics_path.parent.parent.name)
        series = [(to_float(row, "env_step"), to_float(row, metric)) for row in rows if metric in row]
        if series:
            grouped[(env_name, method_name)].append(series)

    output_dir.mkdir(parents=True, exist_ok=True)
    figure_count = 0
    for (env_name, method_name), seeds in grouped.items():
        plt.figure(figsize=(6, 4))
        common_steps = sorted({step for seed in seeds for step, _ in seed})
        if not common_steps:
            continue
        aligned = []
        for seed in seeds:
            seed_map = {step: value for step, value in seed}
            last = 0.0
            values = []
            for step in common_steps:
                if step in seed_map:
                    last = seed_map[step]
                values.append(last)
            aligned.append(values)
        data = np.asarray(aligned, dtype=np.float32)
        mean = np.mean(data, axis=0)
        sem = np.std(data, axis=0, ddof=1) / np.sqrt(max(1, data.shape[0])) if data.shape[0] > 1 else np.zeros_like(mean)
        x = np.asarray(common_steps, dtype=np.float32)
        plt.plot(x, mean, label=method_name)
        plt.fill_between(x, mean - sem, mean + sem, alpha=0.2)
        plt.xlabel("Environment steps")
        plt.ylabel(metric)
        plt.title(f"{env_name} | {method_name}")
        plt.tight_layout()
        out_path = output_dir / f"{env_name}__{method_name}__{metric.replace('/', '_')}.png"
        plt.savefig(out_path, dpi=160)
        plt.close()
        figure_count += 1
    return figure_count


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot ECG-CRL learning curves from metrics.csv files.")
    parser.add_argument("--root", type=str, default="runs", help="Directory to scan for metrics.csv files.")
    parser.add_argument("--output-dir", type=str, default="runs/plots", help="Directory for PNG outputs.")
    parser.add_argument("--metric", type=str, default="eval/success_rate", help="Metric column to plot.")
    args = parser.parse_args()
    count = plot(Path(args.root), Path(args.output_dir), args.metric)
    print(f"figures={count} output_dir={args.output_dir}")


if __name__ == "__main__":
    main()
