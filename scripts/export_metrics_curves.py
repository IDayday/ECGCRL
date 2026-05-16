#!/usr/bin/env python
from __future__ import annotations

import argparse
import csv
from pathlib import Path


def load_rows(path: Path) -> list[dict[str, str]]:
    with open(path, "r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def export_curves(root: Path, output: Path) -> int:
    curve_rows: list[dict[str, str]] = []
    fieldnames: list[str] = []
    for metrics_path in sorted(root.glob("**/metrics.csv")):
        rows = load_rows(metrics_path)
        if not rows:
            continue
        run_dir = metrics_path.parent
        for row in rows:
            merged = {
                "metrics_path": str(metrics_path),
                "run_dir": str(run_dir),
                **row,
            }
            curve_rows.append(merged)
            for key in merged.keys():
                if key not in fieldnames:
                    fieldnames.append(key)
    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in curve_rows:
            writer.writerow({key: row.get(key, "") for key in fieldnames})
    return len(curve_rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Flatten all ECG-CRL metrics.csv files into a single eval_curves.csv-style table.")
    parser.add_argument("--root", type=str, required=True, help="Directory to scan for metrics.csv files.")
    parser.add_argument("--output", type=str, required=True, help="Output CSV path.")
    args = parser.parse_args()
    row_count = export_curves(Path(args.root), Path(args.output))
    print(f"rows={row_count} output={args.output}")


if __name__ == "__main__":
    main()
