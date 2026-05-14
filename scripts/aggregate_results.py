#!/usr/bin/env python
from __future__ import annotations

import argparse
import csv
from pathlib import Path


def load_latest_summary(path: Path) -> dict[str, str] | None:
    with open(path, "r", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return None
    row = dict(rows[-1])
    row["summary_path"] = str(path)
    return row


def aggregate(root: Path, output: Path) -> int:
    summaries = sorted(root.glob("**/summary.csv"))
    rows = [row for row in (load_latest_summary(path) for path in summaries) if row]
    if not rows:
        return 0
    fieldnames: list[str] = []
    for row in rows:
        for key in row.keys():
            if key not in fieldnames:
                fieldnames.append(key)
    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fieldnames})
    return len(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Aggregate ECG-CRL run summaries into one CSV.")
    parser.add_argument("--root", type=str, default="runs", help="Directory to scan for summary.csv files.")
    parser.add_argument("--output", type=str, default=None, help="Output CSV path. Defaults to <root>/experiment_results.csv.")
    args = parser.parse_args()
    root = Path(args.root)
    output = Path(args.output) if args.output else root / "experiment_results.csv"
    count = aggregate(root, output)
    print(f"aggregated_runs={count} output={output}")


if __name__ == "__main__":
    main()
