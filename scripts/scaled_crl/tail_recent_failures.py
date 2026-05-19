#!/usr/bin/env python3
"""Print stderr tails and repro commands for recent failed Scaled CRL runs."""

from __future__ import annotations

import argparse
from pathlib import Path

from common import read_csv_rows, tail


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_dir", required=True)
    parser.add_argument("--limit", type=int, default=5)
    parser.add_argument("--lines", type=int, default=100)
    args = parser.parse_args()
    rows = read_csv_rows(Path(args.results_dir) / "failure_manifest.csv")[-args.limit :]
    for row in rows:
        print(f"=== {row.get('run_id')} ===")
        print("reason:", row.get("reason", ""))
        print("command:", row.get("min_repro_command", ""))
        tail_path = Path(row.get("stderr_tail_path", ""))
        if tail_path.exists():
            print(tail(tail_path, args.lines))
        else:
            run_dir = Path(row.get("run_dir", ""))
            print(tail(run_dir / "stderr.log", args.lines))


if __name__ == "__main__":
    main()
