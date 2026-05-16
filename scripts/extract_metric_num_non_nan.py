#!/usr/bin/env python
from __future__ import annotations

import argparse
import csv
from pathlib import Path


def extract_counts(input_path: Path, output_path: Path) -> int:
    with open(input_path, "r", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    flat_rows: list[dict[str, str]] = []
    for row in rows:
        base = {
            "env_name": row.get("env_name", ""),
            "method_name": row.get("method_name", ""),
        }
        for key, value in row.items():
            if key.endswith("/num_non_nan"):
                flat_rows.append(
                    {
                        **base,
                        "metric": key[: -len("/num_non_nan")],
                        "num_non_nan": value,
                    }
                )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["env_name", "method_name", "metric", "num_non_nan"])
        writer.writeheader()
        writer.writerows(flat_rows)
    return len(flat_rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract per-metric num_non_nan counts from grouped summary CSV.")
    parser.add_argument("--input", type=str, required=True, help="Grouped summary CSV path.")
    parser.add_argument("--output", type=str, required=True, help="Output CSV path.")
    args = parser.parse_args()
    row_count = extract_counts(Path(args.input), Path(args.output))
    print(f"rows={row_count} output={args.output}")


if __name__ == "__main__":
    main()
