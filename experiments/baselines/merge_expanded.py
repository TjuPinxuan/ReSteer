"""Combine completed results into the active baseline comparison."""
import argparse
import csv
from pathlib import Path

from run import EXCLUDED_METHODS


def read_metrics(root, task):
    with (root / task / "metrics.csv").open(newline="") as f:
        reader = csv.DictReader(f)
        return reader.fieldnames, [
            row for row in reader if row["method"] not in EXCLUDED_METHODS
        ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original", type=Path, required=True)
    parser.add_argument("--expanded", type=Path, required=True)
    parser.add_argument("--task", required=True,
                        choices=("truthfulqa", "ultrafeedback", "toxicity-detoxify"))
    args = parser.parse_args()
    fields, original = read_metrics(args.original, args.task)
    new_fields, expanded = read_metrics(args.expanded, args.task)
    if set(fields) != set(new_fields):
        raise ValueError(f"Incompatible metric columns for {args.task}")
    previous = {r["method"] for r in original}
    rows = original + [r for r in expanded if r["method"] not in previous]
    if len({r["n"] for r in rows}) != 1:
        raise ValueError(f"Incompatible test sizes for {args.task}")
    path = args.expanded / args.task / "all-methods.csv"
    temp = path.with_suffix(".tmp")
    with temp.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


if __name__ == "__main__":
    main()
