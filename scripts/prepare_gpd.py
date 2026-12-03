from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def create_split(rows: list[dict[str, str]], seed: int) -> tuple[dict[str, str], dict[str, object]]:
    usable = [row for row in rows if not row.get("error")]
    groups: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in usable:
        groups[row["sha256"] or row["path"]].append(row)
    conflicting_groups = sum(
        len({row["label"] for row in group}) > 1 for group in groups.values()
    )
    existing = {row.get("split", "") for row in usable}
    known = {"train", "validation", "test"}
    if existing and existing <= known and len(existing) == 3:
        return (
            {row["path"]: row["split"] for row in usable},
            {
                "source": "preserved_existing",
                "seed": None,
                "fractions": None,
                "conflicting_hash_groups": conflicting_groups,
            },
        )
    if not usable:
        raise ValueError("The input manifest contains no usable images.")

    targets = {"train": 0.70, "validation": 0.15, "test": 0.15}
    assignments: dict[str, str] = {}
    rng = random.Random(seed)
    for label in sorted({row["label"] for row in usable}):
        label_groups = [group for group in groups.values() if group[0]["label"] == label]
        rng.shuffle(label_groups)
        target_counts = {
            split: round(sum(len(group) for group in label_groups) * fraction)
            for split, fraction in targets.items()
        }
        assigned_counts = dict.fromkeys(targets, 0)
        for group in sorted(label_groups, key=len, reverse=True):
            split = max(
                targets,
                key=lambda candidate: target_counts[candidate] - assigned_counts[candidate],
            )
            for row in group:
                assignments[row["path"]] = split
            assigned_counts[split] += len(group)

    metadata = {
        "source": "project_created_stratified_split",
        "seed": seed,
        "fractions": targets,
        "group_key": "sha256",
        "duplicate_groups_kept_together": True,
        "usable_images": len(usable),
        "excluded_invalid_images": len(rows) - len(usable),
        "conflicting_hash_groups": conflicting_groups,
    }
    return assignments, metadata


def main() -> int:
    parser = argparse.ArgumentParser(description="Create a reproducible GPD split manifest.")
    parser.add_argument("--input", type=Path, default=ROOT / "data" / "gpd_manifest.csv")
    parser.add_argument(
        "--output", type=Path, default=ROOT / "data" / "gpd_baseline_manifest.csv"
    )
    parser.add_argument(
        "--metadata", type=Path, default=ROOT / "data" / "gpd_split_metadata.json"
    )
    parser.add_argument("--seed", type=int, default=20261124)
    args = parser.parse_args()

    rows = read_rows(args.input.resolve())
    assignments, metadata = create_split(rows, args.seed)
    fieldnames = ["path", "label", "split", "sha256", "duplicate_of", "error"]
    args.output.resolve().parent.mkdir(parents=True, exist_ok=True)
    with args.output.resolve().open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            if row.get("path") not in assignments:
                continue
            output_row = {field: row.get(field, "") for field in fieldnames}
            output_row["split"] = assignments[row["path"]]
            writer.writerow(output_row)

    args.metadata.resolve().write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Wrote {len(assignments)} usable images to {args.output.resolve()}")
    print(json.dumps(metadata, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
