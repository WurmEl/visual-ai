from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]


def average_hash(path: Path) -> int:
    with Image.open(path) as image:
        pixels = np.asarray(image.convert("L").resize((8, 8), Image.Resampling.BILINEAR))
    return int(sum((int(value) >= int(pixels.mean())) << index for index, value in enumerate(pixels.flat)))


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit exact and obvious perceptual duplicates.")
    parser.add_argument("--manifest", type=Path, default=ROOT / "data" / "gpd_baseline_manifest.csv")
    parser.add_argument("--data-root", type=Path, default=ROOT / "data" / "gpd")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "gpd_audit.json")
    parser.add_argument("--max-hamming", type=int, default=4)
    args = parser.parse_args()
    with args.manifest.resolve().open(newline="", encoding="utf-8") as stream:
        rows = [row for row in csv.DictReader(stream) if not row.get("error")]
    exact = defaultdict(list)
    perceptual = defaultdict(list)
    for row in rows:
        exact[row["sha256"]].append(row)
        try:
            perceptual[average_hash(args.data_root.resolve() / row["path"])].append(row)
        except Exception:
            continue
    conflicts = [
        {"sha256": key, "paths": [row["path"] for row in group], "labels": sorted({row["label"] for row in group})}
        for key, group in exact.items()
        if len({row["label"] for row in group}) > 1
    ]
    near_groups = [
        {"hash": str(key), "paths": [row["path"] for row in group], "splits": sorted({row["split"] for row in group})}
        for key, group in perceptual.items()
        if len(group) > 1
    ]
    report = {
        "images": len(rows),
        "exact_duplicate_groups": sum(len(group) > 1 for group in exact.values()),
        "conflicting_exact_hash_groups": conflicts,
        "obvious_perceptual_duplicate_groups": near_groups,
        "note": "Perceptual groups are diagnostic only; the established split was not modified.",
    }
    args.output.resolve().parent.mkdir(parents=True, exist_ok=True)
    args.output.resolve().write_text(json.dumps(report, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

