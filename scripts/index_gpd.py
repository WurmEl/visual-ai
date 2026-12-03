from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fgaesq_project.gpd import build_manifest


def main() -> int:
    parser = argparse.ArgumentParser(description="Index a downloaded GPD directory.")
    parser.add_argument("--root", type=Path, default=ROOT / "data" / "gpd")
    parser.add_argument("--output", type=Path, default=ROOT / "data" / "gpd_manifest.csv")
    parser.add_argument(
        "--limit",
        type=int,
        help="Process only the first N candidate images (useful for a smoke test).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        help="Parallel validation/hash workers (default: up to 8).",
    )
    args = parser.parse_args()
    if not args.root.is_dir():
        raise FileNotFoundError(
            f"GPD directory not found: {args.root}. Download the partitions first; "
            "see README.md for the official links."
        )
    if args.limit is not None and args.limit <= 0:
        raise ValueError("--limit must be greater than zero.")
    summary = build_manifest(
        args.root.resolve(),
        args.output.resolve(),
        limit=args.limit,
        workers=args.workers,
    )
    print(f"Indexed {summary['images']} valid image(s) out of {summary['candidates']} candidate(s).")
    print(
        f"Classes: positive={summary['positive']}, negative={summary['negative']}; "
        f"invalid={summary['invalid']}, duplicates={summary['duplicates']}"
    )
    timing = summary["timing_seconds"]
    print(
        "Timing (seconds): "
        f"total={timing['total']:.2f}, discovery={timing['discovery']:.2f}, "
        f"validation={timing['validation']:.2f}, sha256={timing['sha256']:.2f}, "
        f"duplicate_detection={timing['duplicate_detection']:.2f}"
    )
    print(f"Validation/hash workers: {summary['workers']}")
    if summary["errors"]:
        print("Unreadable/corrupt images:")
        for error in summary["errors"][:10]:
            print(f"  {error['path']}: {error['error']}")
        if len(summary["errors"]) > 10:
            print(f"  ... and {len(summary['errors']) - 10} more; see the manifest error column.")
    print(f"Manifest written to {args.output.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
