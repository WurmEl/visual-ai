from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]


def average_hash(path: Path) -> int:
    with Image.open(path) as image:
        pixels = np.asarray(image.convert("L").resize((8, 8), Image.Resampling.BILINEAR))
    return int(sum((int(value) >= int(pixels.mean())) << index for index, value in enumerate(pixels.flat)))


def hamming_distance(left: int, right: int) -> int:
    return (left ^ right).bit_count()


def candidate_pairs(
    hashes: dict[str, int],
    max_hamming: int,
    limit: int | None = None,
) -> list[tuple[str, str, int]]:
    if max_hamming < 0:
        raise ValueError("max_hamming must be non-negative.")
    chunk_count = min(64, max_hamming + 1)
    chunk_width = (64 + chunk_count - 1) // chunk_count
    chunk_mask = (1 << chunk_width) - 1
    buckets: dict[tuple[int, int], list[str]] = defaultdict(list)
    for path, value in hashes.items():
        for chunk in range(chunk_count):
            buckets[(chunk, (value >> (chunk * chunk_width)) & chunk_mask)].append(path)
    pairs: set[tuple[str, str]] = set()
    for bucket_paths in buckets.values():
        for index, left in enumerate(bucket_paths):
            for right in bucket_paths[index + 1:]:
                pairs.add(tuple(sorted((left, right))))
    distances = [
        (left, right, hamming_distance(hashes[left], hashes[right]))
        for left, right in pairs
        if hamming_distance(hashes[left], hashes[right]) <= max_hamming
    ]
    distances.sort(key=lambda item: (item[2], item[0], item[1]))
    return distances if limit is None else distances[:limit]


def write_contact_sheet(
    pairs: list[tuple[str, str, int]],
    rows_by_path: dict[str, dict[str, str]],
    root: Path,
    output: Path,
) -> None:
    from PIL import ImageDraw

    cross_split = [
        pair for pair in pairs
        if rows_by_path[pair[0]]["split"] != rows_by_path[pair[1]]["split"]
    ][:24]
    if not cross_split:
        return
    canvas = Image.new("RGB", (1000, ((len(cross_split) + 1) // 2) * 260), "white")
    draw = ImageDraw.Draw(canvas)
    for index, (left, right, distance) in enumerate(cross_split):
        x = (index % 2) * 500
        y = (index // 2) * 260
        for offset, path in enumerate((left, right)):
            try:
                with Image.open(root / path) as image:
                    image = image.convert("RGB")
                    image.thumbnail((230, 180))
                    canvas.paste(image, (x + offset * 240, y))
            except Exception:
                continue
        left_row, right_row = rows_by_path[left], rows_by_path[right]
        marker = "TEST INVOLVED" if "test" in (left_row["split"], right_row["split"]) else ""
        draw.text(
            (x, y + 185),
            f"d={distance} {marker}\n"
            f"{left_row['split']} {left_row['label']} | {right_row['split']} {right_row['label']}",
            fill="black",
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output)


def write_review_csv(
    pairs: list[tuple[str, str, int]],
    rows_by_path: dict[str, dict[str, str]],
    output: Path,
) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as stream:
        fields = [
            "left", "right", "hamming_distance", "left_label", "right_label",
            "left_split", "right_split", "test_involved", "review_status", "review_notes",
        ]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for left, right, distance in pairs:
            writer.writerow({
                "left": left,
                "right": right,
                "hamming_distance": distance,
                "left_label": rows_by_path[left]["label"],
                "right_label": rows_by_path[right]["label"],
                "left_split": rows_by_path[left]["split"],
                "right_split": rows_by_path[right]["split"],
                "test_involved": "test" in (rows_by_path[left]["split"], rows_by_path[right]["split"]),
                "review_status": "",
                "review_notes": "",
            })


def pair_statistics(
    pairs: list[tuple[str, str, int]],
    rows_by_path: dict[str, dict[str, str]],
) -> dict[str, object]:
    cross_split = [
        pair for pair in pairs
        if rows_by_path[pair[0]]["split"] != rows_by_path[pair[1]]["split"]
    ]
    test_paths = sorted({
        path
        for left, right, _ in cross_split
        for path in (left, right)
        if rows_by_path[path]["split"] == "test"
    })
    return {
        "pair_count": len(pairs),
        "cross_split_pairs": len(cross_split),
        "cross_split_test_paths": test_paths,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit exact and obvious perceptual duplicates.")
    parser.add_argument("--manifest", type=Path, default=ROOT / "data" / "gpd_baseline_manifest.csv")
    parser.add_argument("--data-root", type=Path, default=ROOT / "data" / "gpd")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "gpd_audit.json")
    parser.add_argument("--max-hamming", type=int, default=4)
    parser.add_argument("--max-pairs", type=int, default=5000)
    args = parser.parse_args()
    with args.manifest.resolve().open(newline="", encoding="utf-8") as stream:
        manifest_rows = list(csv.DictReader(stream))
    manifest_errors = [row for row in manifest_rows if row.get("error")]
    rows = [row for row in manifest_rows if not row.get("error")]
    exact = defaultdict(list)
    perceptual_hashes: dict[str, int] = {}
    unreadable: list[dict[str, str]] = []
    for row in rows:
        exact[row["sha256"]].append(row)
        try:
            perceptual_hashes[row["path"]] = average_hash(args.data_root.resolve() / row["path"])
        except Exception as error:
            unreadable.append({"path": row["path"], "error": str(error)})
            continue
    conflicts = [
        {"sha256": key, "paths": [row["path"] for row in group], "labels": sorted({row["label"] for row in group})}
        for key, group in exact.items()
        if len({row["label"] for row in group}) > 1
    ]
    rows_by_path = {row["path"]: row for row in rows}
    all_pairs = candidate_pairs(perceptual_hashes, args.max_hamming)
    pairs = all_pairs[:args.max_pairs]
    pair_records = [
        {
            "left": left,
            "right": right,
            "hamming_distance": distance,
            "left_label": rows_by_path[left]["label"],
            "right_label": rows_by_path[right]["label"],
            "left_split": rows_by_path[left]["split"],
            "right_split": rows_by_path[right]["split"],
            "test_involved": "test" in (rows_by_path[left]["split"], rows_by_path[right]["split"]),
        }
        for left, right, distance in pairs
    ]
    contact_sheet = args.output.resolve().with_name("gpd_near_duplicate_contact_sheet.png")
    review_csv = args.output.resolve().with_name("gpd_near_duplicate_review.csv")
    write_contact_sheet(pairs, rows_by_path, args.data_root.resolve(), contact_sheet)
    write_review_csv(pairs, rows_by_path, review_csv)
    statistics = pair_statistics(all_pairs, rows_by_path)
    reported_statistics = pair_statistics(pairs, rows_by_path)
    complete = not manifest_errors and not unreadable
    report = {
        "manifest_rows": len(manifest_rows),
        "images": len(rows),
        "audit_complete": complete,
        "incomplete_reasons": (
            (["manifest_rows_with_errors"] if manifest_errors else [])
            + (["unreadable_or_missing_images"] if unreadable else [])
        ),
        "manifest_error_rows": manifest_errors,
        "unreadable_images": unreadable,
        "exact_duplicate_groups": sum(len(group) > 1 for group in exact.values()),
        "conflicting_exact_hash_groups": conflicts,
        "perceptual_hash": "8x8 average hash",
        "max_hamming": args.max_hamming,
        "possible_perceptual_pair_count": statistics["pair_count"],
        "reported_perceptual_pair_count": len(pairs),
        "possible_perceptual_pairs": pair_records,
        "possible_cross_split_pairs": statistics["cross_split_pairs"],
        "reported_cross_split_pairs": reported_statistics["cross_split_pairs"],
        "possible_cross_split_test_images": len(statistics["cross_split_test_paths"]),
        "possible_cross_split_test_paths": statistics["cross_split_test_paths"],
        "contact_sheet": str(contact_sheet),
        "review_csv": str(review_csv),
        "note": "Perceptual pairs are candidates, not confirmed duplicates; the established split was not modified.",
    }
    args.output.resolve().parent.mkdir(parents=True, exist_ok=True)
    args.output.resolve().write_text(json.dumps(report, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

