from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

from PIL import Image, ImageDraw


ROOT = Path(__file__).resolve().parents[1]


def select_rows(rows: list[dict[str, str]], category: str, seed: int, count: int) -> list[dict[str, str]]:
    selected = []
    for row in rows:
        label = int(row["label"])
        baseline_pred = int(float(row["fgaesq_score"]) >= float(row["baseline_threshold"]))
        mlp_pred = int(float(row["mlp_probability"]) >= float(row["mlp_threshold"]))
        correct_baseline = baseline_pred == label
        correct_mlp = mlp_pred == label
        if category == "both_correct" and not (correct_baseline and correct_mlp):
            continue
        if category == "baseline_wrong_mlp_correct" and not (not correct_baseline and correct_mlp):
            continue
        if category == "baseline_correct_mlp_wrong" and not (correct_baseline and not correct_mlp):
            continue
        if category == "borderline":
            score_distance = abs(float(row["fgaesq_score"]) - float(row["baseline_threshold"])) / 9.0
            probability_distance = abs(float(row["mlp_probability"]) - float(row["mlp_threshold"]))
            row["_borderline_distance"] = str(min(score_distance, probability_distance))
        rank = hashlib.sha256(f"{seed}:{row['path']}".encode("utf-8")).hexdigest()
        row["_rank"] = rank
        selected.append(row)
    if category == "borderline":
        return sorted(selected, key=lambda row: (float(row["_borderline_distance"]), row["path"]))[:count]
    return sorted(selected, key=lambda row: (row["_rank"], row["path"]))[:count]


def write_sheet(rows: list[dict[str, str]], category: str, root: Path, output: Path) -> None:
    columns, rows_per_page = 3, 4
    cell_width, cell_height = 360, 250
    canvas = Image.new("RGB", (columns * cell_width, rows_per_page * cell_height), "white")
    draw = ImageDraw.Draw(canvas)
    for index, row in enumerate(rows):
        x = (index % columns) * cell_width
        y = (index // columns) * cell_height
        try:
            with Image.open(root / row["path"]) as image:
                image = image.convert("RGB")
                image.thumbnail((340, 185))
                canvas.paste(image, (x + 10, y + 8))
        except Exception as error:
            draw.text((x + 10, y + 8), f"Image unavailable: {error}", fill="red")
        label = "positive" if int(row["label"]) else "negative"
        baseline_pred = "positive" if int(float(row["fgaesq_score"]) >= float(row["baseline_threshold"])) else "negative"
        mlp_pred = "positive" if int(float(row["mlp_probability"]) >= float(row["mlp_threshold"])) else "negative"
        draw.text(
            (x + 10, y + 198),
            f"{row['path'][:42]}\n"
            f"true={label} | FGAesQ={float(row['fgaesq_score']):.3f} -> {baseline_pred}\n"
            f"MLP p={float(row['mlp_probability']):.3f} -> {mlp_pred}",
            fill="black",
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output)


def main() -> int:
    parser = argparse.ArgumentParser(description="Create deterministic qualitative prediction sheets.")
    parser.add_argument("--predictions", type=Path, default=ROOT / "results" / "adaptation" / "test_predictions.csv")
    parser.add_argument("--data-root", type=Path, default=ROOT / "data" / "gpd")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results" / "adaptation" / "qualitative")
    parser.add_argument("--baseline-metrics", type=Path, default=ROOT / "results" / "baseline" / "metrics.json")
    parser.add_argument("--seed", type=int, default=20261124)
    parser.add_argument("--per-category", type=int, default=12)
    args = parser.parse_args()
    with args.predictions.resolve().open(newline="", encoding="utf-8") as stream:
        rows = [row for row in csv.DictReader(stream) if row["split"] == "test"]
    if not rows:
        raise ValueError("No test predictions found.")
    baseline_metrics = json.loads(args.baseline_metrics.resolve().read_text(encoding="utf-8"))
    baseline_threshold = str(baseline_metrics["validation_threshold"])
    for row in rows:
        row["baseline_threshold"] = baseline_threshold
    categories = {
        "both_correct": "both_correct.png",
        "baseline_wrong_mlp_correct": "baseline_wrong_mlp_correct.png",
        "baseline_correct_mlp_wrong": "baseline_correct_mlp_wrong.png",
        "borderline": "borderline.png",
    }
    manifest = []
    for category, filename in categories.items():
        selected = select_rows(rows, category, args.seed, args.per_category)
        write_sheet(selected, category, args.data_root.resolve(), args.output_dir.resolve() / filename)
        for row in selected:
            manifest.append({"category": category, "path": row["path"]})
    with (args.output_dir.resolve() / "selection.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["category", "path"])
        writer.writeheader()
        writer.writerows(manifest)
    print(f"Generated {len(categories)} sheets and {len(manifest)} selected examples.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
