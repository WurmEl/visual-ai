from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image, ImageDraw
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fgaesq_project.model import (  # noqa: E402
    infer_batch,
    load_model,
    resolve_device,
    stable_image_seed,
)
from fgaesq_project.paths import default_checkpoint  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate pretrained FGAesQ on GPD.")
    parser.add_argument("--manifest", type=Path, default=ROOT / "data" / "gpd_baseline_manifest.csv")
    parser.add_argument("--data-root", type=Path, default=ROOT / "data" / "gpd")
    parser.add_argument("--checkpoint", type=Path, default=default_checkpoint())
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results" / "baseline")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=20261124)
    parser.add_argument("--limit", type=int, help="Process only the first N manifest rows.")
    parser.add_argument("--force", action="store_true", help="Ignore cached predictions.")
    return parser.parse_args()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def write_predictions(path: Path, rows: Iterable[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["path", "label", "split", "sha256", "score", "error", "seed"]
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def manifest_sha256(rows: list[dict[str, str]]) -> str:
    payload = "\n".join(
        ",".join(row.get(key, "") for key in ("path", "label", "split", "sha256"))
        for row in rows
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def binary_metrics(labels: np.ndarray, predictions: np.ndarray) -> dict[str, float | int | list[list[int]]]:
    tp = int(np.sum((labels == 1) & (predictions == 1)))
    tn = int(np.sum((labels == 0) & (predictions == 0)))
    fp = int(np.sum((labels == 0) & (predictions == 1)))
    fn = int(np.sum((labels == 1) & (predictions == 0)))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "accuracy": float((tp + tn) / len(labels)) if len(labels) else 0.0,
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "confusion_matrix": [[tn, fp], [fn, tp]],
        "support": int(len(labels)),
    }


def roc_auc(labels: np.ndarray, scores: np.ndarray) -> float:
    positives = scores[labels == 1]
    negatives = scores[labels == 0]
    if not len(positives) or not len(negatives):
        return float("nan")
    comparisons = positives[:, None] - negatives[None, :]
    return float((np.sum(comparisons > 0) + 0.5 * np.sum(comparisons == 0)) / comparisons.size)


def roc_curve(labels: np.ndarray, scores: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    order = np.argsort(-scores, kind="mergesort")
    sorted_labels = labels[order]
    sorted_scores = scores[order]
    positives = max(1, int(np.sum(labels == 1)))
    negatives = max(1, int(np.sum(labels == 0)))
    tpr = [0.0]
    fpr = [0.0]
    index = 0
    true_positive = 0
    false_positive = 0
    while index < len(sorted_labels):
        score = sorted_scores[index]
        while index < len(sorted_labels) and sorted_scores[index] == score:
            if sorted_labels[index] == 1:
                true_positive += 1
            else:
                false_positive += 1
            index += 1
        tpr.append(true_positive / positives)
        fpr.append(false_positive / negatives)
    return np.asarray(fpr), np.asarray(tpr)


def choose_threshold(labels: np.ndarray, scores: np.ndarray) -> tuple[float, dict[str, float | int | list[list[int]]]]:
    best_threshold = float(scores[0])
    best_metrics: dict[str, float | int | list[list[int]]] | None = None
    best_key: tuple[float, float, float] | None = None
    for threshold in sorted(set(float(score) for score in scores), reverse=True):
        metrics = binary_metrics(labels, (scores >= threshold).astype(np.int64))
        key = (float(metrics["f1"]), float(metrics["accuracy"]), -threshold)
        if best_key is None or key > best_key:
            best_key = key
            best_threshold = threshold
            best_metrics = metrics
    if best_metrics is None:
        raise ValueError("Could not select a validation threshold.")
    return best_threshold, best_metrics


def save_plots(
    records: list[dict[str, object]],
    threshold: float,
    output_dir: Path,
) -> None:
    labels = np.asarray([int(record["label"]) for record in records])
    scores = np.asarray([float(record["score"]) for record in records])
    output_dir.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(8, 5))
    for label, name, color in [(0, "Negative", "tab:orange"), (1, "Positive", "tab:blue")]:
        values = scores[labels == label]
        plt.hist(values, bins=25, alpha=0.65, label=name, color=color)
    plt.axvline(threshold, color="black", linestyle="--", label=f"validation threshold={threshold:.3f}")
    plt.xlabel("Predicted aesthetic score")
    plt.ylabel("Image count")
    plt.title("GPD FGAesQ score distributions")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "score_distributions.png", dpi=160)
    plt.close()

    fpr, tpr = roc_curve(labels, scores)
    plt.figure(figsize=(6, 6))
    plt.plot(fpr, tpr, label=f"ROC-AUC={roc_auc(labels, scores):.4f}")
    plt.plot([0, 1], [0, 1], "k--", linewidth=1)
    plt.xlabel("False-positive rate")
    plt.ylabel("True-positive rate")
    plt.title("GPD FGAesQ ROC curve")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(output_dir / "roc_curve.png", dpi=160)
    plt.close()

    predictions = (scores >= threshold).astype(np.int64)
    matrix = np.asarray(binary_metrics(labels, predictions)["confusion_matrix"])
    plt.figure(figsize=(5, 4))
    plt.imshow(matrix, cmap="Blues")
    plt.xticks([0, 1], ["Negative", "Positive"])
    plt.yticks([0, 1], ["Negative", "Positive"])
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("GPD test confusion matrix")
    for row in range(2):
        for column in range(2):
            plt.text(column, row, str(matrix[row, column]), ha="center", va="center")
    plt.colorbar()
    plt.tight_layout()
    plt.savefig(output_dir / "confusion_matrix.png", dpi=160)
    plt.close()

    examples = []
    for category, mask in (
        ("correct_positive", (labels == 1) & (predictions == 1)),
        ("correct_negative", (labels == 0) & (predictions == 0)),
        ("incorrect_positive", (labels == 0) & (predictions == 1)),
        ("incorrect_negative", (labels == 1) & (predictions == 0)),
    ):
        selected = [record for record, keep in zip(records, mask) if keep][:3]
        examples.extend((category, record) for record in selected)

    if examples:
        canvas = Image.new("RGB", (900, ((len(examples) + 2) // 3) * 230), "white")
        draw = ImageDraw.Draw(canvas)
        for index, (category, record) in enumerate(examples):
            image_path = Path(str(record["absolute_path"]))
            try:
                with Image.open(image_path) as image:
                    image = image.convert("RGB")
                    image.thumbnail((280, 180))
                    x = (index % 3) * 300
                    y = (index // 3) * 230
                    canvas.paste(image, (x, y))
                    draw.text(
                        (x, y + 185),
                        f"{category}: score={float(record['score']):.3f}",
                        fill="black",
                    )
            except Exception:
                continue
        canvas.save(output_dir / "example_predictions.png")


def main() -> int:
    args = parse_args()
    if args.batch_size <= 0:
        raise ValueError("--batch-size must be greater than zero.")
    manifest_path = args.manifest.resolve()
    data_root = args.data_root.resolve()
    output_dir = args.output_dir.resolve()
    manifest_rows = read_csv(manifest_path)
    rows = [row for row in manifest_rows if not row.get("error")]
    if args.limit is not None:
        rows = rows[: args.limit]
    if not rows:
        raise ValueError("Manifest contains no usable rows.")
    if {row.get("split") for row in rows} - {"train", "validation", "test"}:
        raise ValueError("Manifest must contain train, validation, and test splits.")

    prediction_path = output_dir / "predictions.csv"
    cache_metadata_path = output_dir / "cache_metadata.json"
    current_cache_metadata = {
        "format": 2,
        "checkpoint_sha256": file_sha256(args.checkpoint.resolve()),
        "manifest_sha256": manifest_sha256(rows),
        "seed": args.seed,
        "preprocess_config": "DiffToken:patch_selection=random,is_train=False,per_image_seed=stable_sha256",
    }
    cached: dict[tuple[str, str, int], dict[str, str]] = {}
    if prediction_path.is_file() and not args.force:
        if not cache_metadata_path.is_file():
            raise ValueError("Prediction cache has no metadata. Re-run with --force to rebuild it.")
        cache_metadata = json.loads(cache_metadata_path.read_text(encoding="utf-8"))
        if cache_metadata != current_cache_metadata:
            raise ValueError(
                "Prediction cache metadata does not match the current checkpoint, manifest, "
                "seed, or preprocessing. Re-run with --force to rebuild it."
            )
        for row in read_csv(prediction_path):
            cached[(row["path"], row["sha256"], int(row["seed"]))] = row

    predictions: dict[str, dict[str, str]] = {}
    pending = []
    for row in rows:
        key = (row["path"], row["sha256"], args.seed)
        cached_row = cached.get(key)
        if cached_row is not None and (cached_row.get("score") or cached_row.get("error")):
            predictions[row["path"]] = {
                **cached_row,
                "label": row["label"],
                "split": row["split"],
                "sha256": row["sha256"],
                "path": row["path"],
                "seed": str(args.seed),
            }
        else:
            pending.append(row)

    started = time.perf_counter()
    device = resolve_device(args.device)
    if pending:
        model = load_model(args.checkpoint.resolve(), device)
        for start in tqdm(range(0, len(pending), args.batch_size), desc="Baseline inference", unit="batch"):
            batch_rows = pending[start : start + args.batch_size]
            paths = [data_root / row["path"] for row in batch_rows]
            seeds = [stable_image_seed(args.seed, row["path"]) for row in batch_rows]
            batch_results = infer_batch(model, paths, device, seeds=seeds)
            for row, (score, error), seed in zip(batch_rows, batch_results, seeds):
                predictions[row["path"]] = {
                    "path": row["path"],
                    "label": row["label"],
                    "split": row["split"],
                    "sha256": row["sha256"],
                    "score": "" if score is None else f"{score:.10f}",
                    "error": error,
                    "seed": str(args.seed),
                }
            if (start // args.batch_size + 1) % 10 == 0:
                write_predictions(
                    prediction_path,
                    [
                        {
                            **predictions[row["path"]],
                            "label": row["label"],
                            "split": row["split"],
                        }
                        for row in rows
                        if row["path"] in predictions
                    ],
                )
        write_predictions(
            prediction_path,
            [
                {
                    **predictions[row["path"]],
                    "label": row["label"],
                    "split": row["split"],
                }
                for row in rows
                if row["path"] in predictions
            ],
        )
    runtime_seconds = time.perf_counter() - started

    prediction_rows = [predictions[row["path"]] for row in rows]
    valid_rows = [row for row in prediction_rows if row["score"] and not row["error"]]
    if not valid_rows:
        raise RuntimeError("No valid predictions were produced.")
    write_predictions(
        prediction_path,
        [
            {
                **predictions[row["path"]],
                "label": row["label"],
                "split": row["split"],
            }
            for row in rows
        ],
    )
    cache_metadata_path.write_text(
        json.dumps(current_cache_metadata, indent=2) + "\n", encoding="utf-8"
    )

    validation = [row for row in valid_rows if row["split"] == "validation"]
    test = [row for row in valid_rows if row["split"] == "test"]
    if not validation or not test:
        raise ValueError("Both validation and test images are required.")
    validation_labels = np.asarray([row["label"] == "positive" for row in validation], dtype=np.int64)
    validation_scores = np.asarray([float(row["score"]) for row in validation])
    threshold, validation_metrics = choose_threshold(validation_labels, validation_scores)
    test_labels = np.asarray([row["label"] == "positive" for row in test], dtype=np.int64)
    test_scores = np.asarray([float(row["score"]) for row in test])
    test_predictions = (test_scores >= threshold).astype(np.int64)
    test_metrics = binary_metrics(test_labels, test_predictions)

    report_records = []
    for row in test:
        report_records.append(
            {
                **row,
                "label": int(row["label"] == "positive"),
                "score": float(row["score"]),
                "absolute_path": str(data_root / row["path"]),
            }
        )
    save_plots(report_records, threshold, output_dir)

    split_means = {}
    for split in ("train", "validation", "test"):
        split_rows = [row for row in valid_rows if row["split"] == split]
        split_means[split] = {
            "count": len(split_rows),
            "positive_mean_score": float(np.mean(
                [float(row["score"]) for row in split_rows if row["label"] == "positive"]
            )) if any(row["label"] == "positive" for row in split_rows) else None,
            "negative_mean_score": float(np.mean(
                [float(row["score"]) for row in split_rows if row["label"] == "negative"]
            )) if any(row["label"] == "negative" for row in split_rows) else None,
        }

    metrics = {
        "checkpoint": "yzc002/FGAesQ/FGAesQ.pt",
        "checkpoint_path": str(args.checkpoint.resolve()),
        "manifest": str(manifest_path),
        "seed": args.seed,
        "batch_size": args.batch_size,
        "device": str(device),
        "torch_version": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "runtime_seconds": runtime_seconds,
        "cached_predictions": len(rows) - len(pending),
        "inference_errors": len(prediction_rows) - len(valid_rows),
        "split_counts": dict(Counter(row["split"] for row in valid_rows)),
        "split_score_means": split_means,
        "validation_threshold": threshold,
        "validation_metrics_at_selected_threshold": validation_metrics,
        "test_roc_auc": roc_auc(test_labels, test_scores),
        "test_metrics": test_metrics,
    }
    (output_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(metrics, indent=2))
    print(f"Outputs written to {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
