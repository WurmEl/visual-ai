from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import joblib
import numpy as np
import torch
from PIL import Image, ImageDraw
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fgaesq_project.model import seed_everything  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train lightweight food-specific FGAesQ heads.")
    parser.add_argument("--features", type=Path, default=ROOT / "results" / "features.npz")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results" / "adaptation")
    parser.add_argument("--seed", type=int, default=20261124)
    parser.add_argument("--bootstrap", type=int, default=1000)
    return parser.parse_args()


def load_features(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as cache:
        data = {key: cache[key] for key in cache.files}
    if data["features"].ndim != 2 or data["features"].shape[1] != 512:
        raise ValueError("Feature cache must contain an (N, 512) feature matrix.")
    if not np.isfinite(data["features"]).all() or not np.isfinite(data["scores"]).all():
        raise ValueError("Feature cache contains non-finite values.")
    return data


def threshold_for_f1(labels: np.ndarray, scores: np.ndarray) -> float:
    candidates = np.unique(scores)[::-1]
    best = None
    for threshold in candidates:
        predictions = scores >= threshold
        key = (
            f1_score(labels, predictions, zero_division=0),
            accuracy_score(labels, predictions),
            -float(threshold),
        )
        if best is None or key > best[0]:
            best = (key, float(threshold))
    if best is None:
        raise ValueError("Cannot select a threshold from empty validation scores.")
    return best[1]


def metrics(labels: np.ndarray, scores: np.ndarray, threshold: float) -> dict[str, object]:
    predictions = scores >= threshold
    return {
        "roc_auc": float(roc_auc_score(labels, scores)),
        "accuracy": float(accuracy_score(labels, predictions)),
        "precision": float(precision_score(labels, predictions, zero_division=0)),
        "recall": float(recall_score(labels, predictions, zero_division=0)),
        "f1": float(f1_score(labels, predictions, zero_division=0)),
        "confusion_matrix": confusion_matrix(labels, predictions).tolist(),
        "threshold": float(threshold),
        "support": int(len(labels)),
    }


class SmallMLP(torch.nn.Module):
    def __init__(self, input_dim: int = 512) -> None:
        super().__init__()
        self.network = torch.nn.Sequential(
            torch.nn.Linear(input_dim, 128),
            torch.nn.ReLU(),
            torch.nn.Linear(128, 1),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.network(inputs).squeeze(-1)


def train_mlp(
    train_x: np.ndarray,
    train_y: np.ndarray,
    validation_x: np.ndarray,
    validation_y: np.ndarray,
    seed: int,
) -> tuple[SmallMLP, dict[str, int | float]]:
    seed_everything(seed)
    mean = train_x.mean(axis=0)
    scale = train_x.std(axis=0)
    scale[scale < 1e-8] = 1.0
    train_x = (train_x - mean) / scale
    validation_x = (validation_x - mean) / scale
    model = SmallMLP(train_x.shape[1])
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    loss_fn = torch.nn.BCEWithLogitsLoss()
    train_inputs = torch.from_numpy(train_x.astype(np.float32))
    train_targets = torch.from_numpy(train_y.astype(np.float32))
    validation_inputs = torch.from_numpy(validation_x.astype(np.float32))
    best_state = None
    best_loss = float("inf")
    stale = 0
    best_epoch = 0
    for epoch in range(200):
        model.train()
        optimizer.zero_grad()
        loss = loss_fn(model(train_inputs), train_targets)
        loss.backward()
        optimizer.step()
        model.eval()
        with torch.inference_mode():
            validation_loss = float(loss_fn(model(validation_inputs), torch.from_numpy(validation_y.astype(np.float32))))
        if validation_loss < best_loss - 1e-6:
            best_loss = validation_loss
            best_state = {key: value.detach().clone() for key, value in model.state_dict().items()}
            best_epoch = epoch + 1
            stale = 0
        else:
            stale += 1
            if stale >= 20:
                break
    if best_state is None:
        raise RuntimeError("MLP did not produce a validation checkpoint.")
    model.load_state_dict(best_state)
    model._phase3_norm = (mean, scale)  # type: ignore[attr-defined]
    return model, {"epochs": best_epoch, "validation_loss": best_loss}


def model_scores(model: object, x: np.ndarray) -> np.ndarray:
    if isinstance(model, Pipeline) or isinstance(model, LogisticRegression):
        return np.asarray(model.predict_proba(x)[:, 1], dtype=np.float64)
    mean, scale = model._phase3_norm  # type: ignore[attr-defined]
    with torch.inference_mode():
        return torch.sigmoid(model(torch.from_numpy(((x - mean) / scale).astype(np.float32)))).numpy()


def bootstrap_delta(
    labels: np.ndarray,
    baseline: np.ndarray,
    adapted: np.ndarray,
    seed: int,
    iterations: int,
) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    deltas = []
    indices = np.arange(len(labels))
    for _ in tqdm(range(iterations), desc="Bootstrap", leave=False):
        sample = rng.choice(indices, size=len(indices), replace=True)
        if len(np.unique(labels[sample])) < 2:
            continue
        deltas.append(roc_auc_score(labels[sample], adapted[sample]) - roc_auc_score(labels[sample], baseline[sample]))
    values = np.asarray(deltas)
    return {
        "mean": float(values.mean()),
        "lower_95": float(np.quantile(values, 0.025)),
        "upper_95": float(np.quantile(values, 0.975)),
        "iterations": int(len(values)),
    }


def main() -> int:
    args = parse_args()
    started = time.perf_counter()
    seed_everything(args.seed)
    data = load_features(args.features.resolve())
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    labels = data["labels"].astype(np.int64)
    splits = data["splits"]
    x = data["features"].astype(np.float32)
    score = data["scores"].astype(np.float64)
    train = splits == "train"
    validation = splits == "validation"
    test = splits == "test"
    if not train.any() or not validation.any() or not test.any():
        raise ValueError("Features must contain train, validation, and test rows.")
    train_indices = np.flatnonzero(train)
    rng = np.random.default_rng(args.seed)
    class_orders = {
        label: rng.permutation(train_indices[labels[train_indices] == label])
        for label in (0, 1)
    }
    results: list[dict[str, object]] = []
    predictions: dict[str, np.ndarray] = {}

    score_model = LogisticRegression(random_state=args.seed, max_iter=1000)
    score_model.fit(score[train, None], labels[train])
    score_validation = score_model.predict_proba(score[validation, None])[:, 1]
    score_test = score_model.predict_proba(score[test, None])[:, 1]
    score_threshold = threshold_for_f1(labels[validation], score_validation)
    score_result = {
        "model": "score_logistic",
        "train_size": int(train.sum()),
        "validation_f1": float(f1_score(labels[validation], score_validation >= score_threshold)),
        "validation_roc_auc": float(roc_auc_score(labels[validation], score_validation)),
        **metrics(labels[test], score_test, score_threshold),
    }
    results.append(score_result)
    predictions["score_logistic"] = score_test

    feature_model = Pipeline([
        ("standardizer", StandardScaler()),
        ("classifier", LogisticRegression(random_state=args.seed, max_iter=1000)),
    ])
    feature_model.fit(x[train], labels[train])
    feature_validation = feature_model.predict_proba(x[validation])[:, 1]
    feature_test = feature_model.predict_proba(x[test])[:, 1]
    feature_threshold = threshold_for_f1(labels[validation], feature_validation)
    results.append({
        "model": "feature_logistic",
        "train_size": int(train.sum()),
        "validation_f1": float(f1_score(labels[validation], feature_validation >= feature_threshold)),
        "validation_roc_auc": float(roc_auc_score(labels[validation], feature_validation)),
        **metrics(labels[test], feature_test, feature_threshold),
    })
    predictions["feature_logistic"] = feature_test

    mlp, mlp_config = train_mlp(x[train], labels[train], x[validation], labels[validation], args.seed)
    mlp_validation = model_scores(mlp, x[validation])
    mlp_test = model_scores(mlp, x[test])
    mlp_threshold = threshold_for_f1(labels[validation], mlp_validation)
    results.append({
        "model": "mlp",
        "train_size": int(train.sum()),
        "validation_f1": float(f1_score(labels[validation], mlp_validation >= mlp_threshold)),
        "validation_roc_auc": float(roc_auc_score(labels[validation], mlp_validation)),
        **mlp_config,
        **metrics(labels[test], mlp_test, mlp_threshold),
    })
    predictions["mlp"] = mlp_test

    for fraction in (0.25, 0.50, 1.0):
        subset = np.concatenate([
            class_orders[label][: int(round(len(class_orders[label]) * fraction))]
            for label in (0, 1)
        ])
        model = Pipeline([
            ("standardizer", StandardScaler()),
            ("classifier", LogisticRegression(random_state=args.seed, max_iter=1000)),
        ])
        model.fit(x[subset], labels[subset])
        validation_scores = model.predict_proba(x[validation])[:, 1]
        test_scores = model.predict_proba(x[test])[:, 1]
        threshold = threshold_for_f1(labels[validation], validation_scores)
        results.append({
            "model": "feature_logistic_ablation",
            "train_fraction": fraction,
            "train_size": int(len(subset)),
            "validation_f1": float(f1_score(labels[validation], validation_scores >= threshold)),
            "validation_roc_auc": float(roc_auc_score(labels[validation], validation_scores)),
            **metrics(labels[test], test_scores, threshold),
        })
        predictions[f"feature_logistic_ablation_{fraction:.2f}"] = test_scores

    baseline_validation_scores = score[validation]
    baseline_test_scores = score[test]
    baseline_threshold = threshold_for_f1(labels[validation], baseline_validation_scores)
    baseline_test_metrics = metrics(labels[test], baseline_test_scores, baseline_threshold)
    models_dir = output_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(score_model, models_dir / "score_logistic.joblib")
    joblib.dump(feature_model, models_dir / "feature_logistic.joblib")
    torch.save(mlp.state_dict(), models_dir / "mlp_state.pt")
    mlp_mean, mlp_scale = mlp._phase3_norm  # type: ignore[attr-defined]
    np.savez(models_dir / "mlp_normalization.npz", mean=mlp_mean, scale=mlp_scale)
    model_metadata = {
        "format": 1,
        "warning": "These joblib and torch artifacts are locally generated and must not be loaded from untrusted sources.",
        "seed": args.seed,
        "feature_dimension": int(x.shape[1]),
        "thresholds": {
            "baseline": baseline_threshold,
            "score_logistic": score_threshold,
            "feature_logistic": feature_threshold,
            "mlp": mlp_threshold,
        },
        "mlp": mlp_config,
    }
    (models_dir / "metadata.json").write_text(
        json.dumps(model_metadata, indent=2) + "\n", encoding="utf-8"
    )
    export_rows = []
    model_probabilities = {
        "score_logistic": score_test,
        "feature_logistic": feature_test,
        "mlp": mlp_test,
    }
    model_thresholds = {
        "score_logistic": score_threshold,
        "feature_logistic": feature_threshold,
        "mlp": mlp_threshold,
    }
    for split_name, split_mask, split_scores in (
        ("validation", validation, {
            "score_logistic": score_validation,
            "feature_logistic": feature_validation,
            "mlp": mlp_validation,
        }),
        ("test", test, model_probabilities),
    ):
        split_indices = np.flatnonzero(split_mask)
        for relative_index, source_index in enumerate(split_indices):
            row = {
                "path": str(data["paths"][source_index]),
                "label": int(labels[source_index]),
                "split": split_name,
                "fgaesq_score": float(score[source_index]),
            }
            for model_name, values in split_scores.items():
                probability = float(values[relative_index])
                row[f"{model_name}_probability"] = probability
                row[f"{model_name}_prediction"] = int(probability >= model_thresholds[model_name])
                row[f"{model_name}_threshold"] = model_thresholds[model_name]
            export_rows.append(row)
    with (output_dir / "predictions.csv").open("w", newline="", encoding="utf-8") as stream:
        fields = list(export_rows[0])
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(export_rows)
    with (output_dir / "validation_predictions.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows([row for row in export_rows if row["split"] == "validation"])
    with (output_dir / "test_predictions.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows([row for row in export_rows if row["split"] == "test"])
    for result in results:
        result["baseline_roc_auc"] = float(roc_auc_score(labels[test], baseline_test_scores))
        result["roc_auc_difference"] = float(result["roc_auc"] - result["baseline_roc_auc"])
        for metric_name in ("accuracy", "precision", "recall", "f1"):
            result[f"{metric_name}_difference"] = float(
                result[metric_name] - baseline_test_metrics[metric_name]
            )
        result["bootstrap_auc_difference"] = bootstrap_delta(
            labels[test], baseline_test_scores, predictions[result["model"] if result["model"] != "feature_logistic_ablation" else f"feature_logistic_ablation_{result['train_fraction']:.2f}"],
            args.seed, args.bootstrap,
        )
    (output_dir / "metrics.json").write_text(
        json.dumps(
            {"seed": args.seed, "runtime_seconds": time.perf_counter() - started, "results": results},
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    with (output_dir / "model_comparison.csv").open("w", newline="", encoding="utf-8") as stream:
        fields = sorted({key for result in results for key in result})
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(results)
    plt.figure(figsize=(7, 6))
    for result in results[:3]:
        scores = predictions[result["model"]]
        fpr, tpr, _ = roc_curve(labels[test], scores)
        plt.plot(fpr, tpr, label=f"{result['model']} ({result['roc_auc']:.3f})")
    plt.plot([0, 1], [0, 1], "k--")
    plt.xlabel("False-positive rate"); plt.ylabel("True-positive rate"); plt.legend(); plt.tight_layout()
    plt.savefig(output_dir / "roc_curves.png", dpi=160); plt.close()
    ablation = [result for result in results if result["model"] == "feature_logistic_ablation"]
    plt.figure(figsize=(6, 4))
    plt.plot([result["train_fraction"] for result in ablation], [result["roc_auc"] for result in ablation], marker="o")
    plt.xlabel("Training fraction"); plt.ylabel("Test ROC-AUC"); plt.tight_layout()
    plt.savefig(output_dir / "training_ablation.png", dpi=160); plt.close()
    figure, axes = plt.subplots(2, 3, figsize=(10, 7))
    for axis, result in zip(axes.flat, results):
        prediction_key = result["model"]
        if prediction_key == "feature_logistic_ablation":
            prediction_key = f"feature_logistic_ablation_{result['train_fraction']:.2f}"
        matrix = confusion_matrix(labels[test], predictions[prediction_key] >= result["threshold"])
        axis.imshow(matrix, cmap="Blues")
        axis.set_title(
            result["model"]
            if result["model"] != "feature_logistic_ablation"
            else f"ablation {result['train_fraction']:.0%}"
        )
        axis.set_xlabel("Predicted"); axis.set_ylabel("Actual")
        for row_index in range(2):
            for column_index in range(2):
                axis.text(column_index, row_index, str(matrix[row_index, column_index]), ha="center", va="center")
    figure.tight_layout()
    figure.savefig(output_dir / "confusion_matrices.png", dpi=160)
    plt.close(figure)

    mlp_test_scores = predictions["mlp"]
    mlp_threshold = next(result["threshold"] for result in results if result["model"] == "mlp")
    test_indices = np.flatnonzero(test)
    difficult = np.argsort(np.abs(mlp_test_scores - mlp_threshold))[:12]
    canvas = Image.new("RGB", (900, ((len(difficult) + 2) // 3) * 230), "white")
    draw = ImageDraw.Draw(canvas)
    for index, relative_index in enumerate(difficult):
        row = data["paths"][test_indices[relative_index]].item()
        try:
            with Image.open(ROOT / "data" / "gpd" / row) as image:
                image = image.convert("RGB")
                image.thumbnail((280, 180))
                x = (index % 3) * 300
                y = (index // 3) * 230
                canvas.paste(image, (x, y))
                draw.text(
                    (x, y + 185),
                    f"label={labels[test][relative_index]} score={mlp_test_scores[relative_index]:.3f}",
                    fill="black",
                )
        except Exception:
            continue
    canvas.save(output_dir / "difficult_examples.png")
    print(json.dumps({"runtime_seconds": time.perf_counter() - started, "results": results}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
