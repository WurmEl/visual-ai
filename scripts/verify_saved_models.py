from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from train_adaptation import SmallMLP  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Verify saved adaptation model artifacts.")
    parser.add_argument("--features", type=Path, default=ROOT / "results" / "features.npz")
    parser.add_argument("--models", type=Path, default=ROOT / "results" / "adaptation" / "models")
    parser.add_argument("--predictions", type=Path, default=ROOT / "results" / "adaptation" / "test_predictions.csv")
    parser.add_argument("--tolerance", type=float, default=1e-6)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    with np.load(args.features.resolve(), allow_pickle=False) as cache:
        paths = cache["paths"]
        features = cache["features"].astype(np.float32)
        scores = cache["scores"].astype(np.float64)
        labels = cache["labels"]
        splits = cache["splits"]
    test_indices = np.flatnonzero(splits == "test")
    model_metadata = json.loads((args.models.resolve() / "metadata.json").read_text(encoding="utf-8"))
    score_model = joblib.load(args.models.resolve() / "score_logistic.joblib")
    feature_model = joblib.load(args.models.resolve() / "feature_logistic.joblib")
    mlp = SmallMLP(features.shape[1])
    state = torch.load(args.models.resolve() / "mlp_state.pt", map_location="cpu", weights_only=True)
    mlp.load_state_dict(state)
    with np.load(args.models.resolve() / "mlp_normalization.npz", allow_pickle=False) as normalization:
        mean, scale = normalization["mean"], normalization["scale"]
    with torch.inference_mode():
        mlp_scores = torch.sigmoid(
            mlp(torch.from_numpy(((features[test_indices] - mean) / scale).astype(np.float32)))
        ).numpy()
    probabilities = {
        "score_logistic_probability": score_model.predict_proba(scores[test_indices, None])[:, 1],
        "feature_logistic_probability": feature_model.predict_proba(features[test_indices])[:, 1],
        "mlp_probability": mlp_scores,
    }
    with args.predictions.resolve().open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    expected = {
        str(paths[index]): int(labels[index])
        for index in test_indices
    }
    if len(rows) != len(expected) or {row["path"] for row in rows} != set(expected):
        raise ValueError("Saved prediction rows do not match the feature cache test identifiers.")
    if any(int(row["label"]) != expected[row["path"]] or row["split"] != "test" for row in rows):
        raise ValueError("Saved prediction labels or split assignments do not match the feature cache.")
    for column, values in probabilities.items():
        differences = [
            abs(float(row[column]) - float(value))
            for row, value in zip(sorted(rows, key=lambda row: row["path"]), values[np.argsort(paths[test_indices])])
        ]
        if max(differences) > args.tolerance:
            raise ValueError(f"{column} changed after reload: max difference {max(differences)}")
    print(json.dumps({
        "test_images": len(test_indices),
        "models_verified": sorted(probabilities),
        "max_tolerance": args.tolerance,
        "thresholds": model_metadata["thresholds"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
