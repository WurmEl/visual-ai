from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score


ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    parser = argparse.ArgumentParser(description="Diagnostic metrics excluding flagged perceptual pairs.")
    parser.add_argument("--audit", type=Path, default=ROOT / "results" / "gpd_audit.json")
    parser.add_argument("--predictions", type=Path, default=ROOT / "results" / "adaptation" / "test_predictions.csv")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "adaptation" / "sensitivity_metrics.json")
    args = parser.parse_args()
    audit = json.loads(args.audit.resolve().read_text(encoding="utf-8"))
    excluded = set(audit["possible_cross_split_test_paths"])
    with args.predictions.resolve().open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    rows = [row for row in rows if row["split"] == "test"]
    retained = [row for row in rows if row["path"] not in excluded]
    if len({row["path"] for row in retained}) != len(retained):
        raise ValueError("Prediction export contains duplicate test identifiers.")
    result: dict[str, object] = {
        "analysis": "diagnostic exclusion of possible perceptual cross-split matches",
        "original_test_images": len(rows),
        "excluded_test_images": len(rows) - len(retained),
        "retained_test_images": len(retained),
        "models": {},
    }
    labels = np.asarray([int(row["label"]) for row in retained])
    for model in ("score_logistic", "feature_logistic", "mlp"):
        scores = np.asarray([float(row[f"{model}_probability"]) for row in retained])
        threshold = float(retained[0][f"{model}_threshold"])
        predictions = scores >= threshold
        result["models"][model] = {
            "roc_auc": float(roc_auc_score(labels, scores)),
            "accuracy": float(accuracy_score(labels, predictions)),
            "precision": float(precision_score(labels, predictions, zero_division=0)),
            "recall": float(recall_score(labels, predictions, zero_division=0)),
            "f1": float(f1_score(labels, predictions, zero_division=0)),
            "threshold": threshold,
        }
    args.output.resolve().write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
