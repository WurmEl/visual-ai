from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def load_script(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_split_keeps_duplicate_group_together() -> None:
    prepare = load_script("prepare_gpd")
    rows = [
        {"path": "a.jpg", "label": "positive", "sha256": "same", "split": "", "error": ""},
        {"path": "b.jpg", "label": "positive", "sha256": "same", "split": "", "error": ""},
        {"path": "c.jpg", "label": "negative", "sha256": "other", "split": "", "error": ""},
    ]
    assignments, _ = prepare.create_split(rows, 7)
    assert assignments["a.jpg"] == assignments["b.jpg"]


def test_adaptation_metrics_match_sklearn_shape() -> None:
    adaptation = load_script("train_adaptation")
    labels = np.asarray([0, 0, 1, 1])
    scores = np.asarray([0.1, 0.4, 0.6, 0.9])
    threshold = adaptation.threshold_for_f1(labels, scores)
    result = adaptation.metrics(labels, scores, threshold)
    assert result["roc_auc"] == 1.0
    assert result["confusion_matrix"] == [[2, 0], [0, 2]]


def test_feature_cache_rejects_bad_alignment() -> None:
    extraction = load_script("extract_features")
    cache = {
        "paths": np.asarray(["a"]),
        "labels": np.asarray([1]),
        "splits": np.asarray(["train"]),
        "sha256": np.asarray(["x"]),
        "scores": np.asarray([1.0]),
        "features": np.zeros((1, extraction.FEATURE_DIM), dtype=np.float32),
        "seeds": np.asarray([1]),
    }
    extraction.validate_cache(cache, 1)
    cache["features"] = np.zeros((2, extraction.FEATURE_DIM), dtype=np.float32)
    try:
        extraction.validate_cache(cache, 1)
    except ValueError:
        pass
    else:
        raise AssertionError("Invalid feature cache shape was accepted")


def test_feature_cache_rejects_configuration_mismatch(tmp_path: Path) -> None:
    extraction = load_script("extract_features")
    cache_path = tmp_path / "features.npz"
    cache = {
        "paths": np.asarray(["a"]),
        "labels": np.asarray([1]),
        "splits": np.asarray(["train"]),
        "sha256": np.asarray(["x"]),
        "scores": np.asarray([1.0]),
        "features": np.zeros((1, extraction.FEATURE_DIM), dtype=np.float32),
        "seeds": np.asarray([1]),
    }
    metadata = {"seed": 1, "feature_dim": extraction.FEATURE_DIM, "count": 1}
    extraction.save_cache(cache_path, cache, metadata)
    assert extraction.load_cache(cache_path, metadata) is not None
    try:
        extraction.load_cache(
            cache_path,
            {"seed": 2, "feature_dim": extraction.FEATURE_DIM, "count": 1},
        )
    except ValueError:
        pass
    else:
        raise AssertionError("Cache configuration mismatch was accepted")


def test_perceptual_hamming_distance_and_candidate_threshold() -> None:
    audit = load_script("audit_gpd")
    assert audit.hamming_distance(0, 0) == 0
    assert audit.hamming_distance(0, 3) == 2
    pairs = audit.candidate_pairs({"a": 0, "b": 1, "c": 1 << 20}, 1, 10)
    assert ("a", "b", 1) in pairs
    assert all(distance <= 1 for _, _, distance in pairs)


def test_audit_reporting_limit_does_not_change_aggregate_counts() -> None:
    audit = load_script("audit_gpd")
    hashes = {"a": 0, "b": 1, "c": 2, "d": 1 << 20}
    rows = {
        "a": {"split": "train"},
        "b": {"split": "test"},
        "c": {"split": "validation"},
        "d": {"split": "train"},
    }
    complete = audit.candidate_pairs(hashes, 1)
    limited = audit.candidate_pairs(hashes, 1, 1)
    full_stats = audit.pair_statistics(complete, rows)
    limited_stats = audit.pair_statistics(limited, rows)
    assert full_stats["pair_count"] >= limited_stats["pair_count"]
    assert full_stats["cross_split_pairs"] != limited_stats["cross_split_pairs"]
    assert full_stats["cross_split_test_paths"] == ["b"]
