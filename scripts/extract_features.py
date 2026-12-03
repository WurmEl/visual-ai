from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fgaesq_project.model import (  # noqa: E402
    extract_batch_features,
    load_model,
    resolve_device,
    stable_image_seed,
)
from fgaesq_project.paths import default_checkpoint  # noqa: E402

FEATURE_DIM = 512
PREPROCESS_CONFIG = "DiffToken:patch_selection=random,is_train=False,per_image_seed=stable_sha256"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract frozen FGAesQ features.")
    parser.add_argument("--manifest", type=Path, default=ROOT / "data" / "gpd_baseline_manifest.csv")
    parser.add_argument("--data-root", type=Path, default=ROOT / "data" / "gpd")
    parser.add_argument("--checkpoint", type=Path, default=default_checkpoint())
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "features.npz")
    parser.add_argument(
        "--baseline-predictions",
        type=Path,
        default=ROOT / "results" / "baseline" / "predictions.csv",
    )
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=20261124)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        return [row for row in csv.DictReader(stream) if not row.get("error")]


def digest_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def manifest_digest(rows: list[dict[str, str]]) -> str:
    payload = "\n".join(
        ",".join(row.get(key, "") for key in ("path", "label", "split", "sha256"))
        for row in rows
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def metadata(args: argparse.Namespace, rows: list[dict[str, str]]) -> dict[str, object]:
    return {
        "format": 1,
        "feature_dim": FEATURE_DIM,
        "checkpoint_sha256": digest_file(args.checkpoint.resolve()),
        "manifest_sha256": manifest_digest(rows),
        "seed": args.seed,
        "preprocess_config": PREPROCESS_CONFIG,
        "count": len(rows),
    }


def load_cache(path: Path, expected: dict[str, object]) -> dict[str, np.ndarray] | None:
    if not path.is_file() or not path.with_suffix(".json").is_file():
        return None
    cached_metadata = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    if any(cached_metadata.get(key) != value for key, value in expected.items()):
        raise ValueError(
            "Feature cache metadata does not match the current checkpoint, manifest, "
            "seed, preprocessing, or feature dimension. Use --force to replace it."
        )
    with np.load(path, allow_pickle=False) as cache:
        result = {key: cache[key] for key in cache.files}
    validate_cache(result, expected["count"])
    return result


def validate_cache(cache: dict[str, np.ndarray], count: int) -> None:
    required = {"paths", "labels", "splits", "sha256", "scores", "features", "seeds"}
    if set(cache) != required:
        raise ValueError(f"Feature cache keys must be {sorted(required)}.")
    if cache["features"].shape != (count, FEATURE_DIM):
        raise ValueError(f"Expected feature shape {(count, FEATURE_DIM)}, got {cache['features'].shape}.")
    if any(len(cache[key]) != count for key in required if key != "features"):
        raise ValueError("Feature cache metadata arrays are not aligned.")
    if not np.isfinite(cache["features"]).all() or not np.isfinite(cache["scores"]).all():
        raise ValueError("Feature cache contains non-finite features or scores.")


def save_cache(path: Path, cache: dict[str, np.ndarray], cache_metadata: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **cache)
    path.with_suffix(".json").write_text(
        json.dumps(cache_metadata, indent=2) + "\n", encoding="utf-8"
    )


def main() -> int:
    args = parse_args()
    if args.batch_size <= 0:
        raise ValueError("--batch-size must be greater than zero.")
    rows = read_rows(args.manifest.resolve())
    if args.limit is not None:
        rows = rows[: args.limit]
    if not rows:
        raise ValueError("Manifest contains no usable rows.")
    output = args.output.resolve()
    expected = metadata(args, rows)
    if output.is_file() and not args.force:
        load_cache(output, expected)
        print(f"Validated existing feature cache: {output}")
        return 0

    device = resolve_device(args.device)
    model = load_model(args.checkpoint.resolve(), device)
    started = time.perf_counter()
    partial_path = output.with_suffix(".partial.npz")
    partial_metadata_path = partial_path.with_suffix(".json")
    completed: dict[int, tuple[float, np.ndarray]] = {}
    if partial_path.is_file() and partial_metadata_path.is_file() and not args.force:
        partial_metadata = json.loads(partial_metadata_path.read_text(encoding="utf-8"))
        if any(partial_metadata.get(key) != value for key, value in expected.items()):
            raise ValueError("Partial feature cache metadata does not match; use --force to discard it.")
        with np.load(partial_path, allow_pickle=False) as partial:
            for index, score, feature in zip(
                partial["indices"], partial["scores"], partial["features"]
            ):
                completed[int(index)] = (float(score), feature)
    errors: list[str] = []
    pending_indices = [index for index in range(len(rows)) if index not in completed]
    for batch_start in tqdm(
        range(0, len(pending_indices), args.batch_size), desc="Feature extraction", unit="batch"
    ):
        batch_indices = pending_indices[batch_start : batch_start + args.batch_size]
        batch = [rows[index] for index in batch_indices]
        seeds = [stable_image_seed(args.seed, row["path"]) for row in batch]
        results = extract_batch_features(
            model, [args.data_root.resolve() / row["path"] for row in batch], device, seeds=seeds
        )
        for index, row, (score, feature, error) in zip(batch_indices, batch, results):
            if error or score is None or feature is None:
                errors.append(f"{row['path']}: {error or 'missing feature'}")
                continue
            completed[index] = (score, feature.numpy().astype(np.float32, copy=False))
        if (batch_start // args.batch_size + 1) % 10 == 0:
            np.savez_compressed(
                partial_path,
                indices=np.asarray(sorted(completed)),
                scores=np.asarray([completed[index][0] for index in sorted(completed)], dtype=np.float32),
                features=np.stack([completed[index][1] for index in sorted(completed)]),
            )
            partial_metadata_path.write_text(json.dumps(expected, indent=2) + "\n", encoding="utf-8")
    if errors:
        raise RuntimeError(f"Feature extraction failed for {len(errors)} images; first error: {errors[0]}")
    if len(completed) != len(rows):
        raise RuntimeError(f"Feature extraction completed {len(completed)} of {len(rows)} images.")
    ordered_indices = list(range(len(rows)))
    scores = [completed[index][0] for index in ordered_indices]
    features = [completed[index][1] for index in ordered_indices]
    cache = {
        "paths": np.asarray([row["path"] for row in rows]),
        "labels": np.asarray([row["label"] == "positive" for row in rows], dtype=np.int8),
        "splits": np.asarray([row["split"] for row in rows]),
        "sha256": np.asarray([row["sha256"] for row in rows]),
        "scores": np.asarray(scores, dtype=np.float32),
        "features": np.stack(features),
        "seeds": np.asarray([stable_image_seed(args.seed, row["path"]) for row in rows], dtype=np.int64),
    }
    validate_cache(cache, len(rows))
    score_agreement = None
    baseline_path = args.baseline_predictions.resolve()
    if baseline_path.is_file():
        with baseline_path.open(newline="", encoding="utf-8") as stream:
            baseline = {row["path"]: float(row["score"]) for row in csv.DictReader(stream) if row.get("score")}
        differences = [
            abs(float(score) - baseline[row["path"]])
            for row, score in zip(rows, scores)
            if row["path"] in baseline
        ]
        if len(differences) != len(rows):
            raise ValueError("Baseline predictions do not cover every feature manifest row.")
        score_agreement = {
            "count": len(differences),
            "max_absolute_difference": float(max(differences)),
            "mean_absolute_difference": float(np.mean(differences)),
            "tolerance": 1e-5,
        }
        if score_agreement["max_absolute_difference"] > score_agreement["tolerance"]:
            raise ValueError(f"Feature scores disagree with baseline beyond tolerance: {score_agreement}")
    save_cache(
        output,
        cache,
        expected
        | {
            "runtime_seconds": time.perf_counter() - started,
            "device": str(device),
            "baseline_score_agreement": score_agreement,
        },
    )
    partial_path.unlink(missing_ok=True)
    partial_metadata_path.unlink(missing_ok=True)
    print(f"Wrote {len(rows)} feature vectors to {output}")
    print(f"Feature shape: {cache['features'].shape}; runtime: {time.perf_counter() - started:.2f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
