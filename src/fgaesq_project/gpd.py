from __future__ import annotations

import csv
import hashlib
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from PIL import Image

from tqdm import tqdm

from .model import IMAGE_EXTENSIONS


def _image_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _validate_and_hash(path: Path) -> tuple[str | None, float, float, str | None]:
    validation_started = time.perf_counter()
    try:
        with Image.open(path) as image:
            image.verify()
    except Exception as error:
        return (
            None,
            time.perf_counter() - validation_started,
            0.0,
            f"{type(error).__name__}: {error}",
        )
    validation_seconds = time.perf_counter() - validation_started

    hash_started = time.perf_counter()
    try:
        file_hash = _image_hash(path)
    except Exception as error:
        return (
            None,
            validation_seconds,
            time.perf_counter() - hash_started,
            f"{type(error).__name__}: {error}",
        )
    return (
        file_hash,
        validation_seconds,
        time.perf_counter() - hash_started,
        None,
    )


def infer_label(path: Path) -> str | None:
    parts = {part.lower() for part in path.parts}
    if parts.intersection({"positive", "pos", "high", "good"}):
        return "positive"
    if parts.intersection({"negative", "neg", "low", "bad"}):
        return "negative"
    return None


def infer_split(path: Path) -> str:
    parts = {part.lower() for part in path.parts}
    if "test" in parts:
        return "test"
    if "train" in parts:
        return "train"
    if "val" in parts or "validation" in parts:
        return "validation"
    return "unspecified"


def build_manifest(
    dataset_root: Path,
    manifest_path: Path,
    *,
    limit: int | None = None,
    workers: int | None = None,
) -> dict[str, Any]:
    discovery_started = time.perf_counter()
    candidates = [
        path
        for path in dataset_root.rglob("*")
        if path.is_file()
        and path.suffix.lower() in IMAGE_EXTENSIONS
        and infer_label(path) is not None
    ]
    candidates.sort()
    if limit is not None:
        candidates = candidates[:limit]
    discovery_seconds = time.perf_counter() - discovery_started

    if workers is None:
        workers = min(8, max(1, os.cpu_count() or 1))
    if workers <= 0:
        raise ValueError("workers must be greater than zero.")

    rows: list[dict[str, str | int]] = []
    seen_hashes: dict[str, str] = {}
    invalid = 0
    duplicates = 0
    errors: list[dict[str, str]] = []
    validation_seconds = 0.0
    hash_seconds = 0.0
    duplicate_seconds = 0.0

    progress = tqdm(
        candidates,
        desc="Validating GPD",
        unit="image",
        dynamic_ncols=True,
        mininterval=1.0,
        miniters=100,
        total=len(candidates),
    )
    started = time.perf_counter()
    inspected: list[tuple[str | None, float, float, str | None] | None] = [
        None
    ] * len(candidates)
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {
            executor.submit(_validate_and_hash, path): index
            for index, path in enumerate(candidates)
        }
        completed_valid = 0
        completed_invalid = 0
        for future in as_completed(futures):
            index = futures[future]
            result = future.result()
            inspected[index] = result
            if result[0] is None:
                completed_invalid += 1
            else:
                completed_valid += 1
            progress.update(1)
            if progress.n % 100 == 0 or progress.n == len(candidates):
                progress.set_postfix(
                    valid=completed_valid,
                    invalid=completed_invalid,
                )
    progress.close()

    for path, result in zip(candidates, inspected):
        if result is None:
            raise RuntimeError(f"Missing inspection result for {path}")
        file_hash, image_validation_seconds, image_hash_seconds, error = result
        validation_seconds += image_validation_seconds
        hash_seconds += image_hash_seconds
        relative = path.relative_to(dataset_root)
        if error is not None or file_hash is None:
            invalid += 1
            errors.append({"path": relative.as_posix(), "error": error or "Unknown error"})
            continue

        duplicate_started = time.perf_counter()
        duplicate_of = seen_hashes.get(file_hash, "")
        if duplicate_of:
            duplicates += 1
        else:
            seen_hashes[file_hash] = relative.as_posix()
        duplicate_seconds += time.perf_counter() - duplicate_started
        rows.append(
            {
                "path": relative.as_posix(),
                "label": infer_label(path),
                "split": infer_split(path),
                "sha256": file_hash,
                "duplicate_of": duplicate_of,
            }
        )
    total_seconds = time.perf_counter() - started

    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=["path", "label", "split", "sha256", "duplicate_of", "error"],
        )
        writer.writeheader()
        for row in rows:
            row["error"] = ""
            writer.writerow(row)
        for error in errors:
            error_path = Path(error["path"])
            writer.writerow(
                {
                    "path": error["path"],
                    "label": infer_label(error_path) or "",
                    "split": infer_split(error_path),
                    "sha256": "",
                    "duplicate_of": "",
                    "error": error["error"],
                }
            )

    return {
        "images": len(rows),
        "candidates": len(candidates),
        "positive": sum(row["label"] == "positive" for row in rows),
        "negative": sum(row["label"] == "negative" for row in rows),
        "invalid": invalid,
        "duplicates": duplicates,
        "errors": errors,
        "timing_seconds": {
            "discovery": discovery_seconds,
            "validation": validation_seconds,
            "sha256": hash_seconds,
            "duplicate_detection": duplicate_seconds,
            "processing": total_seconds,
            "total": discovery_seconds + total_seconds,
        },
        "workers": workers,
    }
