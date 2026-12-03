from __future__ import annotations

import hashlib
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch


INFERENCE_ROOT = Path(__file__).resolve().parents[2] / "FG-IAA" / "FGAesQ_Inference"
if str(INFERENCE_ROOT) not in sys.path:
    sys.path.insert(0, str(INFERENCE_ROOT))

from utils.DiffToken import DiffToken  # noqa: E402
from utils.FGAesQ import FGAesQ  # noqa: E402


IMAGE_EXTENSIONS = {".bmp", ".jpeg", ".jpg", ".png", ".webp"}


def resolve_device(requested: str = "auto") -> torch.device:
    requested = requested.lower()
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(
            f"CUDA was requested ({requested}), but this PyTorch installation "
            "does not report CUDA availability."
        )
    return torch.device(requested)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % (2**32 - 1))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False


def stable_image_seed(base_seed: int, image_key: str) -> int:
    digest = hashlib.sha256(image_key.encode("utf-8")).digest()
    return (base_seed + int.from_bytes(digest[:8], "big")) % (2**32 - 1)


def _state_dict(checkpoint: Any) -> dict[str, torch.Tensor]:
    if isinstance(checkpoint, dict):
        for key in ("state_dict", "model_state_dict", "model"):
            candidate = checkpoint.get(key)
            if isinstance(candidate, dict):
                checkpoint = candidate
                break
    if not isinstance(checkpoint, dict) or not checkpoint:
        raise ValueError("Checkpoint does not contain a non-empty state dictionary.")
    if not all(isinstance(key, str) for key in checkpoint):
        raise ValueError("Checkpoint state dictionary keys must be strings.")
    return checkpoint


def load_model(checkpoint_path: Path, device: torch.device) -> FGAesQ:
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"FGAesQ checkpoint not found: {checkpoint_path}")

    model = FGAesQ(pretrained_path=None)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state_dict = _state_dict(checkpoint)
    incompatible = model.load_state_dict(state_dict, strict=False)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise RuntimeError(
            "Checkpoint does not match the official FGAesQ model. "
            f"Missing keys: {incompatible.missing_keys[:5]}; "
            f"unexpected keys: {incompatible.unexpected_keys[:5]}"
        )
    return model.to(device).eval()


def preprocess_image(
    model: FGAesQ,
    image_path: Path,
    *,
    preprocessor: DiffToken | None = None,
    seed: int | None = None,
) -> tuple[torch.Tensor, ...]:
    from PIL import Image

    if seed is not None:
        seed_everything(seed)
    with Image.open(image_path) as image:
        image = image.convert("RGB")
        if preprocessor is None:
            preprocessor = DiffToken(clip_model=model.clip_model, patch_selection="random")
        return preprocessor.process_image(image, is_train=False)


def infer_batch(
    model: FGAesQ,
    image_paths: list[Path],
    device: torch.device,
    *,
    seeds: list[int] | None = None,
) -> list[tuple[float | None, str]]:
    if seeds is not None and len(seeds) != len(image_paths):
        raise ValueError("seeds must have one entry per image path.")

    preprocessor = DiffToken(clip_model=model.clip_model, patch_selection="random")
    prepared: list[tuple[int, torch.Tensor, torch.Tensor, torch.Tensor]] = []
    results: list[tuple[float | None, str]] = [(None, "") for _ in image_paths]
    for index, image_path in enumerate(image_paths):
        try:
            tensors = preprocess_image(
                model,
                image_path,
                preprocessor=preprocessor,
                seed=seeds[index] if seeds is not None else None,
            )
            prepared.append((index, *tensors))
        except Exception as error:
            results[index] = (None, f"{type(error).__name__}: {error}")

    if not prepared:
        return results

    patches = torch.stack([item[1] for item in prepared]).to(device)
    pos_embeds = torch.stack([item[2] for item in prepared]).to(device)
    masks = torch.stack([item[3] for item in prepared]).to(device)
    with torch.inference_mode():
        scores = model(patches, pos_embeds, masks).squeeze(-1).detach().cpu().tolist()
    for (index, _, _, _), score in zip(prepared, scores):
        results[index] = (float(score), "")
    return results


def extract_batch_features(
    model: FGAesQ,
    image_paths: list[Path],
    device: torch.device,
    *,
    seeds: list[int] | None = None,
) -> list[tuple[float | None, torch.Tensor | None, str]]:
    if seeds is not None and len(seeds) != len(image_paths):
        raise ValueError("seeds must have one entry per image path.")

    preprocessor = DiffToken(clip_model=model.clip_model, patch_selection="random")
    prepared: list[tuple[int, torch.Tensor, torch.Tensor, torch.Tensor]] = []
    results: list[tuple[float | None, torch.Tensor | None, str]] = [
        (None, None, "") for _ in image_paths
    ]
    for index, image_path in enumerate(image_paths):
        try:
            tensors = preprocess_image(
                model,
                image_path,
                preprocessor=preprocessor,
                seed=seeds[index] if seeds is not None else None,
            )
            prepared.append((index, *tensors))
        except Exception as error:
            results[index] = (None, None, f"{type(error).__name__}: {error}")

    if not prepared:
        return results

    patches = torch.stack([item[1] for item in prepared]).to(device)
    pos_embeds = torch.stack([item[2] for item in prepared]).to(device)
    masks = torch.stack([item[3] for item in prepared]).to(device)
    with torch.inference_mode():
        features, (_, scores) = model(patches, pos_embeds, masks, flag=True)
        features = features.detach().cpu()
        scores = scores.squeeze(-1).detach().cpu().tolist()
    for output_index, ((index, _, _, _), score) in enumerate(zip(prepared, scores)):
        results[index] = (float(score), features[output_index], "")
    return results


def infer_image(
    model: FGAesQ,
    image_path: Path,
    device: torch.device,
    *,
    return_features: bool = False,
    seed: int | None = None,
) -> tuple[float, torch.Tensor | None]:
    patches, pos_embed, mask = preprocess_image(model, image_path, seed=seed)
    patches = patches.unsqueeze(0).to(device)
    pos_embed = pos_embed.unsqueeze(0).to(device)
    mask = mask.unsqueeze(0).to(device)

    with torch.inference_mode():
        if return_features:
            features, (_, scores) = model(patches, pos_embed, mask, flag=True)
            return float(scores.squeeze().item()), features.squeeze(0).detach().cpu()
        scores = model(patches, pos_embed, mask)
        return float(scores.squeeze().item()), None
