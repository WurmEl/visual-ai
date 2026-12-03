# FGAesQ Food Photography

This project evaluates and will eventually adapt the pretrained
[FGAesQ](https://github.com/yzc-ippl/FG-IAA) image-aesthetic model to food
photography from the Gourmet Photography Dataset (GPD). The current phase
covers environment setup, dataset preparation, reproducible baseline
evaluation, frozen-feature extraction, and lightweight food-specific
adaptation. Full-model fine-tuning is not implemented.

## Repository structure

- `FG-IAA/`: original FGAesQ implementation, kept as close as possible to the
  authors' code.
- `src/fgaesq_project/`: project-specific model loading, inference, and GPD
  indexing, split, and evaluation helpers.
- `scripts/`: setup checks, image inference, feature verification, manifest
  generation, split preparation, and baseline evaluation.
- `checkpoints/`: local pretrained weights; ignored by Git.
- `data/gpd/`: local GPD files; ignored by Git.
- `data/samples/`: local smoke-test images; ignored by Git.
- `results/`: generated outputs; ignored by Git.

## Windows setup

FGAesQ's released requirements currently pin PyTorch 2.6.0 and CLIP. Python
3.12 is recommended for those wheels. From the repository root in PowerShell:

```powershell
py install 3.12  # only if Python 3.12 is not already installed
Remove-Item -Recurse -Force .venv  # only when replacing an incompatible venv
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install setuptools==75.8.0
python -m pip install --no-build-isolation -r FG-IAA\FGAesQ_Inference\requirements.txt
```

The pinned CLIP source package still imports `pkg_resources` during its build;
the setuptools pin and `--no-build-isolation` keep that official dependency
install reproducible without modifying the research code.

The requirements use the standard PyTorch package index. If `nvidia-smi`
reports a working NVIDIA driver, verify the installed wheel with:

```powershell
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available()); print(torch.version.cuda)"
```

On a CPU-only machine, the same code automatically uses CPU when
`--device auto` is selected. If the standard PyTorch install does not provide
a compatible CUDA wheel for the installed driver, install the matching wheel
from the [official PyTorch selector](https://pytorch.org/get-started/locally/)
instead of changing the research code.

Validated on this Windows machine: Python `3.12.10`, PyTorch
`2.7.1+cu128`, torchvision `0.22.1+cu128`, CUDA runtime `12.8`, and an NVIDIA
RTX 5060 Laptop GPU (`sm_120`). The authors' PyTorch `2.6.0` pin was tested
first, but its CUDA 12.4 wheel does not contain kernels for `sm_120`; the
CUDA override below is therefore required for this GPU:

```powershell
python -m pip install --force-reinstall `
  --index-url https://download.pytorch.org/whl/cu128 `
  torch==2.7.1 torchvision==0.22.1
python -m pip install --force-reinstall `
  --index-url https://pypi.org/simple `
  numpy==2.0.1 pillow==11.2.1 setuptools==75.8.0
```

## Pretrained checkpoint

Download `FGAesQ.pt` from the official
[Hugging Face model](https://huggingface.co/yzc002/FGAesQ) and save it as:

```text
checkpoints\FGAesQ.pt
```

The official model also loads OpenAI CLIP ViT-B/16. On first construction,
CLIP may download its visual backbone into its normal cache. Check the
checkpoint and environment with:

```powershell
python scripts\check_setup.py
```

## Inference

Score one image or all supported images below a directory:

```powershell
python scripts\run_inference.py `
  --input data\samples `
  --output results\sample_scores.csv `
  --device auto
```

The CSV contains the image path, predicted score (on the released 1--10
distribution expectation), and an explicit error column. An image that fails
to decode or preprocess is not silently assigned a score.

## GPD download and manifest

The official [GPA repository](https://github.com/Openning07/GPA) identifies
GPD as a non-commercial research/educational dataset. It reports 24,000
resized images:

| Partition | Positive | Negative | Total |
|---|---:|---:|---:|
| Train | 11,791 | 9,809 | 21,600 |
| Test | 1,311 | 1,089 | 2,400 |

Download the official **Positive Partition (Resized)** and **Negative
Partition (Resized)** using the Google Drive links in that repository, or use
its listed Jianguoyun mirrors. Extract them under `data\gpd\`, preserving
positive/negative directory names. The links are:

- Positive: `https://drive.google.com/open?id=1hQUtgNBXijFP1ET82AazlhxQ6Rz38DgY`
- Negative: `https://drive.google.com/open?id=1vlPalmsrkHRUJ3razt4tR-V3w7FJGrqi`

If Google Drive requires an interactive login or download confirmation,
download the two archives in a browser, accept the dataset access terms, and
extract them manually. Do not commit the archives or images.

Create a reusable manifest after extraction:

```powershell
python scripts\index_gpd.py `
  --root data\gpd `
  --output data\gpd_manifest.csv
```

The indexer displays processed images, total images, processing rate, ETA,
valid/invalid counts, and duplicate counts using `tqdm`. It uses up to eight
bounded worker threads for independent Pillow validation and SHA-256 reads,
then performs deterministic duplicate resolution and manifest writing in path
order. Use `--workers 1` for serial processing or `--limit 1000` for a smoke
test.

The manifest records relative paths, positive/negative labels, any `train`,
`test`, or `validation` directory split, SHA-256 hashes, invalid images, and
duplicates. Invalid or corrupted images are retained with an `error` value
instead of stopping the complete index. If the downloaded layout does not
contain split directories, the manifest marks the split as `unspecified`; it
does not invent a test split. The command prints separate wall-clock timing
and validation, hashing, and duplicate-detection timings.

## Phase 2: reproducible baseline evaluation

The extracted GPD layout has no reliable train/test directory markers, so the
published split cannot be reconstructed from the downloaded partitions alone.
Create a project-owned, fixed-seed stratified split:

```powershell
python scripts\prepare_gpd.py `
  --input data\gpd_manifest.csv `
  --output data\gpd_baseline_manifest.csv `
  --metadata data\gpd_split_metadata.json `
  --seed 20261124
```

This creates 70% train, 15% validation, and 15% test partitions. Exact
duplicate SHA-256 groups are assigned to a single split. This is our
reproducible split, not the original published GPD split, and its metadata is
saved beside the manifest. The test set is not used for threshold selection.

Run the pretrained baseline:

```powershell
python scripts\evaluate_baseline.py `
  --manifest data\gpd_baseline_manifest.csv `
  --data-root data\gpd `
  --output-dir results\baseline `
  --checkpoint checkpoints\FGAesQ.pt `
  --device auto `
  --batch-size 64 `
  --seed 20261124
```

The evaluator:

- reuses the official FGAesQ model and `DiffToken` preprocessing;
- seeds Python, NumPy, PyTorch, and per-image preprocessing;
- caches completed predictions in `results\baseline\predictions.csv`;
- selects a score threshold using validation F1/accuracy only;
- reports test ROC-AUC, accuracy, precision, recall, F1, confusion matrix, and
  positive/negative mean scores;
- writes `metrics.json`, `score_distributions.png`, `roc_curve.png`,
  `confusion_matrix.png`, and `example_predictions.png`.

The original preprocessing uses random patch selection for oversized images.
The evaluation keeps that method and makes its random choices reproducible per
image. Small GPU floating-point differences can remain when changing batch
size or hardware; use the same seed, device, and batch size for exact reruns.

## Feature extraction verification

The official implementation uses `feature_dim = 512` and supports
`model(..., flag=True)`, returning features and scores. Verify both on local
images:

```powershell
python scripts\verify_features.py `
  --input data\samples `
  --checkpoint checkpoints\FGAesQ.pt `
  --device auto
```

The command prints the finite aesthetic score and feature shape for every
image. It does not train a food-specific head.

## Phase 3: frozen-feature adaptation

Audit exact and obvious perceptual duplicates without changing the established
split:

```powershell
python scripts\audit_gpd.py `
  --manifest data\gpd_baseline_manifest.csv `
  --data-root data\gpd `
  --output results\gpd_audit.json `
  --max-hamming 4 `
  --max-pairs 5000
```

The audit records conflicting exact hashes and perceptual candidate pairs
using true Hamming distance rather than exact perceptual-hash equality. It
also writes `results\gpd_near_duplicate_contact_sheet.png`. A perceptual
match is not proof of image identity; the established split is never
modified. The current manifest has two exact hash groups with conflicting
positive/negative labels. These rows remain in the train split and are not
silently relabeled. Aggregate counts are computed from all candidate pairs;
`--max-pairs` limits only the saved examples and contact sheet. The audit also
writes `results\gpd_near_duplicate_review.csv`, whose blank review fields can
be filled manually with `confirmed_duplicate`, `unrelated`, or `uncertain`.

Extract and cache all frozen 512-dimensional FGAesQ features:

```powershell
python scripts\extract_features.py `
  --manifest data\gpd_baseline_manifest.csv `
  --data-root data\gpd `
  --checkpoint checkpoints\FGAesQ.pt `
  --baseline-predictions results\baseline\predictions.csv `
  --output results\features.npz `
  --device auto `
  --batch-size 64 `
  --seed 20261124
```

The NPZ cache stores paths, labels, splits, hashes, per-image seeds,
aesthetic scores, and features. A JSON sidecar validates the checkpoint
hash, manifest contents, preprocessing configuration, seed, and feature
dimension. Interrupted runs use `features.partial.npz` and can resume only
when that metadata still matches. Extracted scores are checked against the
baseline predictions with a `1e-5` absolute tolerance.

Train the score-only logistic baseline, frozen-feature logistic model, MLP,
and 25%/50%/100% nested training-data ablations:

```powershell
python scripts\train_adaptation.py `
  --features results\features.npz `
  --output-dir results\adaptation `
  --seed 20261124 `
  --bootstrap 1000
```

Standardization is fitted on training data only. Thresholds and early
stopping use validation data only; the test set is evaluated once. Results
and paired bootstrap ROC-AUC differences are written to
`results\adaptation\metrics.json` and `model_comparison.csv`, with ROC and
training-ablation plots. The command also saves locally generated model
artifacts under `results\adaptation\models\` and aligned prediction exports.
These artifacts are excluded from Git.

Verify that reloaded artifacts reproduce the exported predictions:

```powershell
python scripts\verify_saved_models.py
```

The saved `joblib` and PyTorch files are generated locally and must only be
loaded from trusted files. A diagnostic sensitivity analysis can exclude test
images involved in possible cross-split perceptual matches without changing
the primary results or thresholds:

```powershell
python scripts\sensitivity_analysis.py
```

The primary metrics remain those in `results\adaptation\metrics.json`; the
sensitivity output is not used for model selection.

Generate deterministic, report-ready qualitative examples from the saved
test predictions:

```powershell
python scripts\create_qualitative_sheets.py
```

This writes four contact sheets under
`results\adaptation\qualitative\`: both models correct, baseline wrong/MLP
correct, baseline correct/MLP wrong, and borderline cases. Selection is
seeded and based only on saved predictions and the validation-selected
thresholds.

## Current status and next phase

Implemented: project-local paths, checkpoint loading with compatibility
checks, CPU/CUDA device selection, explicit-error CSV inference, GPD
manifesting, reproducible split preparation, cache validation, duplicate
auditing, cached baseline evaluation, 512-dimensional frozen-feature
extraction, score/feature/MLP adaptation, ablations, bootstrap intervals,
report plots, model persistence/reload verification, aligned prediction
exports, and diagnostic near-duplicate contact sheets.

Not implemented: full-model fine-tuning or a final academic report. The
current adaptation experiments are lightweight classification heads over
frozen released features.
