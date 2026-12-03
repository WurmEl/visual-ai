# Phase 3/4 Experiment Summary

This is an implementation summary, not the final academic report. All
reported values below were measured with seed `20261124` on the existing
project-created GPD split.

## Correctness audit

- 24,000 readable images; train/validation/test counts are 16,800/3,600/3,600.
- Exact SHA-256 groups remain within one split.
- Two exact-hash groups contain conflicting positive/negative labels. They
  remain unchanged in the train split and are reported by
  `results/gpd_audit.json`.
- The improved audit uses true Hamming distance on 64-bit 8x8 average hashes
  with threshold 4. The complete audit found 13,009 possible perceptual
  pairs, of which 5,000 are saved as bounded review examples. There are
  5,911 complete cross-split candidate pairs and 563 possible affected test
  images. These are possible perceptual matches, not confirmed duplicates;
  contact-sheet/manual review is required before calling them leakage. The
  split was not changed and the audit completed with no unreadable files.
- Baseline metrics were recomputed with scikit-learn and match the original
  report: test ROC-AUC `0.9162718913`, accuracy `0.8467`, precision `0.8317`,
  recall `0.9012`, and F1 `0.8650`.

## Frozen feature extraction

- Checkpoint: `yzc002/FGAesQ/FGAesQ.pt`
- Feature shape: `(24000, 512)`
- Device: RTX 5060 Laptop GPU, PyTorch `2.7.1+cu128`
- Runtime: `1974.88` seconds
- Inference errors: `0`
- Maximum absolute difference from cached baseline scores:
  `5.0e-11` (tolerance `1.0e-5`)

## Test results

| Model | Train size | ROC-AUC | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|
| Original FGAesQ / score logistic | 16,800 | 0.9163 | 0.8467 | 0.8317 | 0.9012 | 0.8650 |
| Feature logistic regression | 16,800 | 0.9732 | 0.9119 | 0.9103 | 0.9302 | 0.9201 |
| Frozen-feature MLP | 16,800 | 0.9778 | 0.9192 | 0.9122 | 0.9424 | 0.9271 |

The MLP had the highest validation F1 (`0.9302`) and validation ROC-AUC
(`0.9746`), so it is the validation-selected model. Its held-out test
ROC-AUC was `0.9777944509`. The direct full-test ROC-AUC difference from the
baseline is exactly `+0.0615225595`. The paired-bootstrap mean difference is
`+0.0613083650` (95% CI `[+0.0537340486, +0.0688529692]`); these are different
estimands and both use the same 3,600 test identifiers and labels. The test
set was not used for model selection.

## Training-size ablation

| Training fraction | Images | Test ROC-AUC | Test F1 |
|---:|---:|---:|---:|
| 25% | 4,200 | 0.9616 | 0.9053 |
| 50% | 8,400 | 0.9680 | 0.9141 |
| 100% | 16,800 | 0.9732 | 0.9193 |

Paired bootstrap intervals for ROC-AUC differences versus the original
continuous-score baseline use 1,000 resamples of the fixed test set:

- Feature logistic: difference `+0.0567`, 95% CI `[+0.0489, +0.0642]`.
- MLP: difference `+0.0613`, 95% CI `[+0.0537, +0.0689]`.
- Feature logistic, 25%: difference `+0.0450`, 95% CI `[+0.0374, +0.0523]`.
- Feature logistic, 50%: difference `+0.0515`, 95% CI `[+0.0438, +0.0588]`.
- Feature logistic, 100%: difference `+0.0567`, 95% CI `[+0.0489, +0.0642]`.

Results and full configurations are in `results/adaptation/metrics.json`.
No encoder parameters were updated; the adaptation models use frozen
features only.

## Phase 4 reproducibility artifacts

The rerun saved `score_logistic.joblib`, `feature_logistic.joblib`,
`mlp_state.pt`, `mlp_normalization.npz`, and `metadata.json` under
`results/adaptation/models/`. Reload verification succeeded for all 3,600
test images with maximum probability difference below `1e-6`. The aligned
exports are `results/adaptation/test_predictions.csv` and
`validation_predictions.csv`; rows are keyed by image path rather than array
position.

The complete-audit diagnostic exclusion analysis removes 563 possible test
images and retains 3,037 images. The resulting diagnostic metrics are stored
in `results/adaptation/sensitivity_metrics.json`. It is not a corrected
result: possible perceptual matches are not confirmed duplicates, and no
model or threshold was tuned with this analysis. The primary test results
above remain unchanged.

## Qualitative prediction examples

Four deterministic contact sheets are generated from the saved 3,600-image
test export under `results/adaptation/qualitative/`:

- `both_correct.png`
- `baseline_wrong_mlp_correct.png`
- `baseline_correct_mlp_wrong.png`
- `borderline.png`

Each example includes the ground-truth label, original FGAesQ score and
class, and adapted MLP probability and class. The selection illustrates
prediction differences only; it does not establish which visual properties
caused a prediction.

## Limitations

The split is project-created rather than the original published GPD split.
The perceptual duplicate audit is diagnostic and intentionally conservative;
an average-hash distance does not establish semantic identity. Candidate
counts are therefore not leakage counts. The optional review CSV leaves all
candidate statuses blank and requires manual evidence before marking a pair
as confirmed. Conflicting exact labels and possible cross-split near
duplicates should be discussed before treating these results as a final
academic conclusion. Results were measured only on GPD and do not establish
performance on other food-photography datasets.
