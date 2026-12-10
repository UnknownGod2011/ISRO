# Stage 1 classical denoising benchmark (synthetic only)

Reproduce from the repository root with Python 3.13.5 and NumPy 2.3.5:

```sh
python -m unittest discover -s tests -v
python -m science.classical --seed 42 --output runs/classical.json
```

## Frozen experiment

The invented 81-channel uniform grid covers 2.10-2.30 micrometers; two triangular dips (A, B) have separate supports and continuum anchors. Background slope, offset and dip widths vary by group. Each group has no-dip and single-feature cases at injected depths 0.5, 1, 2 and 5 percentage points (pp), each with additive Gaussian noise standard deviations 0, 0.002, 0.005 and 0.01 in dimensionless reflectance. Clean depth is checked against the injection. There are no measured mineral spectra, flight response functions, mixed-mineral cases or field labels.

Group-specific random streams use the seed and group ID. Calibration IDs 0-31 (1,152 cases) and holdout IDs 32-95 (2,304 cases) are disjoint. Compare raw spectra against a quadratic Savitzky-Golay FIR with reflect padding and window candidates 5, 7, 9, 11. Select the minimum mean of target-specific positive and negative depth MAEs, equal weighting across the four categories, on calibration only (ties prefer shorter windows). Freeze one threshold per target on raw calibration scores: smallest threshold just above the relevant negative order statistic, satisfying empirical FPR <=5% separately on no-dip and other-feature-only controls. Use identical thresholds for raw and filtered holdout scores; do not retune for either. This raw-calibrated operating point tests a fixed downstream evaluator, not each method's best ROC operating point. Synthetic empirical limits are not scientific tolerance or confidence-bound gates.

Report paired MAE against known depth, signed change (classical minus raw), arithmetic disagreement, and a 2,000-resample percentile interval for the change, resampling entire background groups with seed 7103. Include positive, weak-positive (0 < depth <=1 pp), negative and noise strata. Directional false positives count detections of one feature when only the other is injected; combined FPR includes those confusers and no-dip controls. All labels are known by construction. A missing or invalid measured depth fails the comparison rather than silently dropping a case. Group intervals are synthetic repeatability only, not field inference.

## Seed 42 results

Calibration objective for windows 5/7/9/11: 0.591366 / 0.511875 / 0.528466 / 0.534010 pp. Selected window 7. Thresholds A/B: 2.105305 / 2.181190 pp.

| Feature | Raw all-case MAE (pp) | Classical MAE (pp) | Paired change (pp) | Group bootstrap 95% interval (pp) |
| --- | ---: | ---: | ---: | --- |
| A | 0.776064 | 0.493007 | -0.283057 | [-0.317247, -0.248852] |
| B | 0.765362 | 0.492000 | -0.273362 | [-0.312740, -0.237569] |

| Feature | Method | False positives / negatives | Directional false positives / confusers | Recall (TP / positives) |
| --- | --- | ---: | ---: | ---: |
| A | Raw | 82/1280 | 66/1024 | 386/1024 |
| A | Classical | 21/1280 | 17/1024 | 329/1024 |
| B | Raw | 66/1280 | 47/1024 | 380/1024 |
| B | Classical | 24/1280 | 19/1024 | 314/1024 |

Weak-positive MAE A: 0.724193 -> 0.452637 pp; B: 0.729602 -> 0.452962 pp. Lower error and fewer false detections coincide with lower recall at the frozen operating point. Do not infer that the smoother preserves real mineral signatures, passes the project's science gates, or is the strongest hyperspectral denoiser. A published spatial-spectral classical comparison on verified public data remains required.

## Regression evidence

47/47 tests passed (38 prior, 9 new). New tests verify quadratic reproduction in the interior, clean injection depths, unchanged selected window/thresholds/calibration scores after replacing all held-out spectra, rejection of holdout tuning and group overlap, group RNG invariance, per-direction calibration FPR, paired metric/denominator accounting, reproducibility and rejection of invalid output. No field validation, raw datasets, collaborator attachments or mineral-map registration changes. Actual USGS records and AVIRIS flight metadata remain outstanding.
