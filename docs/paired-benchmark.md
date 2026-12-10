# Paired raw/classical/frozen FP32 diagnostic (synthetic only)

Reproduce with Python 3.13.5, NumPy 2.3.5 and PyTorch 2.10.0+cpu from the repository root:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m unittest discover -s tests -v
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m science.paired_benchmark --seed 20261210 --output runs/paired.json
```

## Frozen protocol

Load the immutable original 12-step seed-42 FP32 smoke checkpoint (original training groups 0-3), rather than requiring bit-identical retraining on arbitrary CPUs. The historical regeneration recipe and exact guard are retained separately; see [checkpoint reproducibility](fp32-reference-reproducibility.md). Require the recorded state SHA-256 `d27a55a868bb0ce6638d3f8c9deee1ec37da3094cf15a4eca2cf590e3a6f27f3` before evaluation; disable gradients and verify the state again afterwards. This is the previous toy checkpoint, not a new trained mineral model. No fitting on the benchmark calibration or holdout backgrounds.

The diagnostic uses an invented 224-channel uniform 2.10-2.30 micrometer grid. Each independent synthetic background has 16 shuffled 8x8 regions in its 32x32 core (four absent, six A-only, six B-only), a three-pixel spatial halo, varying slopes and offsets, and triangular dips with varying widths at two separated probes. Known depths are 0, 0.5, 1, 2 or 5 percentage points (pp); clean depths are checked numerically. Each group is rendered at Gaussian noise std 0, 0.004 and 0.012 (dimensionless reflectance). The same noisy core is used for all methods; only FP32 needs the real synthetic halo. The generator is not a flight noise or mineral spectral model. Pixels, noise realizations and patches within a background are correlated.

Reserve 16 calibration groups (IDs 200-215; 49,152 core spectra) and 32 held-out groups (IDs 300-331; 98,304 core spectra), both disjoint from the previous training and smoke-test groups. The classical comparator is the same quadratic Savitzky-Golay family, recalibrated for the new grid: candidates 5/9/13/17/21/25 bands, choose minimum balanced positive/negative depth MAE averaged over A/B on calibration only. Selected window 21. Freeze shared raw-calibrated thresholds A=2.695957 pp, B=2.673586 pp using <=5% empirical FPR separately on absent and directional confuser calibration controls. Apply these exact thresholds to all three methods. This tests a fixed downstream detector, NOT a matched held-out FPR operating point or the best detector for each method. No holdout tuning or threshold selection. No claims about passing the provisional project science gates.

Report absolute depth MAE against truth, weak-positive depth MAE/recall (0 < depth <=1 pp), recall, directional FPR (other feature only), absent-only FPR and combined FPR. Each target has 36,864 positive and 36,864 directional confuser cases, 24,576 both-absent cases and 24,576 weak positives. Rates use known synthetic truth, not predicted labels. All outputs must have valid depth; no selective exclusions. Aggregate group sufficient statistics and use 2,000 whole-background bootstrap resamples (seed 7103), paired indices shared across methods. Report percentile 95% intervals and all pairwise changes. These intervals characterize this synthetic generator, not independent field observations.

## Seed 20261210 held-out results

Each cell is estimate [95% background bootstrap interval]. MAE in pp; recall and directional FPR in percent.

| Feature | Method | Depth MAE | Recall | Directional FPR |
| --- | --- | ---: | ---: | ---: |
| A | Raw | 0.951 [0.879, 1.032] | 24.18 [23.64, 24.77] | 5.13 [4.48, 5.83] |
| A | Classical | 0.361 [0.339, 0.385] | 17.39 [17.18, 17.64] | 0.10 [0.04, 0.20] |
| A | FP32 | 4.893 [4.543, 5.277] | 96.51 [96.22, 96.81] | 92.04 [90.90, 93.07] |
| B | Raw | 0.948 [0.878, 1.021] | 24.43 [23.95, 24.95] | 5.21 [4.54, 5.93] |
| B | Classical | 0.361 [0.339, 0.384] | 17.49 [17.34, 17.66] | 0.08 [0.03, 0.13] |
| B | FP32 | 1.280 [1.187, 1.378] | 33.21 [31.43, 35.09] | 8.21 [7.10, 9.43] |

| Feature | FP32 minus comparator | Paired depth MAE delta (pp) | Paired recall delta (pp) | Paired directional FPR delta (pp) |
| --- | --- | ---: | ---: | ---: |
| A | Raw | +3.942 [3.663, 4.254] | +72.34 [71.93, 72.72] | +86.91 [86.21, 87.52] |
| A | Classical | +4.532 [4.204, 4.896] | +79.13 [78.86, 79.39] | +91.94 [90.83, 92.92] |
| B | Raw | +0.332 [0.308, 0.358] | +8.78 [7.39, 10.26] | +2.99 [2.52, 3.53] |
| B | Classical | +0.919 [0.847, 0.995] | +15.72 [14.08, 17.45] | +8.13 [7.06, 9.30] |

Classical minus raw depth MAE: A -0.590 [-0.647,-0.540] pp; B -0.587 [-0.638,-0.539] pp. Weak-positive MAE raw/classical/FP32: A 0.939/0.352/4.867 pp, B 0.949/0.355/1.276 pp. Directional false-positive counts raw/classical/FP32 out of 36,864 confusers: A 1891/37/33930, B 1922/29/3025. The JSON contains all metrics, exact denominators and intervals.

The frozen checkpoint fails this synthetic depth-recovery comparison: its apparent high A recall accompanies almost ubiquitous false A detections. The classical filter lowers depth error and FPR but loses recall at the shared threshold. Do not promote this smoke checkpoint to a science-approved INT8 candidate. Investigate bias and training-distribution mismatch using new development groups, compare feature-aware loss only after diagnosing the failure, and reserve a fresh test set for any revised model. Do not tune to these now-observed holdout outcomes. The experiment cannot establish field accuracy, mineral recovery, flight response, real-time throughput or power. A verified-data strong spatial-spectral comparator is still needed.

## Test evidence

65/65 tests passed (55 previous, 10 new), including exact checkpoint reconstruction, injection consistency, role/duplicate-ID checks, holdout access guard, perturbation of every held-out spectrum with no calibration change, per-negative-population calibration FPR, paired bootstrap/denominator checks, repeat evaluation, invalid depth and changed-checkpoint rejection. Two complete executions produced byte-identical JSON SHA-256 `aab2b07427458018ace4df91d55ec4a851cd15fddc79d95394efa91b82e6b0a2`. This reproducibility is observed on the stated environment. No raw records, private material, field labels, or mineral-map alignment changes included.
