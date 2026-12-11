# Prespecified feature loss versus plain L1 (development only)

## Matched experiment

Run with Python 3.13.5, NumPy 2.3.5 and PyTorch 2.10.0+cpu:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m unittest discover -s tests -v
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m science.feature_loss --output runs/feature-loss.json
```

One feature loss was specified before execution, without a weight sweep: spectral L1 plus the mean over A/B of (mean absolute depth error on known positives + mean ReLU(predicted depth) on known target-absent controls). Depth in this loss is the signed fraction 1 - R/C, not percentage points; the fixed coefficient is 1.0. Target-absent includes both no-dip and other-feature-only spectra. The additional term is one-sided on negatives, so excessive negative depth is a potential failure, not evidence of preserved spectra. Depth computation is differentiable and rejects invalid continuum/probe values. Only the loss differs between arms.

Both arms use the high-varied schedule of the preceding factorial experiment: seeds 42/43/44, 12 distinct training backgrounds per fit, 12 Adam updates, lr=0.001, white-noise std 0.012 and amplitude 0.018 sinusoid with balanced three phases. No early stopping, feature-weight selection or extra updates. The paired initial-state hashes, schedules and every input/target byte hash match. Training starts afresh, not from the failed toy checkpoint. Six fits, 72 total updates. Keep the same synthetic spatial geometry, FP32 graph and signed correction path.

Train IDs 400-411; calibration 450-457; previously inspected development 500-515. Same seed 20261211. Reserved 600-631 are never generated or evaluated. No previous holdout is reused. Each development group has three noise cases, 0/0.004/0.012 white noise, yielding 49,152 spectra per method/fit across 16 backgrounds, 18,432 positives and directional confusers per target, 12,288 both-absent cases. Training corruption and development corruption differ as in the prior ablation. These are invented absorption features, not minerals.

## Two distinct detection evaluations

1. Calibration-frozen operating points: independently fit one threshold per target and fit/method on the eight calibration backgrounds, targeting an empirical FPR <=5% separately on both-absent and directional confuser populations. Select the classical quadratic Savitzky-Golay window on calibration balanced depth MAE only (21 bands). The achieved development FPRs need not coincide. Apply frozen thresholds without retuning, and report recall, both negative-population FPRs and signed clean-confuser bias. Negative calibrated thresholds are possible for biased scores; they do not establish physically meaningful absorption.
2. Descriptive development ROC functional: prespecify exactly 5% directional confuser FPR for every method/fit and calculate recall at that rate, using fractional credit at a tied score boundary (linear ROC interpolation). This is an evaluation statistic, not a deployment threshold or calibration procedure. Report both-absent FPR at that same ROC point; it is not separately constrained to 5%. No development-derived threshold is retained or used on any later data. Both metrics use known synthetic labels. Depth MAE does not depend on thresholds.

Compute 1,000 paired whole-background bootstrap replicates (seed 7103), including re-evaluation of the ROC functional within each replicate. Average three training-seed metrics within each paired resample; intervals are conditional on these three fits, not population-level uncertainty across training seeds or independent acquisitions. Identity and classical controls are deterministic. Per-fit metrics, all bootstrap intervals and contrasts, frozen thresholds, calibration scores and training hashes are included in the generated JSON. No field or deployment claims.

## Development results

Rates below are percent, depth MAE is percentage points (pp). ROC recall is evaluated at exactly 5% directional FPR for every row.

| Feature | Method | Depth MAE | Frozen recall | Frozen directional FPR | ROC recall @5% directional FPR | ROC both-absent FPR |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| A | Zero | 0.875 | 23.95 | 4.07 | 26.43 | 5.74 |
| A | Classical | 0.338 | 46.47 | 4.50 | 58.07 | 5.30 |
| A | L1 | 1.150 | 23.99 | 4.11 | 26.24 | 5.69 |
| A | Feature | 3.251 | 26.10 | 4.78 | 26.76 | 5.38 |
| B | Zero | 0.887 | 23.80 | 4.52 | 24.92 | 5.14 |
| B | Classical | 0.338 | 45.16 | 4.02 | 56.78 | 5.11 |
| B | L1 | 0.923 | 23.83 | 4.53 | 24.96 | 5.13 |
| B | Feature | 2.797 | 25.56 | 4.84 | 25.99 | 5.14 |

| Feature minus L1 | Depth MAE change [95% CI] pp | ROC recall change [95% CI] pp | ROC weak recall change [95% CI] pp |
| --- | ---: | ---: | ---: |
| A | +2.101 [1.916,2.296] | +0.52 [-0.37,1.61] | -0.33 [-0.72,0.18] |
| B | +1.875 [1.735,2.020] | +1.03 [0.20,1.80] | +0.29 [-0.02,0.59] |

Clean confuser signed depth (true depth zero): L1 A/B -0.569/-0.006 pp; feature A/B -3.141/-2.616 pp. The one-sided penalty suppresses positive false dips but overcorrects into negative depth on these clean controls. The depth MAE penalty is substantial in all three training runs; the small recall change at matched FPR does not justify adoption. Weak-positive depth MAE L1 versus feature: A 1.144 vs 3.242 pp; B 0.911 vs 2.784 pp. Classical has lower depth MAE and much higher matched-FPR recall than either learned arm. This is evidence against this particular fixed-weight loss at this budget and distribution, not against all feature-aware methods. No claim of superiority on real spectra or stronger spatial-spectral methods.

## Reproducibility and decision

88/88 unit tests passed (79 previous, 9 new), including differentiable depth, known false-dip penalty/gradient, invalid continuum/loss, exact matched-FPR ties and weighted resampling, calibration-only access, reserved-role rejection, actual matched-fit byte hashes and development evaluation without threshold retuning. Guarded complete repeat observed 72 training, 8 calibration, 16 development calls and zero reserved calls. Both complete JSON reports have SHA-256 `f33238c3a9256090dea77c41bea6c9f0688360094e96f9813dabdfc1c9fb4152` on the stated environment. No raw data, checkpoint or private material is committed.

Reject this prespecified feature loss for promotion. Preserve the negative result; INT8 and full-model hardware freeze remain HOLD. Neither learned arm passes the depth comparison. Do not open reserved IDs 600-631. Any future loss change is a new explicitly specified development experiment, not a post-hoc retune of this one. Data retrieval and flight-specific verification remain outstanding; the 1995 map stays separate from the 1997 imagery.
