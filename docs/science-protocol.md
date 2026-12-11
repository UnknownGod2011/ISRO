# Weak-absorption restoration evaluation

Protocol v1 is a review draft, dated 2026-12-12. No real split, specimen allocation, label manifest or detector operating point has been approved. The [machine-readable eligibility record](data-qualification.json) has zero accepted field labels and zero accepted laboratory records. The development group guard for 600–631 remains closed.

## Source and population

- **Native scene pilot.** Use the exact JPL `f970619t01p02_r02_sc03` native reflectance product only when JPL's band eligibility and invalid sample conventions are documented. Use the [existing pilot](cuprite-unlabeled-pilot.md). Before its first run record one ROI (at most 4096 pixels), one contiguous valid interval of at least 21 bands and two wavelength-ordered neutral probe triples. Compare raw, fixed SG21 and PCA3 on the input-defined complete cases. Report signed shifts and coverage. Reference is the untreated observation, so the pilot cannot measure restoration error.
- **Laboratory controlled-depth track.** Obtain the USGS v7 KGa-1 and GDS82 specimen records, matching wavelength/FWHM files and source metadata. Start with the [AV97 smoke validator](usgs-av97-smoke.md). Qualify additional physical specimens, documented mixtures, independently target-absent negative material and confusers before selecting methods. Preserve explicit missing-channel masks and ordered spectral support. Use the original lab spectrum or pre-corruption constructed signal as the only clean truth; qualify documented negatives independently for each mineral. An injected depth is truth for the construct and is separate from mineral abundance.
- **Field labels.** Require an acquisition-matched geometry product or independent preregistered alignment with holdout controls. Use [the source audit](cuprite-label-qualification.md), dates, NAD27 handling, sample representativeness and detection limits to decide pixel eligibility. Keep mixtures and unknowns explicit. Keep the 1995 mineral map as context for the 1997 scene.
- **Provenance lock.** The approved manifest must record canonical acquisition and physical-specimen IDs, every mixture constituent, data and transformation SHA-256s, wavelength/FWHM/response lineage, units, mask rules, footprints, per-mineral truth evidence, roles, noise configuration, uncertainties, reuse rights and eligibility reasons. A measured content digest identifies bytes. Attribution or matching bands cannot supply the missing conventions.

## Splits and independent groups

Use `science.splits.validate_splits` with the full source footprints plus halos for registered field roles. Use `science.splits.validate_specimen_splits` for reviewed lab IDs, all mixture constituents and exact reflectance receipts. All train, validation/model selection, quantization calibration and final test roles must be present and disjoint. Within a role, group replicate instruments, noise draws and connected groups of shared mixture constituents. Record group counts by mineral, positive/negative/confuser class, severity and weak depth stratum before scoring. Distinct records under one physical specimen or overlapping footprints do not increase independent sample size. Do not fit PCA bases across test cores, normalization, spectral probes, a noise estimator, templates, detector thresholds or scales on final data. A per-core unsupervised PCA transform can act on one noisy input as part of the frozen inference algorithm.

The final assessment requires enough independent groups for the predeclared intervals. As a best-case floor, observing zero false positives in 59 independent binary confuser trials puts the one-sided exact 95% upper bound below 5%; 58 does not. Pixel-level replication within a group cannot substitute for these trials. Estimate required group counts for the depth and recall contrasts from development variances and paired group resampling before freezing. With too few groups per target or population, mark the criterion inconclusive. Use grouped, paired bootstrap across independent blocks/specimens, stratifying by acquisition and corruption when supported. Record the random seed, number of draws, weighting and numerator/denominator for each result.

## Comparators and measurement

Compare raw identity, masked three-tap, calibration-selected SG, strong conventional low-rank and the FP32 signed residual on identical eligible input, masks, corruption seeds and truth. Use finite nonnegative reflectance with positive continuum according to the [existing validator](../science/depth.py). Freeze wavelength-aware continuum shoulders and a common population before predictions. Use signed depth `100*(1-R/C)` in percentage points, preserve negative depths and separately report invalid/model-failure coverage. Do not drop a failed output from only one method.

Use clean, mild and severe conditions, with band-dependent photon/read variation, coherent stripes, dead detectors, bad bands and combined conditions. Source physical amplitudes where possible; otherwise predeclare bounded simulated amplitudes and show sensitivity. Score inpainting eligibility independently of denoising for observed valid samples. Keep the true clean spectrum for SAM and PSNR/SSIM where applicable. Report depth MAE and signed bias, weak-depth MAE and recall, absolute recall and absolute FPR on independently target-absent confusers and ordinary negatives, and coverage. Calibrate the detector without test data. Report quality-warning false alarms on clean cases and missed corruptions separately. Record failure counts and representative instances.

| Criterion | Proposed acceptance on the locked population |
| --- | --- |
| FP32 depth MAE | Lower 95% bound on stronger raw/classical comparator MAE minus FP32 MAE at least 0.15 pp, per target, on the qualified primary population. |
| Uniform integer depth error | Upper 95% bound on integer MAE minus matched FP32 MAE at most 0.10 pp. Also report paired absolute integer–FP32 depth disagreement. |
| Integer recall | Upper 95% bound on matched FP32 recall minus integer recall at most two percentage points. Set target-specific minimum absolute recall during protocol review using calibration. |
| Directional FPR | Upper 95% bound on absolute FPR at most 5% on independently target-absent directional confusers for each mineral. Report ordinary absence separately. |
| Retained gain | Lower 95% bound on stronger comparator MAE minus integer MAE at least 0.05 pp. |
| Mixed precision | Compare uniform, fixed-band, seeded random and adaptive at matched widened work and comparable traffic. Establish feasible headroom with an oracle and a selection-bias control before testing policies. |

The table holds provisional margins for review, without an approved checkpoint or threshold. Freeze margins, strata and exact operating points before final access. Report risks and confidence intervals for failed criteria. If a conventional method wins, retain it as the tested comparator and evaluate the value of a smaller hardware candidate as a separate joint decision.

## Reproduced development evidence

Pinned Linux CPU run. The two existing reports independently regenerated with their historical SHA-256s. Their populations differ, so compare methods only within each block.

| Existing population | Method | A depth MAE, pp | B depth MAE, pp |
| --- | --- | ---: | ---: |
| 16 development backgrounds | Raw | 0.874654 | 0.887105 |
| 16 development backgrounds | SG21 | 0.337911 | 0.337610 |
| 16 development backgrounds | Centered PCA3 | 0.272830 | 0.273303 |
| 32 previously evaluated synthetic backgrounds | Raw | 0.951 | 0.948 |
| 32 previously evaluated synthetic backgrounds | SG21 | 0.361 | 0.361 |
| 32 previously evaluated synthetic backgrounds | Frozen smoke FP32 | 4.893 | 1.280 |

PCA3 minus SG21 paired intervals: A −0.065081 pp [−0.070293, −0.058355], B −0.064308 pp [−0.073153, −0.055969]. Frozen FP32 minus SG21: A +4.532 pp [4.204, 4.896], B +0.919 pp [0.847, 0.995]; feature A directional FPR was 92.04% at the shared threshold. The different, earlier [feature-loss ablation](feature-loss.md) on the same 16-background development population documented A/B 1.150/0.923 pp with L1 and 3.251/2.797 pp with the fixed feature loss. The latter shifted clean target-absent depths to −3.141/−2.616 pp. These are invented features and a failed learned development comparison. Carry PCA3 as a development comparator. Continue the scientific gate with qualified truth before tuning.

Reproduction from a pinned checkout:

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0
python -m science.low_rank_baseline --output runs/low-rank-rerun.json
python -m science.paired_benchmark --seed 20261210 --output runs/paired-rerun.json
sha256sum runs/low-rank-rerun.json runs/paired-rerun.json
```

Expected report hashes: `93d426d31a9ba22acebe9ff50c388f3fff91502ef48837f5478d42fc80c484ad` and `aab2b07427458018ace4df91d55ec4a851cd15fddc79d95394efa91b82e6b0a2`. See [low-rank protocol](low-rank-baseline.md) and [historical paired protocol](paired-benchmark.md) for group definitions and intervals.
