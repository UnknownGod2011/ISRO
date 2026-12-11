# Centered PCA low-rank comparator (development only)

One unsupervised comparator on the existing synthetic 224-band core fixtures, not a reproduction of HyDRoS or FastHyDe. For each noisy 1024-by-224 core matrix X, center across pixels, eigendecompose the spectral covariance, project onto the leading r eigenvectors, and add the mean back. The basis is estimated from that noisy core only; no clean truth, labels, test-scene neighbors, noise oracle or learned checkpoint enter inference. Uses float64 NumPy. This is a conventional whole-core spectral subspace baseline, not a streaming hardware proposal.

Calibration groups 450–457 and development groups 500–515 are exactly those in the prior feature-loss study; unchanged noise draws at standard deviations 0, 0.004, 0.012, same spectral indices, continuum shoulders, masks and class populations. Existing fixtures are all-valid; the implementation fails closed for non-all-valid masks rather than inventing missing-band handling. Raw and SG use exactly the same inputs. SHA-256 input/truth/mask receipts are recorded for every case. No data download, new synthetic group, reserved-group generation or training.

Rank candidates 1, 2, 3, 4, 6, 8, 12, 16 and the prior SG windows are evaluated only on calibration. The original balanced per-target positive/negative depth-MAE criterion selects rank 3 and SG window 21 (calibration objectives 0.293822 and 0.372938 pp respectively). Each method uses its own calibration-only detector thresholds with the prior empirical 5% cap on directional and both-absent populations. Descriptive matched-5%-directional-FPR recall uses the unchanged ROC interpolation, not a deployment threshold. Bootstrap resamples 16 whole backgrounds, 1000 draws, seed 7103. Development has 49,152 paired spectra per target, including 18,432 positives, 12,288 weak positives, 18,432 directional confusers and 12,288 both-absent spectra.

| Method | A depth MAE pp | B depth MAE pp | A recall at matched 5% directional FPR | B recall at matched 5% directional FPR |
| --- | ---: | ---: | ---: | ---: |
| Raw | 0.874654 | 0.887105 | 26.43% | 24.92% |
| Savitzky–Golay | 0.337911 | 0.337610 | 58.07% | 56.78% |
| Rank-3 PCA | 0.272830 | 0.273303 | 65.97% | 64.50% |

Paired PCA minus SG depth-MAE changes: A -0.065081 pp (95% interval -0.070293 to -0.058355), B -0.064308 pp (-0.073153 to -0.055969). Weak-positive MAE A/B: 0.272971/0.269105 pp vs SG 0.331632/0.331042. Matched-FPR weak recall A/B: 49.41%/47.16% vs SG 38.25%/36.15%. At the descriptive directional ROC operating point the PCA both-absent FPR is 5.98%/5.40%, not constrained to 5%; do not confuse that functional with calibration-frozen operating points. PCA calibration-frozen development recall A/B is 60.94%/61.72%, directional FPR 3.62%/4.17%, both-absent FPR 4.22%/4.40%; these point estimates are not acceptance confidence bounds.

The rank-three signal model is particularly compatible with the invented low-dimensional affine backgrounds and triangular features. This makes PCA a harder development comparator but does not establish generalization, performance on masks, real mineral recovery or superiority to published hyperspectral denoisers. Existing neural candidates are not rerun. No threshold or checkpoint promotion, INT8/SNN work, registration or holdout access.

## Reproduction

From the repository root in the pinned CPU environment:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m science.low_rank_baseline --output runs/low-rank.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m unittest discover -s tests -p 'test_low_rank_baseline.py' -v
```

Local clean checkout was blocked by GitHub DNS. The run used an isolated reconstruction of the exact relevant fixture/metric functions checked against source-function fingerprints and constants from base revision 7be1f5aa543660f13834218954860620db928c45, rather than claiming full local checkout validation. Original raw/SG numbers reproduced. Six new targeted tests passed in 2.132 s; two reports byte-identical, SHA-256 93d426d31a9ba22acebe9ff50c388f3fff91502ef48837f5478d42fc80c484ad. The role guard observed exactly 8 calibration and 16 development group accesses per run; zero reserved groups. The full repository suite is a separate hosted check; no full-suite local pass is claimed.
