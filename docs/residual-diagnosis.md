# False-dip diagnosis: development only, INT8 on hold

## Reproduce

Install `requirements-model.txt` and run from the repository root (Python 3.13.5, NumPy 2.3.5, torch 2.10.0+cpu):

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m unittest discover -s tests -v
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m science.residual_diagnosis --output runs/residual-diagnosis.json
```

The previous frozen checkpoint is loaded from the exact archived synthetic state (see [checkpoint reproducibility](fp32-reference-reproducibility.md)) and checked against the recorded state hash `d27a55a868bb0ce6638d3f8c9deee1ec37da3094cf15a4eca2cf590e3a6f27f3`. Compare (1) zero correction, exactly the raw input bypass; (2) that unchanged checkpoint; and (3) the same graph restarted at the identical initialization, Adam lr=0.001 and 12 L1-loss updates, with one fresh background per update. Initial state hash for both trained models: `2613a589c3f947719a7cf8a084e0819b11d58c529950769cf4b6f3590b5d7bf1`. Broad final state hash: `ccae39a139b4889fd420d534b6b6251fea5bfca65a14b79e15ea1044800bb3df`. No feature loss, model selection, early stopping, INT8 or architecture change. The new generator includes A-only, B-only and absent patches and cycles clean/0.004/0.012 white-noise inputs. It changes both group diversity and corruption distribution (removes the old shared sinusoidal bias); this is not an isolated causal ablation of either factor.

## Development split and sealed test reservation

Seed 20261211. Train IDs 400-411; raw detector calibration 450-457; fresh diagnostic/development 500-515. All disjoint from earlier groups, including the previously opened paired benchmark. Reserve 600-631 for a future single frozen test, with the same seed; **zero reserved groups generated or evaluated in this run**. These are protocol-reserved synthetic IDs, not externally blinded data. No runner access to that role. No re-use of the previous holdout for tuning. The original checkpoint producer reads only its original four training groups. Frozen evaluation now loads the verified bytes; the separate exact producer check retains that recipe.

One 38x38 tile per noise condition per background; evaluate 32x32 cores. 16 development groups, 49,152 spectra per method, 18,432 target positives and 18,432 directional confusers per target, 12,288 both-absent cases. All methods use raw-only calibration thresholds A=2.707677 pp, B=2.734605 pp, chosen for <=5% empirical FPR on each negative population on the eight calibration groups. No threshold fit on development. Percentile 95% intervals use 2,000 paired whole-background resamples (seed 7103). Equal counts per background/stratum allow equal group weighting. These are descriptive synthetic development intervals, not independent field evidence or acceptance gates.

## Results (development only)

Depth MAE in percentage points (pp); recall and directional false-positive rate (FPR) in percent. Direction A on B-only and B on A-only; known truth, no selective case dropping.

| Target | Method | Depth MAE [95% CI] | Recall | Directional FPR |
| --- | --- | ---: | ---: | ---: |
| A | Zero residual | 0.875 [0.810,0.939] | 23.95 | 4.07 |
| A | Frozen | 4.534 [4.212,4.864] | 96.39 | 90.98 |
| A | Broader L1 | 1.061 [0.985,1.136] | 27.21 | 5.45 |
| B | Zero residual | 0.887 [0.819,0.955] | 23.80 | 4.52 |
| B | Frozen | 1.196 [1.105,1.285] | 30.71 | 7.03 |
| B | Broader L1 | 0.927 [0.859,0.996] | 23.01 | 4.18 |

Broader minus zero paired MAE changes: A +0.186 [0.176,0.196] pp; B +0.040 [0.039,0.042] pp. Broader minus zero directional FPR changes: A +1.378 [1.183,1.579] pp; B -0.347 [-0.423,-0.271] pp. Broader training largely removes the original failure but neither depth MAE beats identity. Weak-feature MAEs, absent FPR, all method intervals and paired contrasts are available in the JSON.

## Signed residual localization

Per band, retain mean actual correction (restored minus noisy), ideal correction (clean minus noisy), and signed error (restored minus clean) for each noise level and absent/A-only/B-only stratum. For each probe, compute center correction minus wavelength-interpolated shoulder correction, in dimensionless reflectance units. Negative contrast deepens a dip; report measured depth bias in pp separately (not a linear approximation). On clean inputs ideal correction is zero.

| Clean confuser | Method | Correction contrast | Depth bias (pp) [95% CI] |
| --- | --- | ---: | ---: |
| A on B-only | Zero | 0 | ~0 |
| A on B-only | Frozen | -0.027631 | +4.535 [4.202,4.867] |
| A on B-only | Broader | -0.002721 | +0.454 [0.425,0.482] |
| B on A-only | Zero | 0 | ~0 |
| B on A-only | Frozen | -0.003994 | +0.672 [0.624,0.721] |
| B on A-only | Broader | +0.000672 | -0.112 [-0.116,-0.108] |

At A's zero-based bands 58/76/94 (invented grid, approximately 2.152/2.168/2.184 um), the frozen model adds +0.012336/-0.013949/+0.015028 to clean B-only spectra, i.e. it both raises the shoulders and lowers the center. At B's bands 104/122/140 it adds +0.005493/-0.001245/+0.000004 to clean A-only spectra. Frozen decoder bias alone has A contrast -0.005897 (the remainder comes from the projected latent features), so the issue is not just the head bias parameter. The original training generator's mean ideal correction has A contrast -0.031592, B -0.004081. The Pearson correlation across all 224 bands of original mean ideal correction and frozen mean correction on clean B-only inputs is 0.99015 (compute from the two exported vectors using `np.corrcoef`); for the broader model it is 0.05671. These observations strongly implicate the learned shared corruption correction, not quantization. Broader training removes much of that imprint but leaves residual distortions. Clean diagnostic confusers are not sensor or mineral samples.

## Decision and next steps

Keep INT8 and full-model hardware freeze on hold. Preserve the negative result. On development only, isolate corruption diversity from background count at matched budget and compare L1 with predeclared feature-depth/shape and absent-control penalties only if justified. Retain identity and classical baselines; do not open reserved IDs 600-631 until the revised model and decision rules are frozen. No claim of improvement over classical in this experiment (not rerun here), sensor calibration, mineral recovery, field performance, or flight readiness. Real USGS/AVIRIS retrieval and verified labels remain blocked/outstanding.

73/73 unit tests passed (65 existing plus 8 new). New tests guard reserved and cross-role access, disjointness, exact initial state/budget and frozen checkpoint, zero correction, known signed false-dip injection, calibration-only control populations, paired delta and band decomposition. Two complete diagnostic executions returned byte-identical JSON SHA-256 `30f71bbe2d23ca2b4dce3eb4a69b12750db0dce5a4f10e5596dce7d2948554c8` in the stated environment. No raw data, checkpoints, private materials or map alignment changes are committed.
