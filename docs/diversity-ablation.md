# Matched-budget 2x2 training diversity ablation (development only)

## Protocol

Run from the repository root using Python 3.13.5, NumPy 2.3.5, torch 2.10.0+cpu:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m unittest discover -s tests -v
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m science.diversity_ablation --output runs/diversity-ablation.json
```

Cross four versus twelve distinct backgrounds with fixed versus varied phase of a shared sinusoidal corruption. Same signed-residual FP32 graph, three paired initialization seeds (42,43,44), 12 Adam updates per fit (lr=0.001, L1), one 38x38 tile per update, same step-specific white-noise draw (std 0.012) and sinusoid amplitude 0.018. Twelve fits, 144 updates total. No early stopping or model selection. The four-background subset rotates across seeds and is nested in the twelve-background pool; each low-background group repeats three times. Each high-background group is used once per run. Fixed phase 0; varied phases 0, 2*pi/3, 4*pi/3 cycle four times and average to zero per band. In the low-varied arm each background sees all three phases. Across the three high-varied runs each group sees every phase once. This isolates a phase/mean-corruption intervention with matched amplitude, not every form of corruption diversity. Changing background count also changes repetition and order. Only three training seeds and one shared generator; no population-level seed inference.

Use existing training groups 400-411, raw-only calibration groups 450-457, and previously inspected development groups 500-515 (seed 20261211). No new test claim: 600-631 remain sealed, no previous holdout used by this runner. Calibrate the same raw detector thresholds A=2.707677, B=2.734605 pp on calibration only. Compare all arms and exact zero-correction control on identical 16 development backgrounds, each with clean/0.004/0.012 white-noise tiles (49,152 core spectra per run). Training deliberately includes a shared sinusoid while development does not; this is a diagnostic distribution shift. For each target there are 18,432 positives, 18,432 directional confusers and 12,288 absent cases per run. Average the three training-seed results on each group before 2,000 paired whole-background bootstrap resamples (seed 7103). Intervals are conditional on these training runs, not independent seed confidence or field inference. Report all per-seed means, simple contrasts, main effects and interaction in JSON. Rates are fractions in JSON. No tuning on development or reserved test in this run.

## Results

Depth MAE (pp), recall and directional FPR (%), averaged over matched seeds. A on B-only and B on A-only.

| Method | A MAE | B MAE | A recall | B recall | A FPR | B FPR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Zero | 0.875 | 0.887 | 23.95 | 23.80 | 4.07 | 4.52 |
| Low fixed | 4.727 | 1.296 | 96.79 | 34.64 | 91.93 | 7.95 |
| High fixed | 4.743 | 1.303 | 96.84 | 34.95 | 91.98 | 8.02 |
| Low varied | 1.036 | 0.914 | 21.68 | 23.28 | 3.09 | 4.30 |
| High varied | 1.150 | 0.923 | 20.82 | 23.73 | 2.76 | 4.48 |

| Paired factorial contrast | A MAE change [95% CI] pp | B MAE change [95% CI] pp | A directional FPR change [95% CI] pp |
| --- | ---: | ---: | ---: |
| Background main (high-low averaged across corruption) | +0.065 [0.062,0.068] | +0.008 [0.006,0.010] | -0.145 [-0.181,-0.103] |
| Corruption main (varied-fixed averaged across background) | -3.642 [-3.923,-3.364] | -0.381 [-0.409,-0.352] | -89.034 [-89.951,-87.979] |
| Interaction (high-low varied minus high-low fixed) | +0.098 [0.091,0.104] | +0.002 [-0.003,0.007] | -0.376 [-0.432,-0.320] |

Clean confuser signed depth bias (true depth zero): A low/high fixed +4.731/+4.748 pp; low/high varied -0.376/-0.569 pp. B low/high fixed +0.833/+0.844 pp; low/high varied -0.074/-0.006 pp. Clean A directional FPR is 100% in both fixed arms and 0% in both varied arms. Phase variation strongly reduces the learned positive false dip in this controlled setting; the remaining negative bias and lower recall matter. A MAE is worse than zero for low varied (+0.162 [0.157,0.165]) and high varied (+0.276 [0.269,0.283]); B is also worse (+0.026 [0.022,0.031] and +0.036 [0.035,0.036]). Increasing backgrounds alone does not resolve fixed corruption. The high-varied A MAE effect differs by seed (42:1.052, 43:1.047, 44:1.352 pp); do not infer that greater background diversity is generally harmful. The factorial result concerns these synthetic conditions, not field noise or mineral recovery. Classical was not rerun here.

## Reproducibility and decision

79/79 tests passed (73 prior, six new), including matched/nested schedules, phase balance and identical white-noise draws, invalid arguments, known false-dip metrics, factorial contrasts, and guarded training/calibration/development access. Two complete runs produced byte-identical JSON SHA-256 `f5bd915fd927a0b8ce29194808f00068ab733f206561c67ffe99200a9a940296`; guarded rerun observed 144 training, 8 calibration, 16 development generation calls and zero reserved calls. No raw data/checkpoints/private materials committed.

INT8 and full-model hardware freeze remain HOLD. Next compare L1 with a predeclared feature-aware/absence-control loss on development at matched budget, with corruption diversity held fixed; keep identity and classical controls. Do not open the reserved test until model, operating point and rules are frozen. Data access blocker: collaborator/user reports HTTP 403 at the same-flight university Cuprite download page, zero bytes retrieved. Exact URL not supplied in this handback; not independently retried or verified here. No dataset hash, flight match or registration inference. The 1995 map remains separate from 1997 imagery; no field claims.
