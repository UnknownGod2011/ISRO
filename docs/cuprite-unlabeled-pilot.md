# Unlabeled local Cuprite pilot (development only)

This CLI describes shifts relative to raw reflectance, not accuracy or restoration benefit. No labels, template matching, detection thresholds, recall, FPR, training, held-out groups, or geographic registration are used. It performs no downloads. No real Cuprite run has been accepted: the local scene-03 raster and reviewed original product-specific wavelength/FWHM, scale and validity documentation are unavailable. The previously inspected pilot ZIP contains summaries and reference spectra, not the native cube. Do not substitute a 1995 map or unrelated calibration. Independent label qualification remains separate.

## Reproduction: generated ENVI fixture

Use the pinned CPU environment in [README](../README.md#dataset-free-cpu-regression). From the repository root (use a fresh fixture directory):

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m science.cuprite_pilot --fixture-dir runs/cuprite-tiny --output runs/cuprite-tiny-report.json
python -m science.cuprite_pilot --manifest runs/cuprite-tiny/manifest.json --output runs/cuprite-tiny-repeat.json
cmp runs/cuprite-tiny-report.json runs/cuprite-tiny-repeat.json
python -m unittest discover -s tests -p 'test_cuprite_pilot.py' -v
```

The fabricated big-endian signed-16-bit BIP file is 6 x 6 x 26. One global bad band is outside the selected contiguous 25-band interval. Negative and ignored counts and a zero raw continuum exercise exclusions. The complete-case input population is 32/36 pixels (33 complete, three incomplete, one additional raw continuum exclusion); 873/900 selected samples valid, 873/936 all-band samples valid. All three methods use the same 32 pixels. Mask SHA-256 (row-major uint8, 0/1) `ed356d2c49da07adf3ffb56cd163e0544f1ebf2879d3b21f255fe9187338cb9a`.

| Fabricated probe | SG - raw mean pp | PCA - raw mean pp | PCA - raw mean absolute pp | PCA - SG mean pp |
| --- | ---: | ---: | ---: | ---: |
| A | -6.977945 | +0.001554 | 0.515460 | +6.979499 |
| B | -6.577340 | +0.001868 | 0.540586 | +6.579208 |

These particular invented features are deliberately narrow; they are not Cuprite absorption measurements and cannot be used to choose a method. Mean shift can cancel between pixels. Report includes signed/absolute shifts, quantiles and counts, not an error estimate or independent-pixel confidence interval. Seven targeted tests passed locally using the original ENVI reader and depth module (Git blob identities a13fde0ae5c560aa2f81fafa832325f048eb49d0 and 95b5f1cb7446f3443306b9b1eee72679fa24efee), Python 3.13.5, NumPy 2.3.5, SciPy 1.17.0. Independent direct big-endian decode, SciPy SG and SVD oracle agree. Repeat report byte-identical in the same environment, SHA-256 `8e26842a9924b7d9d2bc6579f9f454b5bf8cc56b4b0b8e1c15445366e1737d73`. No full local suite claim. No reserved holdout access. INT8/SNN HOLD.

## Real scene: supply reviewed local inputs, not inferred defaults

Run `python -m science.cuprite_pilot --manifest /local/reviewed-pilot.json --output runs/cuprite-pilot.json`. The generated fixture manifest illustrates the JSON shape. Real mode requires `version: unlabeled-pilot-v1`, `kind: cuprite_1997_scene03`, `role: development-only`, `acquisition_id: f970619t01p02_r02_sc03`, nonempty `source_url`, `metadata_source`, `metadata_review` and `reuse_terms`. `header` and `raster` each contain `path` and expected `sha256`; paths may be relative to the manifest. Expected native raster SHA-256 is collaborator-reported `7070d75c7e7c0622bfba31cd0976fcf4b016a7859e9b5334b474b1121d3d1d05`; the actual file must match before use, and its layout must be 512 x 614 x 224, big-endian signed INT16 BIP, scale 10000. No MAT substitution. Supply an ENVI sidecar from reviewed original product documents (explicit dimensions, byte order, offset, interleave, wavelength units/centers, FWHM, BBL, reflectance scale, ignore convention). `evidence` requires exactly `original_header`, `reflectance_readme`, `spectral_calibration`, `validity_documentation`, each a local path/hash record. Hashes establish supplied file identity only; the reviewer must establish provenance, interpret metadata correctly and authorize reuse. Accompanying calibration is not proof of exact inversion-input lineage. Do not construct the sidecar from assumed or synthetic wavelengths or guessed masks. Do not run when those prerequisites are unresolved.

Specify `region_yxhw: [row, col, height, width]` in native zero-based raster coordinates, at most 4096 pixels; choose it before inspecting output. `bands_half_open: [lo, hi]` is an explicit contiguous increasing globally valid interval of at least 21 bands; never bridge a bad band. `probes` maps neutral names to absolute zero-based ordered `[left, center, right]` triples inside the interval. Select from reviewed product metadata, not invented indices or target labels. The pilot does not require a map transform because it assigns no locations or labels.

Reader validity uses the documented BBL, ignore code, finite and nonnegative reflectance. Compute one common pixel mask from full interval completeness and finite raw continuum depth at all probes; require more than three pixels. Use identical spectra in all methods. Quadratic SG (21 bands, index domain, reflected ends) and centered PCA (rank 3, fitted only to the same unlabeled eligible ROI matrix) use the prior synthetic settings as fixed descriptive controls, not settings calibrated to Cuprite. Record wavelength spacing range; SG is not physical-wavelength resampling. No output clipping, mask interpolation or per-method dropping. Fail closed if any selected spectral output is negative/nonfinite or a depth is invalid. Report coverage, manifest/input/evidence hashes, actual wavelengths/FWHM, ROI and per-probe distributions. A successful fixture run establishes only CLI behavior; real pilot and scientific acceptance remain blocked.
