# Stage 1: evaluation foundation

Run from the repository root (tested locally with Python 3.13.5 and NumPy 2.3.5):

```sh
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m science.synthetic --seed 42 --groups 64 --output runs/diagnostic.json
```

The diagnostic checks continuum-removed signed depth, invalid bands and a known-depth synthetic injection. The report compares raw input and a fixed three-tap spectral smoother by depth and noise stratum. It separates error against known truth from method-to-method disagreement. Repeated cases within a background are not independent acquisitions. This is a metric diagnostic, not a trained restoration baseline or a calibrated mineral detector.

Next acceptance gates:
1. Acquire actual source files; record hashes, calibration and verified masks. Reserve an independent holdout.
2. Resample measured library spectra using the verified sensor response and construct known-depth and absent/confuser controls. Derive operating points and meaningful margins on calibration data only.
3. Compare raw, simple smoothing and a strong reproducible hyperspectral denoiser, then train the matched FP32/INT8 student. Test signed residual and tile/halo equivalence before freezing the operator contract.
4. Keep model-specific FPGA validation, mixed-memory performance and energy claims separate from arithmetic smoke tests.

Do not select precision variants or change acceptance thresholds based on final holdout results.
