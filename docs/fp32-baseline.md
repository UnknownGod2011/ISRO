# Conventional signed-residual FP32 baseline (prototype)

The model uses independent 3/5 shared spectral taps, two 224->16 pointwise projections, 3x3/5x5 depthwise spatial branches, 16->8 Q/K/V projections, local nine-neighbor scaled dot-product cross-attention, 8->16 output projection, fine-feature addition and a 16->224 signed correction head. There are 11,816 weights excluding biases and 12,144 parameters including biases. This is the first unpruned software graph, not a frozen deployment specification.

Input is finite FP32 B,C,H,W with C=224 by default. A 38x38 input with three real halo pixels per side yields a 32x32 valid output core. Spatial convolutions are valid; true scene boundary padding is a caller policy and still needs verification. Spectral taps use zero support at band edges, and never traverse an invalid-band gap. Invalid input slots must be explicitly sanitized to finite placeholders and accompanied by a boolean per-band or full input mask. Masked bands are zeroed for the spectral computation, invalid pixel centers are masked in latent branches and invalid key neighbors are excluded from attention. All-invalid neighborhoods have finite zero attention contribution. ReLU is used in projected and spatial features; no activation or clipping is applied to the signed correction. The output is the original FP32 core plus correction on valid bands; invalid slots copy the input and the caller must retain the mask. A zero-initialized decoder is numerically identical to the input core. This design does not establish FP32-to-integer equivalence.

## Reproduction and evidence

From the repository root, install the model requirements (PyTorch 2.10.0; tested with CPU build 2.10.0+cpu), then run:

```sh
python -m pip install -r requirements-model.txt
python -m unittest discover -s tests -v
python -m science.fp32_smoke --seed 42 --output runs/fp32-smoke.json
```

Local Python 3.13.5, NumPy 2.3.5, torch 2.10.0+cpu: **55/55 tests passed** (47 prior and 8 new). New tests cover full-size shape/weight count, zero correction and signed add-back, finite gradients including attention, fully invalid neighborhoods, spectral gaps, tiled-versus-larger-window consistency, input contract and a training-group access guard.

The diagnostic runs 12 fixed Adam updates at lr=0.001, L1 loss, on four fabricated 224-band 38x38 training backgrounds, seed 42, single CPU thread with deterministic algorithms. The test generator adds a toy common spectral bias plus white noise to invented spectra. Groups 100 and 101 are created only after the final training state is fixed; no tuning, model selection or early stopping uses them. This is a pipeline/optimization smoke test, not scientific depth-recovery evidence. All losses, gradients and updated parameters were finite.

| Diagnostic | MAE (dimensionless synthetic signal) |
| --- | ---: |
| Training, before | 0.01436910 |
| Training, after | 0.00973768 |
| Holdout, raw | 0.01437430 |
| Holdout, restored | 0.00972795 |

Two executions produced byte-identical JSON (SHA-256 `0224159307991abe2af7053dafe6d373a0860ac46d773111667b74ff30b750bd`). Final state SHA-256 `d27a55a868bb0ce6638d3f8c9deee1ec37da3094cf15a4eca2cf590e3a6f27f3`. Determinism is observed on this environment, not promised across platforms.

Next: obtain genuine source records and independently supported labels, verify response metadata, build the clean-depth and classical evaluation on suitable data, settle boundary/mask policy and noise/quality path, and then freeze the graph/checkpoint for matched calibrated INT8. No attention pruning, trained field model, sensor performance, full-network hardware verification or energy claims are established by this smoke test. No raw or private material is included.
