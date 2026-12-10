# Left-tile projection reuse: FP32 development parity only

Base commit `ebac779d82a0a72e110cc07eb22185354e03a4de`; interface `fp32-dev-v1`, unchanged model source Git blob `dd190fd5f80343a101c93a45c03c16668c7238a9`. Original full regression suite passed 102/102 before this change. Only deterministic nontrained fixture weights and fabricated scenes are used by this runner. No model fitting, INT8, field data, or reserved holdout access.

## Schedule and evidence

Use the existing 32x53 seam scene with the 38x38 left input and 38x27 clipped right input. Each tile includes three halo pixels per side. The six overlapping input columns are the same global columns 29-34. Use the existing replicate-at-true-scene-edge fixture policy. A second case adds a completely invalid region crossing the seam and a partial invalid-band gap; invalid samples use a finite nonzero placeholder. Both schedules use identical inputs, masks and analytic weights. These cases are not acquisition data.

Wrap only the two 224->16 pointwise branch convolutions, leaving the original FP32 forward graph unchanged. Dense evaluates both full input tiles. Reuse evaluates the left tile once per branch and caches its last six pre-ReLU, pre-pixel-mask projection columns (including bias). On the right, verify exact raw sample and validity-mask overlap, and independently verify the spectral-tap output overlap for each branch. Evaluate the actual convolution only on the uncached 21 right columns, concatenate the cached six, and pass the result through the original ReLU, mask and downstream operators. Cache lifetime is one left/right pair with immutable weights. Fail closed on mismatched overlap or a third tile. This is fixture-specific, not a general production cache; no reuse of Q/K/V or later operators, and both tiles still run complete spectral taps. No additional spatial skip on invalid pixels.

Record actual convolution argument shapes and spatial sites after each underlying Conv2d invocation. Compare both tiles in a fixed diagnostic order: full preactivation fine/coarse projections (including halo), core-aligned gated projection traces, pre-decoder fusion, signed correction, restored values. Check finite values, atol=1e-6 and rtol=1e-6, and report first mismatch with tile/stage/BCHW index and values (or shape mismatch). Test original dense path against the versioned whole-scene reference and require exact invalid-slot bypass. Both cases pass, first mismatch null, max absolute error 0.0 at all seven compared stages on both tiles in the tested CPU environment.

| Per two-tile case | Dense sites | Reuse sites | Saved |
| --- | ---: | ---: | ---: |
| Fine branch | 2470 | 2242 | 228 |
| Coarse branch | 2470 | 2242 | 228 |
| Total | 4940 | 4484 | 456 |

Per branch, observed dense convolution inputs are 1x224x38x38 and 1x224x38x27; reuse inputs are 1x224x38x38 and 1x224x38x21. Saved 456 branch-position projections (9.230769% of the dense pair), or 22.222222% of the right tile's dense branch-position projections. Both schedules execute four batched Conv2d invocations, so zero Python/module invocation count savings. The measured quantity is the number of spatial projection sites passed to the actual underlying convolutions, not CPU instructions, FPGA cycles, bandwidth, energy or throughput. No hardware or INT8 parity inferred, and the percentage is specific to this two-tile geometry.

## Reproduce

Python 3.13.5, NumPy 2.3.5, PyTorch 2.10.0+cpu, SciPy 1.17.0. Install requirements-model.txt and requirements-audit.txt. Run from repository root:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m unittest discover -s tests -v
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m science.projection_reuse --output runs/fp32-reuse.json
```

Full post-change regression: 110/110 passed (102 prior plus eight new). New tests verify equivalence for both cases, actual input sizes/site counts, dense vs unwrapped fixture reference, invalid neighborhoods and signed bypass, mismatched masks/samples, spectral cache guard and scope, first mismatch/nonfinite detection, source-version guard and replay. Existing suite exercises earlier fixed smoke/development regressions, not a new loss search or reserved-test evaluation. Two complete runner invocations produced byte-identical JSON SHA-256 `9c44d78ef9156d31c435543fc93f934a3ac2636de56e1ab098f956e97261f15f`. This is observed reproducibility on the specified environment, not a cross-platform bitwise guarantee. Only source, tests and documentation committed. INT8 stays HOLD, full-network freeze stays HOLD, reserved groups 600-631 untouched.
