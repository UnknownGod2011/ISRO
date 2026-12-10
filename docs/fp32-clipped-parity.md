# FP32 runtime-clipped projection reuse coverage

Development-only extension to [fp32-dev-v1](fp32-interface-v1.md) and [left-pair reuse](fp32-projection-reuse.md). Base commit `f1f7eb5536983adb827ac6868076e632c086338f`. No new model, learned checkpoint, scientific data or integer transport specification.

The old pair shape guard rejected a 32x6 right core (38x12 padded input). The probe now accepts two batch-one CPU FP32 inputs, each with 224 bands, a full boolean mask, equal padded heights, and positive runtime core heights/widths in 1..32. Nonfinite input, invalid shapes/types and unequal heights fail closed. Callers must supply horizontally adjacent core rectangles with three-pixel halos derived from the same scene; the pair probe checks exact sample and mask overlap and independently checks the spectral projection input overlap. It does not infer coordinates from values or certify a wire protocol. Cache lifetime remains a single pair with immutable fixture weights.

For these fabricated development cases, true scene edges replicate both input samples and masks; internal boundaries use actual scene context. The unchanged FP32 model copies its own invalid input values, with zero correction. This is not a decision about raw sensor codes versus preprocessed wire/output formats.

## Local results

Six new regression tests exercise four geometries with nontrained fixture weights. The larger reference is an unwrapped model on the combined core rectangle, with an independently indexed global-coordinate padded input. Both schedules are compared with the same original atol=1e-6 and rtol=1e-6. Full projection tensors (including halos), gated projections, fusion, signed correction and restored output are compared dense vs reuse. The larger reference supplies core-aligned projection, fusion, correction and restored traces. Sample/mask halo equality, signed add-back, all-invalid neighborhoods, invalid-slot copy, malformed shapes and altered overlaps are asserted.

| Left/right core | Scene / origins (y,x) | Dense sites | Reuse sites | Max dense/reuse abs error | Max vs larger reference |
| --- | --- | ---: | ---: | ---: | ---: |
| 32x32 / 32x6 | 32x614; (0,576)/(0,608) | 3800 | 3344 | 0 | 0 |
| 5x32 / 5x6 | 37x614; (32,576)/(32,608) | 1100 | 968 | 0 | 5.960464477539063e-8 |
| 1x32 / 1x1 | 33x33; (32,0)/(32,32) | 630 | 546 | 7.450580596923828e-8 | 0 |
| 3x2 / 3x3 | 3x5; (0,0)/(0,2) | 306 | 198 | 0 | 5.960464477539063e-8 |

No first mismatch in any case. For the six-pixel tail the underlying right convolution receives 1x224x38x6 instead of 1x224x38x12; 456 total branch-position projections saved (12% for this pair), with four batched convolution invocations in each schedule. The narrow case also exercises overlap with replicated edge coordinates. These counts do not establish FPGA cycles, energy, bandwidth or a full-scene saving.

## Reproduction

Use the pinned CPU dependencies in [README](../README.md#dataset-free-cpu-regression). From repository root:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m unittest discover -s tests -p 'test_fp32_interface.py' -v
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m unittest discover -s tests -p 'test_projection_reuse*.py' -v
```

Observed local result: 22/22 targeted tests (16 unchanged plus 6 new), Python 3.13.5, NumPy 2.3.5, PyTorch 2.10.0+cpu. Source and original test blobs were matched to the base revision before editing. Local GitHub DNS prevented a full checkout; the broader regression suite was not rerun locally. The strict checkpoint digest guard is unchanged. No final wire coding, mask packing, descriptor ABI, end/reset/error semantics, saturated integer add or sensor-code bypass is specified. INT8 remains HOLD and reserved holdout remains unopened.
