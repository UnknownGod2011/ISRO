# IIRS-006 development handoff for Kalash

**NOT READY FOR CALIBRATED FPGA HANDOFF.** Ready for independent review of the FP32 development fixtures and resource assumptions. Source baseline `3b0ea4410242804025a1a934f74fa0f1f95635ca`; fixed model Git blob `dd190fd5f80343a101c93a45c03c16668c7238a9`. Use the draft PR head for the commands below. The analytic parameters are fixed by the generator and do not represent a trained science checkpoint.

## Reproduce

Install the [pinned CPU dependencies](../README.md#dataset-free-cpu-regression) with CPython 3.13.5, NumPy 2.3.5, SciPy 1.17.0 and PyTorch 2.10.0+cpu, then run:

```sh
bash scripts/test-cpu.sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0
python -m science.fp32_golden --output-dir runs/fp32-golden-v2
python -m science.fp32_golden --output-dir runs/fp32-golden-v2 --verify
python -m science.fp32_cost --output runs/fp32-cost.json
```

Nine analytic tiles cover a full adjacent pair, internal seams, a 32×6 right tail at x=608, bottom 1×6, a 1×1 corner, both-narrow cores, masked spectral gaps and all-invalid attention neighborhoods. The NumPy oracle provides projection/spatial tensors, Q/K/V, pre-mask scores, neighbor masks, probabilities, weighted values, fusion, signed correction and restored values. Dense PyTorch traces independently check the named module boundaries and the weighted value, and both execution schedules check the traced projection/fusion/output subset. Scores and softmax probabilities are NumPy reference arrays. Observed maximum absolute error was 8.94e-8 in the pinned local run, and the invalid model-domain copy is byte-exact including negative zero. Check [FP32 v1](fp32-interface-v1.md) for earlier fixture identity and numerical contract.

| Generated file | What to verify | Local SHA-256 |
| --- | --- | --- |
| `runs/fp32-golden-v2/fixture.npz` | C-order HWC little-endian FP32 tensors and byte masks, plus weights in documented parameter order | `370623c28cbbaa77f1aba0ffb2133f677bed25170580afa95c7966069273c6a4` |
| `runs/fp32-golden-v2/manifest.json` | Shapes, dtypes, order, SHA-256 of each array and whole NPZ, original tile coordinates, deviations and tolerance | `2ed892c9b5d62513f2d42114e025f5afa6ae29558873bcf301547ea7525a0f27` |
| `runs/fp32-cost.json` | Graph work, traffic and storage receipt from the pinned source | `f17dbd9c0e24801e613b5068224e97e460048f53ec29737bc9c414a9dff314da` |

Manifest deviations depend on the floating-point backend. Compare with the documented 1e-6 absolute and relative tolerances. Verify each received bundle against its own manifest. Generated arrays are local and need no raw scene data. The FP32 fixture mask bytes and array container are development formats.

## Resource review

The executable ledger reconciles 11,816 weight and 328 bias values against the instantiated graph. A dense full core has 17,962,816 scalar MACs including both spectral tap banks, and the dense right tail has 5,080,960. The full 32×614 strip has 346.37M MACs dense and 315.32M with left-only reuse. The six-column pair saves 456 of 3,800 projection sites and 3,268,608 of 23,043,776 MACs. The proposed left cut caches pre-ReLU values; the ledger charges all spectral filtering and the same DDR reads/writes.

| Schedule, same graph | Scalar MACs per 32×614 strip | FP32 tile storage scenario |
| --- | ---: | --- |
| Dense, whole-tile stores | 346,374,464 | 1,865 RAMB36E1 |
| Left-only projection reuse, whole-tile stores | 315,322,688 | 1,880 RAMB36E1 including the cache |
| Folded by rows, same work as dense | 346,374,464 | 203 RAMB36E1 scalar storage, or 107 with two FP32 values packed per 72-bit port |

The [Arty A7-100T](https://digilent.com/shop/arty-a7-100t-artix-7-fpga-development-board/) has 135 equivalent RAMB36 blocks before controller and routing reserves. The [AMD RAM guide](https://docs.amd.com/api/khub/documents/9gZGbqBxtlKXxBfkBt~lAg/content) supports the simple-dual-port geometry used in the ledger. Each independent store charges word width and 512-address bank depth. The packed folded case leaves 28 device-wide blocks before reserve or replication, and needs a proven port schedule. Hold seven source rows until the y+3 dependency is available, then retain fine/coarse projection line windows, three K/V rows and the aligned original center. Use serial memory fetches and register window taps, and drain the output row before advancing the input ring. Confirm read latency, packing and partial-write behavior, per-pool banking, and reserve against actual MIG/DMA. A scalar MAC/cycle at 100 MHz can supply at most 5,672 spectra/s for folded dense even before auxiliary work, below the illustrative 7,368 spectra/s. Wider issue or a lower input rate needs explicit validation.

The arithmetic scenario assumes 128 effective scalar MACs/cycle at 100 MHz, separate auxiliary and softmax allowances and serial stages. Its worst full tile is 766,989 modeled cycles. At the illustrative 7,368 spatial spectra/s the padded FP32 transport costs 9.67 MB/s reads plus 6.81 MB/s writes, charging aligned rows, full masks and per-tile descriptor and quality allowances. The planning comparison uses separate 46.55 MB/s read and 33.01 MB/s write inputs from the reported three-tap replay. The 85.24 MB/s mask-inclusive figure comes from a separate modeled workload. Neither characterizes this graph's sustained transfers. The ledger excludes unfrozen radiometric/noise/quality compute, controller stalls and intermediate spills. The 107-block storage case is a sizing result; it requires a scheduled prototype for throughput or fit claims.

## Review decisions and release gates

- **Science.** Confirm the native product’s band and invalid reflectance rules using the [exact metadata question](native-source-verification.md#exact-metadata-question-for-review). Alternatively qualify independent laboratory records, response and split/negative populations under the [protocol](science-protocol.md). Zero accepted field labels and no promoted model.
- **Interface.** Review sensor counts versus preprocessed model codes, invalid bypass and output-code mapping, scale IDs and accumulator widths, rounding including negative ties, saturation, attention approximation, mask packing and endianness. Then decide descriptor version, scene/frame identity, clipped geometry, stall/reset/partial-frame/error behavior, cache lifetime and pre-ReLU stored format. The current software reuse probe is scoped to a single statically validated scene pair.
- **Implementation.** Reproduce the FP32 bundle and inspect the proposed folded schedule and port budget. Restore a feasible schedule before joint freeze. Integer export and bit-exact parity await science approval and matching integer arithmetic. RTL, Icarus/Vivado, routing, timing, physical readback and whole-board throughput/power are Kalash's validation work. No new physical result is in this package. Reserved groups 600–631 remain unopened.
