# Historical FP32 checkpoint identity and regeneration

## Diagnosis (development-only)

The [failed low-rank PR run](https://github.com/UnknownGod2011/ISRO/actions/runs/48651774074) ran all six new comparator tests successfully but failed the two existing FP32 checkpoint-dependent class setups. An earlier [hosted run](https://github.com/UnknownGod2011/ISRO/actions/runs/48639372935) passed 116 tests. Both used ubuntu-24.04 image 20261129.29.1 and pinned direct package versions.

[Controlled hosted diagnosis](https://github.com/UnknownGod2011/ISRO/actions/runs/48652991617) on Intel Xeon 6975P-C (job 149533123144) used separate fresh Python processes for each context, on the same runner job:

| Context | Preceding tests | Actual state digest prefix |
| --- | ---: | --- |
| Fresh training, default dispatch | 0 | 3092d01c |
| After low-rank tests | 6 | 3092d01c |
| Old suite prefix | 54 | 3092d01c |
| Full suite prefix | 60 | 3092d01c |
| AVX2-restricted fresh | 0 | d0cbec80 |

All four default contexts match every update digest, not the historical expected digest. The restricted path used ATEN_CPU_CAPABILITY=avx2, ONEDNN_MAX_CPU_ISA=AVX2, DNNL_MAX_CPU_ISA=AVX2, MKL_CBWR=AVX2; it failed the original exact check. Initial state matches, training input hashes for two of four groups differ, and first optimizer update differs. CPU-specific arithmetic is demonstrated; individual operator cause and original failing runner's CPU are not established. No test-order effect observed in these contexts. Local AMD EPYC 9V74 reference runs before/after the six low-rank tests with default AVX512 and restricted AVX2 reproduced the historical hash; local checks used source-verified model/smoke/low-rank/test files plus prior extracted fixture/metric functions, not a full clone (DNS blocked).

## Separate exact state identity from producer retraining

The historical 12-update, seed-42 synthetic smoke-test state is now bundled as `science/fixtures/fp32-smoke-v1.f32le`: 48,576 raw little-endian FP32 bytes (12,144 parameters) in the unchanged model's native state_dict order. No pickle, data, label, private artifact or selected science model. Source model blob dd190fd5f80343a101c93a45c03c16668c7238a9; original training blob fd1a0f38ca0266936bb252ae2a306f05eb35c620. The archive was extracted from the exact locally reproduced state; independently verified raw and named-state hashes:

- Raw file SHA-256: 5aea5b8c8925dee1b710f900be4c53645b1ae3c43f7a51d11009283817e20438
- Git blob: b7e7bc83093dbd33c0b95da0f1c1ea8521b2ee78
- State digest (parameter names and contiguous bytes, unchanged): d27a55a868bb0ce6638d3f8c9deee1ec37da3094cf15a4eca2cf590e3a6f27f3
- Initial state: 2613a589c3f947719a7cf8a084e0819b11d58c529950769cf4b6f3590b5d7bf1

The loader rejects absent/truncated/extended/changed payloads, nonfinite values, initialization drift, incompatible tensor layout and state identity mismatch. No fallback regeneration or alternate digest. The two historical evaluation functions now load that exact state and retain the original pre/post evaluation hash guards; the existing test files are unchanged. New tests independently reject modified state even if a changed payload checksum is supplied, and reject a different regenerated state or reported digest. Four targeted integrity tests and strict producer regeneration passed locally. The original model and training code are unchanged.

From a pinned CPU environment:

```sh
bash scripts/test-cpu.sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m science.fp32_reference --regenerate
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m scripts.check_checkpoint_context --context fresh --require-match
```

The first command validates the frozen payload and runs every regression, including the original exact named-state assertions and modified-state rejection. The last two are strict producer regeneration checks, which must fail on any differing state. Hosted CI reports the actual training digests separately, including mismatches, and checks exact frozen state identity and all tests. A green frozen-state regression is not proof of bit-identical cross-machine training. The failed AVX2 restriction is not imposed. Do not alter expected hashes, tolerance or train recipe to turn a mismatched producer into a passing one. Reserved synthetic groups 600–631 are not opened; INT8/SNN stay HOLD.
