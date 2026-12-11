# Development progress and interface handoff

**Updated:** 2026-12-12. **Status:** development prototype, not a scientific or hardware release. Work is reviewed in [draft PR #1](https://github.com/UnknownGod2011/ISRO/pull/1) on `research/stage1-evaluation`. The main branch is not the development source of truth until review and integration.

## 2026-12-12 source and verification update

| Gate | Status | Evidence |
| --- | --- | --- |
| Native Cuprite source bytes | PASS | JPL raster, header and calibration retrieved and hashed. Zero differences across 70,418,432 values versus the pinned MAT mirror. [Source verification](docs/native-source-verification.md) |
| Native pilot, lab spectra and field labels | BLOCKED | Native channel eligibility and invalid codes remain undocumented. USGS AV97 record download unavailable. No registered independent field truth. [Eligibility record](docs/data-qualification.json) |
| Protocol and development science | Review draft; development FP32 FAIL | Split guard now accepts reviewed specimen manifests and rejects cross-role constituents and byte duplicates. Pinned development reports reproduced. FP32 smoke checkpoint loses to SG; centered PCA is the stronger conventional development control. [Science protocol](docs/science-protocol.md) |
| FP32 fixture parity | PASS | Nine analytic tiles, independent NumPy oracle, maximum difference 8.94e-8; exact invalid bypass. [Handoff and commands](docs/HANDOFF.md) |
| Hardware sizing | Modeled only | Operator/traffic ledger and three schedules; packed folded rows size to 107 RAMB36E1 before added ports and reserves. [Handoff](docs/HANDOFF.md#resource-review) |
| Science-approved FP32, calibrated integer, RTL/board, final holdout | BLOCKED / NOT RUN | Native pilot held, joint ABI pending, calibrated INT8 and SNN held, reserved synthetic groups unopened. [Public research scope](docs/research-scope.md) |

The pinned local baseline passed 133 tests on `3b0ea4410242804025a1a934f74fa0f1f95635ca` ([base Actions run](https://github.com/UnknownGod2011/ISRO/actions/runs/48741644308)). The review branch adds 11 regressions. The strict producer regeneration matched the preserved original state on the local AMD host. Earlier evidence below records historical revisions and fixtures.

## Latest verified evidence

| Work item | Status | Evidence |
| --- | --- | --- |
| Dataset-free regression | 126/126 hosted tests passed with exact archived reference; prior low-rank revision failed two existing checkpoint setup guards despite six new tests passing | [Fix CI 48653928896](https://github.com/UnknownGod2011/ISRO/actions/runs/48653928896), [diagnosis 48652991617](https://github.com/UnknownGod2011/ISRO/actions/runs/48652991617), [reproduction](README.md#dataset-free-cpu-regression) |
| FP32 graph and signed residual | Implemented; nontrained fixtures and synthetic development only | [Model contract](docs/fp32-baseline.md) |
| Tile/interface version | fp32-dev-v1; 224 bands, BCHW reference and BIP fixture arrays, 3-pixel halo, explicit masks, variable clipped core | [Interface](docs/fp32-interface-v1.md) |
| Dense vs left-tile projection reuse | Two synthetic cases pass; first mismatch null, observed maximum absolute difference 0.0. 4,940 to 4,484 branch-position projections (9.23% fewer), four batched Conv2d invocations in each schedule | [Reuse parity](docs/fp32-projection-reuse.md) |
| Known-depth recovery | Tested learned arms did not beat classical denoising on the development benchmark; false dips and negative depth bias observed | [Paired benchmark](docs/paired-benchmark.md), [diversity ablation](docs/diversity-ablation.md), [loss comparison](docs/feature-loss.md) |
| Real data qualification | Blocked: published mirror checksum is not a measured payload hash; original flight calibration and independent labels remain unverified | [Mirror audit](docs/cuprite-mirror-audit.md), [data provenance](docs/data-provenance.md), [reference audit](docs/usgs-av97-smoke.md) |
| Science-approved checkpoint, calibrated INT8, full-network RTL | HOLD | No promoted model or integer handoff yet |
| Reserved synthetic groups 600-631 | Unopened | Do not generate or evaluate during development |

The cited hosted CI ran all 116 tests in 5.204 s and passed on commit `aa6bcc98b16821ec532bedcc30e2b67098b953b7` (job 149484410597). Earlier CI on `3ed610ea18248b59fe05e63faa340610a46b20b3` also passed. Documentation updates do not imply that a new CI run has completed. The projection-count reduction is a software fixture measurement, not measured FPGA throughput, energy, BRAM or bandwidth.

## Runtime-clipped FP32 extension

Six added regression tests cover the 32x6 right tail at x=608, a bottom-clipped tail, a one-pixel corner and both-narrow cores. All 22 targeted tests passed locally; no mismatch within the unchanged tolerance. The 32x6 tail pair uses 3,800 dense vs 3,344 reuse projection sites (456 saved, 12% for this pair). Both input samples and masks replicate at true scene edges only. See [clipped parity results and reproduction](docs/fp32-clipped-parity.md). The full suite was not rerun locally on this revision; the hosted full suite passed as noted above. Cross-machine regeneration of the trained smoke checkpoint remains a separate open reproducibility issue: a local backend toggle changed raw parameter bytes. Keep the strict digest guard and separate analytic-fixture parity from checkpoint identity. Integer wire semantics remain unfrozen.

## Reproduce the development handoff

Use the exact dependency installation in [README.md](README.md#dataset-free-cpu-regression), then:

```sh
bash scripts/test-cpu.sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m science.fp32_interface --output-dir runs/fp32-dev-v1
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m science.projection_reuse --output runs/fp32-reuse.json
```

The interface generator supplies analytic, nontrained FP32 parameters and two adjacent tiles including a clipped edge, expected intermediate values and signed residual output, plus masks and a manifest of array shapes/dtypes/hashes. No dataset download, private file, trained checkpoint or integer specification is needed. Outputs stay in ignored `runs/`. Replicate-at-true-scene-edge is a development fixture policy, not a final acquisition/transport specification.

## Historical checkpoint reproducibility

[Reference and diagnosis](docs/fp32-reference-reproducibility.md): on the Intel hosted runner, fresh, after low-rank, old-prefix and full-prefix training all produced the same nonreference digest. AVX2 restrictions still failed and reproduced the previously reported alternative digest. The exact original synthetic state is now archived, validated by both payload and original parameter-name/byte SHA-256; the original training recipe and strict regeneration command remain intact. Both original evaluation digest checks and tests are preserved. No alternate hash, relaxed tolerance, or replacement trained model is accepted. The fixture is not a science-approved checkpoint. Four new integrity tests and strict local producer regeneration passed. Hosted full regression passed 126/126 in 9.887 s on commit `2dee1b4ef7befcd2e16b027dce02dcd7e32a2436` (run 48653928896, job 149536477433), including both original checkpoint tests, altered-state rejection and all six low-rank tests. AMD EPYC 7763/AVX2 regenerated the historical digest in all four contexts. The previous Intel mismatch remains visible; a green frozen-state suite does not establish Intel/WSL2 bit-identical retraining. Exact frozen-state evaluation on a runner with a differing training digest has not yet been observed in hosted CI.

## Stronger development comparator

[Centered PCA low-rank comparator](docs/low-rank-baseline.md) selects rank 3 using existing calibration groups only. On the unchanged synthetic development inputs, PCA depth MAE A/B is 0.272830/0.273303 pp versus SG 0.337911/0.337610 pp and raw 0.874654/0.887105 pp. Paired background-bootstrap intervals favor PCA over SG on both features. Six new targeted tests passed locally in an isolated source-function replay and two reports are byte-identical. Full hosted regression is separate. No learned training or new data, no reserved-group access; this is not field evidence, nor a published HyDRoS/FastHyDe reproduction. Continue the data qualification hold on model promotion and calibrated export.

## Unlabeled local Cuprite pilot

[Reproducible pilot CLI and fixture report](docs/cuprite-unlabeled-pilot.md): fixed SG window 21 and centered rank-3 PCA, explicit native ROI/probes, checksum-first ENVI input, one input-defined complete-case pixel mask, and paired depth-shift distributions (raw is not truth). No real scene run: local verified raster and product-specific metadata remain unavailable. Fabricated 6x6x26 fixture retained 32/36 common pixels and 873/900 selected samples. Seven targeted tests passed locally using the original reader and depth module; repeat CLI report byte-identical. No labels, mineral detection, model selection, reserved holdout access or calibrated exports. Full hosted regression for this addition is a separate check.

## Cuprite label qualification

See [public-source label audit](docs/cuprite-label-qualification.md) for five candidate geolocated XRD specimen descriptions, a same-flight mineral-mapping comparator and exact geometry-file listings. No registration or pixel labels are accepted: coordinate-to-pixel geometry, sample representativeness, time correspondence and independent absence controls remain open. No further model-selection runs or calibrated exports until the science gate is satisfied.

## Next handoffs and acceptance gates

1. **Science/data:** establish source bytes and hashes, flight/scene identity, product-specific wavelength/FWHM, radiometry, validity masks, reuse rights, independent label registration and leakage-safe splits. Do not assume matching band counts establish calibration.
2. **Hardware/interface:** review the current operator graph, tile descriptors, BIP mapping, masks, true-edge handling and raw signed bypass. Reconcile projection index/lifetime, ports/banks, DDR read/write traffic and buffering using the same graph; keep modeled estimates separate from measured harness results. No final packet ABI or integer rounding/scales are approved.
3. **FP32 science gate:** after data qualification, compare known-depth recovery and downstream detection against raw, smoother and strong conventional controls. Select using development/calibration only; justify margins and report paired uncertainty. Negative results remain evidence. Pause further synthetic loss searches while the data blocker remains.
4. **Precision and implementation:** only after a science-approved FP32 model, pin the matching weights, calibration, integer arithmetic and golden vectors. Evaluate the simplest passing design first; promote additional computation-saving variants only with matched scientific and end-to-end cost evidence. Require Python/integer/RTL/physical parity and measured full-network timing, traffic and power before making those claims.

## Immediate review tasks (not an integer interface freeze)

- Hardware review: reproduce the clipped-pair tests; audit left-only cache lifetime, runtime tile origin/core/halo, validity propagation, input/output word counts and stall/reset/end-of-frame semantics. Use test-only traffic to account for masks, descriptors and both DDR directions. Keep the pre-ReLU FP32 cache boundary distinct from any proposed quantized stored boundary. Reconcile ports and bank allocation before approving a stored cut; no new network RTL freeze.
- Joint interface review: explicitly choose raw sensor versus preprocessed model input/output domains, coding, scale/offset, mask packing and bit order. Invalid FP32 model slots copy the model input exactly; preservation of a sensor code across preprocessing requires a separate raw bypass and agreed output representation. For an eventual integer golden contract, cover spectral gaps, fully invalid neighborhoods, a valid neighbor with an invalid center, and both saturation directions. No candidate format or scale is approved by this page.
- Science/data: resolve payload integrity, acquisition-specific metadata and independent label qualification before resuming model-selection experiments. For checkpoint reproducibility, record the environment, initial/input and per-update parameter digests, identify the first mismatch, and keep the existing expected hash and tests intact. An eventual versioned immutable reference checkpoint must retain the verified parameter identity; a newly regenerated but different digest is not a substitute.

## Unlabeled Cuprite pilot validity gate

[Scene-03 no-run and documentation audit](docs/cuprite-unlabeled-pilot.md#scene-03-validity-audit-no-run-2026-12-11): collaborator-side archive inspection found neither the product-specific good/bad-channel convention nor invalid/missing reflectance convention. No real-scene pilot run, manifest digest, mask coverage or depth-shift results. Same-flight radiance documentation and the USGS RTGC convention do not authorize a substitute. Continue fail-closed HOLD. The fixture-only pilot revision passed all 133 hosted regression tests (6.423 s, [run 48657368753](https://github.com/UnknownGod2011/ISRO/actions/runs/48657368753)); this is not real scene validation.

## Contributor synchronization

Read this page and the draft PR before changing an interface or running an experiment. Record the exact revision, commands, test status, measured versus estimated evidence, first mismatch if any, blockers and next handoff. Keep work on separate branches; do not merge or publish raw data, private correspondence, restricted files, secrets or unsupported scientific/hardware claims.
