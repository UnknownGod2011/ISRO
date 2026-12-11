# FP32 development interface v1 (not a deployment freeze)

Version `fp32-dev-v1` is pinned to `science/fp32_model.py` Git blob `dd190fd5f80343a101c93a45c03c16668c7238a9` from commit `69121f35ee47aa6334a1826afe0e8824c9042048`. The fixture generator rejects different source bytes. This is the existing unpruned software graph, not a science-approved checkpoint, INT8 specification, physical transport implementation or full-network hardware result. No training or test-set data is used by the fixture. INT8 remains HOLD; reserved groups 600-631 remain untouched.

## Tensor and operator contract

The reference takes finite float32 BCHW, default C=224, and produces BCHW with H-6,W-6. In the table, h,w are the actual output core height/width (not necessarily 32), H=h+6,W=w+6; B is batch size. Convolutions are cross-correlations with bias, unit stride, no spatial padding, except the explicitly described spectral tap support. PyTorch Conv2d weights are [out_channels,in_channels/groups,kH,kW]; spectral tap weights are indexed by increasing offset (-radius to +radius). All named parameters are included in the generated fixture. There are 11,816 weights excluding bias and 12,144 total parameters. No assumed sensor calibration or wavelength order beyond index order 0..223.

| Operation | Output shape (B omitted) | Definition |
| --- | --- | --- |
| Input and sanitized branch input | 224 x H x W | Invalid slots zeroed for branch computation only |
| Fine/coarse spectral taps | each 224 x H x W | Shared 3/5 taps; out-of-band support zero; every intervening band including center and endpoint must be valid |
| Independent fine/coarse 1x1 projection | each 16 x H x W | ReLU, multiply by pixel-valid gate |
| Fine spatial depthwise 3x3 | 16 x (H-2) x (W-2) | 16 groups, ReLU |
| Fine central crop | 16 x h x w | Remove two pixels per side of fine spatial output, gate at core pixel |
| Coarse spatial depthwise 5x5 | 16 x (h+2) x (w+2) | 16 groups, ReLU, gate at corresponding pixel |
| Q projection from fine | 8 x h x w | 1x1, no activation |
| K and V projections from coarse | each 8 x (h+2) x (w+2) | Separate 1x1, no activation |
| K/V unfold | each 8 x 9 x h x w | 3x3, stride one; channel then row-major neighbor, dy=-1..1 outer, dx=-1..1 inner |
| Attention logits/probabilities | 9 x h x w | Dot product over 8 channels / sqrt(8); masked softmax over 9 neighbors |
| Weighted V sum | 8 x h x w | Sum over neighbor axis |
| Attention output and fusion | 16 x h x w | 1x1 output, gate by any valid neighbor, add fine feature |
| Decoder and masked signed correction | 224 x h x w | 1x1, no activation or clipping; invalid bands get zero correction |
| Restored core | 224 x h x w | Original core + signed correction on valid bands; invalid slots copied exactly |

Mask input may be boolean [224] broadcast across batch/spatial dimensions or full BCHW on the input device; omitted mask means all valid. Every input slot must be finite, including invalid placeholders. Pixel validity is any valid band, not all bands. Latent features are gated at the indicated centers; spatial depthwise convolutions use the gated inputs, not mask-normalized convolution. K/V neighbor eligibility uses coarse pixel validity; all-invalid neighborhoods have zero attention probabilities and zero projected attention contribution (including output bias). A valid pixel with invalid bands may still use other valid bands. Preserve the output core mask separately. No calibration, value-range clipping or assumption of physical reflectance units is made. Zero correction yields identity; negative correction is allowed.

## Tile coordinates and development transport

Scene origin is zero-based (y,x); actual core rectangle is half-open. Three pixels of context on each side are required. At internal boundaries fetch actual neighboring scene samples, never independently pad tiles. For this fixture only, choose **replicate at true scene edges**, using clamped global indices for both values and masks. This is a provisional caller policy; the model itself does not pad spatial scene boundaries. A clipped tile has its true core size (not padded to 32). A fixed-size hardware transport would require an explicit reviewed extension.

Software reference is BCHW; fixture transport payloads are HWC/BIP (band contiguous, x then y in raster order), batch one, C-contiguous little-endian IEEE float32 (`<f4`) and parallel mask bytes (`uint8`, 0/1). Weight arrays use native parameter layout, not BIP. Byte offset of a sample is 4*((y*width+x)*channels+band); masks use the same sample index without the factor 4. JSON descriptor includes tile ID, origin, actual core/input dimensions, halo and true-edge padding in top/bottom/left/right order, word counts, layout/version. These are development descriptors, not a negotiated packet ABI. Ready/valid, stable data/markers on stall, explicit counts, resets, format IDs and scale fields are discussion items only; no physical interface or integer scales/rounding/saturation are defined here.

## Synthetic seam and clipped-edge fixture

A fabricated 32x53 scene uses coordinate-coded bands and seam impulses, a globally invalid spectral gap (70-72), partial invalid bands straddling the seam, and an all-invalid spatial patch. Invalid inputs are deliberately nonzero finite placeholders (-0.125). Analytically assigned, nontrained parameter values exercise both branches and signed corrections. These are test weights only, not any earlier learned checkpoint. No dataset, spectral labels or reserved groups are accessed.

| Tile | Origin y,x | Actual core | Input with halo | Input / output FP32 words |
| --- | --- | --- | --- | ---: |
| 0 | 0,0 | 32x32 | 38x38 | 323456 / 229376 |
| 1 | 0,32 | 32x21 | 38x27 | 229824 / 150528 |

The six shared input columns are the identical global columns 29-34. A whole-scene reference uses a 38x59 padded input and 32x53 output. Expected tile outputs are crops of that reference, not copied from independent tile inference. Compare restored values, signed correction, core-aligned post-ReLU/mask fine/coarse projection traces and pre-decoder fusion, using atol=1e-6 and rtol=1e-6. Projection traces are only the core-aligned subset, not a complete projection-reuse index trace. All five comparisons on both tiles had max absolute difference 0 on the tested CPU. Wrong internal edge replication is detected; zero-head identity and exact invalid-slot copy are tested. This is spatial FP32 equivalence for one synthetic fixture, not integer bit-exact reuse or hardware timing.

## Reproduce locally

From repository root, use Python 3.13.5, NumPy 2.3.5 and torch 2.10.0+cpu:

```sh
python -m pip install -r requirements-model.txt
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m unittest discover -s tests -p 'test_fp32*.py' -v
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m science.fp32_interface --output-dir runs/fp32-dev-v1
```

The generator writes `manifest.json` and `fixture.npz` locally. Load with `np.load(path, allow_pickle=False)`. The NPZ contains 38 named arrays (scene, masks, fixture weights, tile inputs and expected outputs/traces); manifest records shape, dtype and SHA-256 of C-order bytes for every array. Two complete executions yielded identical manifest SHA-256 `1e3504709cd897e728bec796c26741e13cd00e3ed6c5b62f0ab65f3d491c80ab` and NPZ SHA-256 `70e8921db27bf49123c40a4ef9c5235bd4f21c342601294e111c0316f0e0eaff`. This observation is environment-specific. Source guard requires the pinned source bytes (including line endings). No generated binary, model checkpoint, raw data or private materials are committed. All 16 targeted FP32 tests passed (8 new interface tests plus 8 existing model tests, including the existing fixed two-update training smoke regression; no new training/tuning or reserved holdout use). The broader suite was not rerun for this interface-only change.

Open items: verified real calibration and labels, a science-approved FP32 checkpoint, scene-boundary and fixed-size transport agreement, complete projection-reuse trace and schedule parity, calibrated INT8 arithmetic and physical full-network measurement. Do not infer any of these from this fixture.
