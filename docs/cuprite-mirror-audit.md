# Cuprite mirror audit — 2026-12-10

**Status: source listing verified; payload retrieval blocked.** No synthetic loss tuning, INT8 work, or reserved-test access in this work package.

## Public source evidence

- Requested [Hugging Face file listing](https://huggingface.co/datasets/danaroth/cuprite/blob/main/Cuprite_f970619t01p02_r02_sc03.a.rfl.mat); [pinned file listing](https://huggingface.co/datasets/danaroth/cuprite/blob/889f095bd6831210222b1cc175e13a8c643efec5/Cuprite_f970619t01p02_r02_sc03.a.rfl.mat) at revision `889f095bd6831210222b1cc175e13a8c643efec5` reports the same SHA-256 as main.
- [Raw main LFS pointer](https://huggingface.co/datasets/danaroth/cuprite/raw/main/Cuprite_f970619t01p02_r02_sc03.a.rfl.mat) publishes payload SHA-256 `2c9fa8b09a7587e5ae9680ea0cb5763b214e9042c9950cdbadbdfeee6cff5086` and exact size 95,320,136 bytes. These are expected values, not measured locally. The separate Xet identifier is not the payload SHA-256.
- [Mirror README](https://huggingface.co/datasets/danaroth/cuprite/blob/main/README.md) identifies the named scene as a reflectance product, points to the university source, and declares license `unknown`. [NASA/JPL standard-data listing](https://aviris.jpl.nasa.gov/html/aviris.freedata.html) lists Cuprite flight `f970619t01p02r02` reflectance (604,730 KB full flight). [University file listing](https://www.ehu.eus/ccwintco/index.php?title=Archivo%3ACuprite_f970619t01p02_r02_sc03.a.rfl.mat) lists the same filename and rounded 90.9 MB size. Filename and size are consistent with a candidate same-flight subset; no byte-level equivalence to the university copy, original flight or earlier pilot is established. This is not an independent acquisition.
- [Mirror directory](https://huggingface.co/datasets/danaroth/cuprite/tree/main) also lists `Cuprite_S1_F224` and `Cuprite_S1_R188` ENVI pairs. Their calibration must not be attached to the named MAT file without documented correspondence. No companion flight calibration file is identified for this MAT in the listing. No redistribution authorization inferred from public availability.

## Retrieval attempt

From the local execution container:

```sh
curl -L --fail --silent --show-error --connect-timeout 5 --max-time 15 \
  -o cuprite.mat -w 'HTTP %{http_code} bytes=%{size_download}\n' \
  'https://huggingface.co/datasets/danaroth/cuprite/resolve/889f095bd6831210222b1cc175e13a8c643efec5/Cuprite_f970619t01p02_r02_sc03.a.rfl.mat'
```

Observed: `curl: (6) Could not resolve host: huggingface.co`, `HTTP 000 bytes=0`, exit 6. No output MAT file existed. Direct web open of the pinned binary also returned inaccessible; the download helper rejected the URL as not successfully viewed. This is a local/tool access blocker, not proof of a server outage or an HTTP 403 from Hugging Face. Earlier university HTTP 403 was user-reported, not independently reproduced here. No payload hash computed.

## Inventory and outstanding gaps

| Field | Evidence status |
| --- | --- |
| Expected payload size and checksum | Published pointer, confirmed against file listing for SHA-256 |
| Observed size and checksum | Unavailable, zero payload bytes retrieved |
| MATLAB format, variables, shapes, classes, axis order | Uninspected |
| Product type | Reflectance per filename/README; stored units, scale/gain/offset unverified |
| Wavelength centers, units, FWHM/response functions | Uninspected; cannot assign bands to physical features |
| Bad-band list, invalid pixels, nodata | Uninspected |
| Flight/scene identity, spatial registration, projection | Claimed filename only; original metadata and correspondence outstanding |
| Reuse/redistribution terms | Mirror license unknown; confirm original terms before redistribution (none here) |

A [third-party analysis of the same-named university file](https://github.com/sulenurtopgull/cuprite-hyperspectral-spectral-analysis) reports variable X with shape 512 x 614 x 224. Treat this solely as a candidate expectation, not an observed property of this mirror; the actual MAT variable inventory, orientation and dtype remain unknown. No labels are assigned or inferred from array content, and the 1995 map remains separate.

## Local checksum-first audit after retrieval

Install the separate audit dependency (`python -m pip install -r requirements-audit.txt`), keep the MAT file under ignored `data/` and run:

```sh
python -m science.cuprite_audit data/Cuprite_f970619t01p02_r02_sc03.a.rfl.mat --output runs/cuprite-audit.json
python -m unittest discover -s tests -p test_cuprite_audit.py -v
```

The CLI refuses size/hash mismatch before parsing. It uses SciPy whosmat for a top-level MATLAB variable name/shape/class inventory only, with explicit candidate aliases for calibration-related fields. No execution of MATLAB, loading of pixel arrays, mineral classification, or assumption that field names prove calibration; nested metadata is not interpreted, and unsupported formats (including MATLAB 7.3/HDF5) require a separate reviewed reader. Empty alias results do not prove a metadata field is absent. Review actual calibration fields against original flight documentation before any scientific use. A successful checksum confirms agreement with the published mirror pointer only, not the NASA original or scientific suitability.

Six new tests passed using fabricated compressed MATLAB fixtures (Python 3.13.5, SciPy 1.17.0, NumPy 2.3.5): shape/class discovery, candidate metadata inventory, exact checksum and size gating, pointer rejection, pinned-default rejection and invalid expected metadata. The 30 existing public-data, USGS smoke and split tests also passed (36/36 targeted tests total). No actual data parsed; no previous training suite rerun for this isolated audit. No dataset bytes, generated pixel data, labels, private material, field claims or changes to the reserved test. INT8 stays HOLD.
