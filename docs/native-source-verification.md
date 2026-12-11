# Cuprite native source verification

Retrieved and audited 2026-12-12. The [eligibility manifest](data-qualification.json) records exact source URLs, sizes, SHA-256s and the remaining gaps. The [JPL free-data listing](https://aviris.jpl.nasa.gov/data/free_data.html) identifies the acquisition, and the [JPL flight index](https://avng.jpl.nasa.gov/pub/ABoselli/f970619t01p02_r02c/) lists a native scene-03 raster at 134 MiB and the larger full flight archive at roughly 590 MiB. Only the requested loose source files and pinned separate mirror were downloaded. The project keeps these bytes in local ignored data. No redistribution rights are inferred from download access.

## What the bytes establish

- The native raster is 140,836,864 bytes. Its SHA-256 independently matches the previously reported native digest. The [native ENVI header](https://avng.jpl.nasa.gov/pub/ABoselli/f970619t01p02_r02c/f970619t01p02_r02_sc03.a.hdr) specifies 512 lines, 614 samples, 224 bands, zero offset, BIP, signed INT16 and big-endian order; wavelength units are marked unknown. The [flight product README, *.rfl section](https://avng.jpl.nasa.gov/pub/ABoselli/f970619t01p02_r02c/f970619t01p02_r02.rfl.a.readme) establishes 10000 stored counts per unit reflectance factor. Inventorying the [pinned MAT mirror](https://huggingface.co/datasets/danaroth/cuprite/blob/889f095bd6831210222b1cc175e13a8c643efec5/Cuprite_f970619t01p02_r02_sc03.a.rfl.mat) yielded a sole `X` variable, signed INT16, the same shape and zero mismatches across all 70,418,432 stored values. These are source-integrity checks.
- The acquired flight `.spc` has 224 records, one-based channels 1–224. Its product README specifies center/FWHM in nm and Gaussian-equivalent bandwidths. The band centers range from 369.85 to 2506.81 nm, and FWHM from 8.30 to 11.18 nm. Native order goes backwards at three spectrometer joins, after channels 32, 96 and 160. Channels 190 and 194 are 2168.69/2208.60 nm, with 10.67/10.60 nm FWHM. Preserve native index order and confine any pilot to ordered valid support; archive availability alone cannot establish the input response used by the reflectance inversion.
- The native header, flight header and reflectance README supply neither a 224-band eligibility convention nor an invalid/missing reflectance code or mask rule. No scene georeferencing is present in the ENVI header. No pilot, mask generation, registration, labeling or model selection was performed.
- The [JPL 1995 RTGC header](https://popo.jpl.nasa.gov/1995_cuprite_RTGC_rfl_cube/cuprite.95.cal.rtgc.v.hdr) independently verifies 972×614×224, little-endian INT16 BIL and a 1228-byte offset. It lists channel centers, but omits wavelength units, FWHM, CRS, scale, BBL and nodata. A successful 65,536-byte range request at the end of the [L2 ZIP](https://popo.jpl.nasa.gov/1995_cuprite_RTGC_rfl_cube/cuprite_1995_L2.zip) verified that it contains the raster and header plus two macOS filesystem sidecars. The decompressed header matches the loose header byte for byte and passes the ZIP member CRC. No additional calibration or geometry member is listed. No 1995 raster was downloaded, and conventions from a different RTGC workflow were not applied.
- [NASA ORNL DAAC Pre-Delta-X L2](https://data.nasa.gov/dataset/pre-delta-x-l2-aviris-ng-surface-spectral-reflectance-across-mrd-la-usa-2015-2016-35583) is a possible engineering-only external check. The user guide documents explicit band quality and `-9999` invalid data, distinct from visible scene conditions. Its 425/432-band sensor, coastal Louisiana sites and lack of independently reviewed Cuprite-type labels make it ineligible as a substitute. Inspect a real granule and response functions before proposing qualified use.
- The [USGS v7 release](https://doi.org/10.5066/F7RR1WDJ) and [ASCII catalog metadata mirror](https://data.amerigeoss.org/dataset/asciidata-spectra-in-ascii-text-files-including-separate-files-with-wavelength-and-bandpas-99a0) describe s07_AV97 as a nominal re-convolution and document the library sentinel. ScienceBase catalog JSON and USGS catalog file retrieval returned HTTP 403 after initial connection timeouts. No actual specimen or its wavelength/FWHM record was retrieved. Keep the CC0 release status reported in the repository's [provenance audit](data-provenance.md) separate from unknown rights on other mirrors or individual third-party records.

## Reproduce the narrow native/mirror check

With the pinned CPU environment, from the repository root. Download receipts are frozen in the manifest. These commands read source bytes and compare stored data without restoration or validity inference.

```sh
mkdir -p data/cuprite-source
python - <<'PY'
import hashlib, json, subprocess
from pathlib import Path
audited = json.loads(Path("docs/data-qualification.json").read_text())["sources"][0]
local = Path("data/cuprite-source")
files = [(audited["directory"] + f["member"], f) for f in audited["artifacts"]]
files.append((audited["mirror"]["url"], audited["mirror"]))
for url, expected in files:
    dest = local / url.rsplit("/", 1)[1]
    if not dest.exists() or dest.stat().st_size != expected["bytes"]:
        subprocess.run(["curl", "-fSLsS", "--connect-timeout", "10",
                        "--max-time", "120",
                        "--max-filesize", str(expected["bytes"]), "--continue-at", "-",
                        "-o", str(dest), url], check=True)
    with dest.open("rb") as stream:
        sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
    if dest.stat().st_size != expected["bytes"] or sha256 != expected["sha256"]:
        raise SystemExit(f"size or SHA-256 mismatch: {dest}")
    print(sha256, dest)
PY
python - <<'PY'
from pathlib import Path
import numpy as np
from scipy.io import loadmat
d = Path("data/cuprite-source")
raster = np.memmap(d / "f970619t01p02_r02_sc03.a.rfl", mode="r", dtype=">i2", shape=(512, 614, 224))
mirror = loadmat(d / "Cuprite_f970619t01p02_r02_sc03.a.rfl.mat", variable_names=["X"])["X"]
if mirror.shape != raster.shape or mirror.dtype.kind != "i" or mirror.dtype.itemsize != 2:
    raise SystemExit("unexpected mirror shape or datatype")
mismatches = sum(np.count_nonzero(a != b) for a, b in zip(raster, mirror, strict=True))
if mismatches:
    raise SystemExit(f"{mismatches} mismatched source values")
print(raster.size, "stored values compared; zero mismatches")
PY
```

## Exact metadata question for review

For the inverted AVIRIS reflectance product `f970619t01p02r02c`, native scene `f970619t01p02_r02_sc03.a.rfl`, what is the authoritative 224-channel good/bad-band convention in native channel order, and what stored INT16 code(s) or separate quality mask identify missing or invalid reflectance samples? If all channels are eligible or no reserved code exists, which product document or field confirms each statement? Please identify any source sidecar and applicability to this exact release. A supported geometry product would independently unblock registration review.
