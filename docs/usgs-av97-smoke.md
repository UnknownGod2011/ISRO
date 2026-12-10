# USGS s07_AV97 specimen smoke test — 2026-12-10

**Status: BLOCKED on real source retrieval. Catalog reviewed; local validator tested on fabricated fixtures only.**

Public sources: [requested USGS ASCII catalog](https://data.usgs.gov/datacatalog/data/USGS%3A586e8c88e4b0f5ce109fccae), [USGS v7 data release](https://doi.org/10.5066/F7RR1WDJ). Indexed catalog text confirms the s07_AV97 prefix, 224 nominal AVIRIS-Classic 1997 channels, separate ASCII wavelength/FWHM records, and deleted-channel sentinel -1.23e34. Reflectance is dimensionless; wavelength and FWHM are in wavelength units (catalog gives nm or microns as examples). The actual unit of each requested AV97 file has NOT been inspected. No archive index, exact member names or raw file bytes were retrieved. Planned specimen: kaolinite KGa-1, subject to archive confirmation.

## Access log

From the local execution container, for each URL:
```sh
curl -L -sS --connect-timeout 4 --max-time 8 -o /tmp/usgs_probe -w 'HTTP %{http_code} bytes=%{size_download}\n' "$url"
```

| URL | Observed result |
| --- | --- |
| https://www.sciencebase.gov/catalog/item/586e8c88e4b0f5ce109fccae?format=json | curl: (6) Could not resolve host: www.sciencebase.gov; HTTP 000 bytes=0; exit 6 |
| https://data.usgs.gov/datacatalog/data/USGS%3A586e8c88e4b0f5ce109fccae | curl: (6) Could not resolve host: data.usgs.gov; HTTP 000 bytes=0; exit 6 |

Direct web page opens also returned inaccessible, though the indexed catalog description was available. The download helper rejected the metadata URL as not successfully viewed. This is an execution-environment access failure, not evidence that USGS is offline.

| Evidence item | Status |
| --- | --- |
| Expected channels | 224 (catalog, not measured) |
| Observed channels (all three records) | Unavailable |
| Actual wavelength/FWHM unit | Unverified |
| Specimen SHA-256 | Unavailable |
| Wavelength SHA-256 | Unavailable |
| FWHM SHA-256 | Unavailable |
| Flight-specific match | Not tested or established |

## Local validation

Re-ran the prior 18 tests against matching PR file hashes, then added seven tests for record-role/variant/specimen checks, catalog channel-count rejection, explicit unit evidence, missing-channel masking and independent checksum comparison. Python 3.13.5 / NumPy 2.3.5: **25/25 passed** with `python -m unittest discover -s tests -v`. The new tests use wholly synthetic 224-channel records (including one masked specimen channel). The tested normalization and hashes belong to fixtures only, not USGS files.

## Run after obtaining the records

Download the official archive using the catalog's data link, retain its source URL and archive SHA-256, and extract one actual specimen with its corresponding wavelength and FWHM files from the same s07_AV97 release. Inspect their titles, specimen metadata, member names, and units. Do not guess these fields. Run from the repository root:

```sh
python -m science.usgs_smoke \
  --specimen "$SPECIMEN_FILE" \
  --wavelength "$WAVELENGTH_FILE" \
  --fwhm "$FWHM_FILE" \
  --sample-id "$VERIFIED_SAMPLE_ID" \
  --wavelength-unit "$VERIFIED_UNIT" \
  --unit-evidence "$UNIT_DOCUMENTATION" \
  --output runs/usgs-av97-smoke.json
```

The command checks local record consistency and records titles, file lengths, hashes, observed counts, masked values, units and ranges. Role/name checks and operator-supplied unit evidence are not source authentication; review those against the official archive. Source authentication and flight matching remain false in the report. Do not use this report to establish a Cuprite flight-specific grid without original flight calibration and separate verification. Keep the 1995 mineral map separate from 1997 imagery; no registration or label change in this work package. No raw records or private material committed.
