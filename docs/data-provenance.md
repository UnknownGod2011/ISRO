# Data provenance and evaluation readiness

| Source | Identifier | Status / purpose |
| --- | --- | --- |
| [NASA/JPL AVIRIS free standard data](https://aviris.jpl.nasa.gov/html/aviris.freedata.html) | f970619t01p02r02 Cuprite reflectance | Listed by provider; not downloaded or verified here. Development only. |
| [USGS Spectral Library v7](https://doi.org/10.5066/F7RR1WDJ) | DOI 10.5066/F7RR1WDJ | Public release, CC0 according to provider. Sample files and response-grid matching pending. |
| [USGS Cuprite mineral map](https://www.usgs.gov/media/images/aviris-scene-flown-over-cuprite-nevada) | AVIRIS-derived 1995 map | Candidate reference; not independent pixel truth. Acquisition identity, registration and field support pending. |

Required manifest fields before actual data use: source URL, acquisition ID/date, archive and extracted file SHA-256, reuse terms, product units, gain/offset, wavelengths, bandwidths/FWHM, invalid band and pixel masks, geometry, label source, registration uncertainty, and split membership. Missing values must be explicit; do not invent a wavelength mapping from band numbers.

Reserve an untouched independent acquisition before model or detector tuning. Keep training, hyperparameter selection, quantizer calibration and final evaluation distinct. Use buffered spatial blocks when developing on one acquisition. Group spectra by physical specimen when using library samples. Separate known-depth synthetic truth, independently supported labels and descriptive real-scene results.

The current diagnostic uses an invented grid and triangular absorption features, not AVIRIS sensor metadata or USGS mineral spectra. It cannot support mineral classification, flight readiness or scientific recovery claims.
