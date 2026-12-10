"""Checksum-first local MATLAB inventory; never execute MATLAB or expose pixel values."""
import argparse
import hashlib
import json
import re
from pathlib import Path

from scipy.io import whosmat

REVISION = '889f095bd6831210222b1cc175e13a8c643efec5'
FILENAME = 'Cuprite_f970619t01p02_r02_sc03.a.rfl.mat'
SHA256 = '2c9fa8b09a7587e5ae9680ea0cb5763b214e9042c9950cdbadbdfeee6cff5086'
SIZE = 95320136
FIELDS = {
    'wavelength_centers': {'wavelength', 'wavelengths', 'wave', 'lambda', 'wl', 'wavelengthum', 'wavelengthnm'},
    'wavelength_units': {'wavelengthunit', 'wavelengthunits', 'spectralunits'},
    'bandpass': {'fwhm', 'bandpass', 'bandwidth', 'bandwidths', 'spectralresponse'},
    'bad_band_mask': {'bbl', 'badbands', 'badbandlist', 'bandvalid', 'bandmask'},
    'pixel_validity': {'pixelmask', 'validmask', 'validpixels', 'nodata', 'dataignorevalue'},
    'radiometry': {'reflectancescalefactor', 'scalefactor', 'gain', 'gains', 'offset', 'offsets', 'units', 'reflectanceunits'},
    'geometry': {'mapinfo', 'crs', 'projection', 'geotransform', 'georeference', 'latitude', 'longitude'},
    'acquisition': {'acquisitionid', 'flightid', 'sceneid', 'acquisitiondate', 'flightdate', 'metadata', 'header'},
}


def inventory(path, *, expected_sha256=SHA256, expected_size=SIZE):
    """Return names/classes/shapes only after exact size and hash verification.

    Alias hits are discovery hints, not verified calibration. Nested structures
    and MATLAB 7.3/HDF5 are intentionally not interpreted by this reader.
    """
    path = Path(path)
    if not isinstance(expected_sha256, str) or not re.fullmatch('[0-9a-f]{64}', expected_sha256):
        raise ValueError('expected lowercase SHA-256 required')
    if type(expected_size) is not int or expected_size <= 0:
        raise ValueError('expected positive byte size required')
    if path.stat().st_size != expected_size:
        raise ValueError('file size mismatch; do not parse')
    with path.open('rb') as source:
        digest = hashlib.sha256()
        for chunk in iter(lambda: source.read(1024 * 1024), b''):
            digest.update(chunk)
        observed = digest.hexdigest()
        if observed != expected_sha256:
            raise ValueError('SHA-256 mismatch; do not parse')
        source.seek(0)
        variables = whosmat(source, appendmat=False)
    rows = [{'name': name, 'shape': list(shape), 'matlab_class': kind}
            for name, shape, kind in variables]
    normalized = {name: re.sub('[^a-z0-9]', '', name.lower()) for name, _, _ in variables}
    candidates = {field: [name for name, key in normalized.items() if key in aliases]
                  for field, aliases in FIELDS.items()}
    return {'observed_sha256': observed, 'bytes': expected_size, 'checksum_verified': True,
            'top_level_variables': rows,
            'three_dimensional_numeric_candidates': [row for row in rows if len(row['shape']) == 3
                and row['matlab_class'] in ('double', 'single', 'int8', 'uint8', 'int16', 'uint16', 'int32', 'uint32', 'int64', 'uint64')],
            'calibration_name_candidates': candidates,
            'calibration_verified': False, 'flight_match_verified': False,
            'labels_assigned': False, 'redistribution_authorized': False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('path', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    try:
        report = inventory(args.path)
    except (OSError, ValueError, NotImplementedError, TypeError) as exc:
        parser.exit(1, f'audit failed: {exc}\n')
    report['source_revision'] = REVISION
    report['source_filename'] = FILENAME
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n', encoding='utf-8')


if __name__ == '__main__':
    main()
