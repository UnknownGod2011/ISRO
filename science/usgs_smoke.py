"""Local s07_AV97 three-record smoke test; no flight calibration inference."""
import argparse
import json
import re
from pathlib import Path

import numpy as np

from science.public_data import load_usgs_v7

CATALOG = 'https://data.usgs.gov/datacatalog/data/USGS%3A586e8c88e4b0f5ce109fccae'
VARIANT = 's07_AV97'
EXPECTED_CHANNELS = 224  # USGS catalog declaration, not a measured flight grid


def _compact(text):
    return re.sub(r'[^a-z0-9]', '', text.lower())


def inspect_records(specimen, wavelength, fwhm, *, sample_id, wavelength_unit,
                    unit_evidence):
    """Validate local files against catalog expectations and record provenance.

    Role and sample checks use names/titles, not an authenticated archive index.
    Unit evidence must be supplied from the actual records or documentation;
    this function records that evidence, not independently authenticates it.
    """
    if wavelength_unit not in ('um', 'nm') or not unit_evidence.strip():
        raise ValueError('explicit wavelength/FWHM unit and supporting evidence required')
    paths = tuple(map(Path, (specimen, wavelength, fwhm)))
    spectrum = load_usgs_v7(*paths, sample_id=sample_id, variant=VARIANT,
                            wavelength_unit=wavelength_unit)
    labels = [_compact(p.name + ' ' + title)
              for p, title in zip(paths, spectrum.titles)]
    if 'wavelength' not in labels[1] or not any(t in labels[2] for t in ('fwhm', 'bandpass')):
        raise ValueError('wavelength and FWHM record roles must be identifiable')
    if (any(t in labels[0] for t in ('wavelength', 'bandpass', 'fwhm'))
            or not _compact(sample_id) or _compact(sample_id) not in labels[0]):
        raise ValueError('specimen role or sample identifier mismatch')
    if spectrum.reflectance.size != EXPECTED_CHANNELS:
        raise ValueError(f'catalog expects {EXPECTED_CHANNELS} channels')
    if not spectrum.valid.any():
        raise ValueError('specimen has no valid reflectance channels')
    return {
        'catalog_url': CATALOG, 'variant': VARIANT, 'sample_id': sample_id,
        'evidence_scope': 'local library-record consistency only',
        'source_authenticated': False, 'flight_match_verified': False,
        'declared_channel_count': EXPECTED_CHANNELS,
        'observed_channel_count': int(spectrum.reflectance.size),
        'valid_reflectance_channels': int(spectrum.valid.sum()),
        'masked_reflectance_channels': int((~spectrum.valid).sum()),
        'source_wavelength_fwhm_unit': wavelength_unit,
        'unit_evidence_supplied_by_operator': unit_evidence,
        'normalized_wavelength_fwhm_unit': 'um',
        'reflectance_unit': 'dimensionless',
        'wavelength_range_um': [float(spectrum.wavelengths_um.min()),
                                float(spectrum.wavelengths_um.max())],
        'fwhm_range_um': [float(spectrum.fwhm_um.min()), float(spectrum.fwhm_um.max())],
        'strictly_increasing_wavelengths': bool(np.all(np.diff(spectrum.wavelengths_um) > 0)),
        'records': [{'role': role, 'filename': path.name, 'title': title,
                     'sha256': digest, 'bytes': path.stat().st_size}
                    for role, path, title, digest in zip(
                        ('specimen', 'wavelength', 'fwhm'), paths,
                        spectrum.titles, spectrum.sha256)],
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--specimen', required=True, type=Path)
    p.add_argument('--wavelength', required=True, type=Path)
    p.add_argument('--fwhm', required=True, type=Path)
    p.add_argument('--sample-id', required=True)
    p.add_argument('--wavelength-unit', required=True, choices=('um', 'nm'))
    p.add_argument('--unit-evidence', required=True, help='record title or documentation supporting both units')
    p.add_argument('--output', type=Path)
    args = p.parse_args()
    try:
        result = inspect_records(args.specimen, args.wavelength, args.fwhm,
                                 sample_id=args.sample_id, wavelength_unit=args.wavelength_unit,
                                 unit_evidence=args.unit_evidence)
    except (OSError, ValueError) as exc:
        p.exit(1, f'smoke test failed: {exc}\n')
    report = json.dumps(result, indent=2, allow_nan=False) + '\n'
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(report, encoding='utf-8')
    else:
        print(report, end='')


if __name__ == '__main__':
    main()
