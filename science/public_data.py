"""Strict local readers for documented AVIRIS ENVI and USGS v7 ASCII assets.

No downloading, inferred calibration, reprojection, or label attachment.
"""
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import numpy as np


ENVI_TYPES = {1: 'u1', 2: 'i2', 3: 'i4', 4: 'f4', 5: 'f8',
              12: 'u2', 13: 'u4', 14: 'i8', 15: 'u8'}
USGS_DELETED = -1.23e34


def file_sha256(path):
    with Path(path).open('rb') as stream:
        digest = sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def read_envi_header(path):
    """Parse scalar and braced multiline ENVI fields without guessing defaults."""
    lines = Path(path).read_text(encoding='utf-8-sig').splitlines()
    if not lines or lines[0].strip().upper() != 'ENVI':
        raise ValueError('expected an ENVI header')
    result = {}
    key = None
    for line in lines[1:]:
        line = line.strip()
        if not line or line.startswith(';'):
            continue
        if key is None:
            if '=' not in line:
                raise ValueError('malformed header field')
            name, value = line.split('=', 1)
            name, value = name.strip().lower(), value.strip()
            if not name or name in result:
                raise ValueError(f'duplicate or empty header field: {name}')
            result[name] = value
            if value.startswith('{') and not value.endswith('}'):
                key = name
        else:
            result[key] += ' ' + line
            if line.endswith('}'):
                key = None
    if key is not None:
        raise ValueError('unterminated header field')
    return result


def _required(header, key):
    if key not in header or not header[key].strip():
        raise ValueError(f'missing metadata: {key}')
    return header[key]


def _vector(header, key, bands):
    value = _required(header, key)
    if not (value.startswith('{') and value.endswith('}')):
        raise ValueError(f'{key} must be a braced list')
    a = np.array([float(v.strip()) for v in value[1:-1].split(',')])
    if a.shape != (bands,) or not np.isfinite(a).all():
        raise ValueError(f'{key} must contain {bands} finite values')
    return a


def _micrometers(values, unit):
    unit = unit.strip().lower().strip('{}').strip()
    factors = {'nm': 0.001, 'nanometers': 0.001, 'nanometres': 0.001,
               'um': 1., 'microns': 1., 'micrometers': 1., 'micrometres': 1.}
    if unit not in factors:
        raise ValueError(f'unsupported wavelength unit: {unit}')
    return values * factors[unit]


def _evidence(value, name):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f'{name} is required')
    return value.strip()


@dataclass(frozen=True)
class AvirisReflectance:
    acquisition_id: str
    source_url: str
    metadata_source: str
    wavelengths_um: np.ndarray
    fwhm_um: np.ndarray
    band_valid: np.ndarray
    scale_factor: float
    ignore_value: float | None
    raw: np.ndarray  # read-only memmap view in (line, sample, band) order
    header_sha256: str
    raster_sha256: str

    def read(self, rows=slice(None), cols=slice(None)):
        """Return float64 reflectance and validity for a requested spatial window.

        Invalid/negative samples become NaN, never zero. No clipping above one.
        The caller must select a verified increasing spectral window for depth metrics.
        """
        if not isinstance(rows, slice) or not isinstance(cols, slice):
            raise TypeError('use spatial slices; band order is preserved')
        raw = self.raw[rows, cols, :]
        valid = np.isfinite(raw) & self.band_valid
        if self.ignore_value is not None:
            valid &= raw != self.ignore_value
        values = raw.astype(np.float64) / self.scale_factor
        valid &= np.isfinite(values) & (values >= 0)
        values[~valid] = np.nan
        return values, valid


def open_aviris_reflectance(header_path, raster_path, *, acquisition_id,
                            source_url, metadata_source):
    """Open an explicit ENVI reflectance pair; never infer scale, BBL or geometry.

    For legacy RFL assets without ENVI headers, construct a sidecar ONLY from
    original product documentation/calibration and cite it in metadata_source.
    This reader supports scalar stored-value / scale calibration, not gain/offset
    transformations, radiance conversion, or imagery-to-label alignment.
    """
    acquisition_id = _evidence(acquisition_id, 'acquisition_id')
    source_url = _evidence(source_url, 'source_url')
    metadata_source = _evidence(metadata_source, 'metadata_source')
    header_path, raster_path = Path(header_path), Path(raster_path)
    h = read_envi_header(header_path)
    lines, samples, bands = (int(_required(h, k)) for k in ('lines', 'samples', 'bands'))
    if min(lines, samples, bands) <= 0:
        raise ValueError('dimensions must be positive')
    code, byte_order, offset = (int(_required(h, k)) for k in
                                ('data type', 'byte order', 'header offset'))
    if code not in ENVI_TYPES or byte_order not in (0, 1) or offset < 0:
        raise ValueError('unsupported data type, byte order or header offset')
    if any(k in h for k in ('data gain values', 'data offset values',
                             'data reflectance gain values', 'data reflectance offset values')):
        raise ValueError('gain/offset calibration is not supported; do not ignore it')
    scale = float(_required(h, 'reflectance scale factor'))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError('reflectance scale factor must be finite and positive')
    unit = _required(h, 'wavelength units')
    w = _micrometers(_vector(h, 'wavelength', bands), unit)
    fwhm = _micrometers(_vector(h, 'fwhm', bands), unit)
    bbl = _vector(h, 'bbl', bands)
    if (np.any(w <= 0) or np.any(fwhm <= 0) or not np.isin(bbl, (0, 1)).all()
            or not np.any(bbl)):
        raise ValueError('invalid wavelength, bandpass or bad-band list')
    ignore = float(h['data ignore value']) if 'data ignore value' in h else None
    if ignore is not None and not np.isfinite(ignore):
        raise ValueError('nonfinite ignore value; NaN is already masked')
    dtype = np.dtype(ENVI_TYPES[code]).newbyteorder('<' if byte_order == 0 else '>')
    expected = offset + lines * samples * bands * dtype.itemsize
    if raster_path.stat().st_size != expected:
        raise ValueError(f'raster byte count mismatch: expected {expected}')
    interleave = _required(h, 'interleave').lower()
    layouts = {'bip': ((lines, samples, bands), (0, 1, 2)),
               'bil': ((lines, bands, samples), (0, 2, 1)),
               'bsq': ((bands, lines, samples), (1, 2, 0))}
    if interleave not in layouts:
        raise ValueError('unsupported interleave')
    shape, axes = layouts[interleave]
    raw = np.memmap(raster_path, dtype=dtype, mode='r', offset=offset,
                    shape=shape).transpose(axes)
    mask = bbl.astype(bool)
    for a in (w, fwhm, mask):
        a.setflags(write=False)
    return AvirisReflectance(acquisition_id, source_url, metadata_source, w, fwhm,
                             mask, scale, ignore, raw, file_sha256(header_path),
                             file_sha256(raster_path))


@dataclass(frozen=True)
class UsgsSpectrum:
    sample_id: str
    variant: str
    titles: tuple[str, str, str]
    wavelengths_um: np.ndarray
    fwhm_um: np.ndarray
    reflectance: np.ndarray
    valid: np.ndarray
    sha256: tuple[str, str, str]  # reflectance, wavelength, FWHM files


def _usgs_vector(path):
    """Read one title line and a single numeric channel value per nonblank line."""
    lines = Path(path).read_text(encoding='utf-8-sig').splitlines()
    if len(lines) < 2 or not lines[0].strip():
        raise ValueError('expected USGS ASCII title and channel values')
    try:
        float(lines[0])
    except ValueError:
        pass
    else:
        raise ValueError('USGS ASCII title missing')
    values = np.array([float(line) for line in lines[1:] if line.strip()])
    if not values.size:
        raise ValueError('no spectral channel values')
    return lines[0].strip(), values


def load_usgs_v7(spectrum_path, wavelength_path, fwhm_path, *, sample_id,
                 variant, wavelength_unit):
    """Read separate USGS v7 reflectance, wavelength and bandpass ASCII records.

    Caller selects the verified specimen and the three files from one variant
    (e.g. s07_AV97). Filename prefixes and equal lengths are necessary, not
    sufficient, provenance checks; do not mix records from different instruments.
    Wavelength and FWHM must share the explicitly documented unit.
    """
    sample_id = _evidence(sample_id, 'sample_id')
    variant = _evidence(variant, 'variant')
    paths = tuple(map(Path, (spectrum_path, wavelength_path, fwhm_path)))
    if len(set(p.resolve() for p in paths)) != 3:
        raise ValueError('three distinct records required')
    if any(not p.name.startswith(variant + '_') for p in paths):
        raise ValueError('USGS record variant mismatch')
    (rt, r), (wt, w), (ft, fwhm) = map(_usgs_vector, paths)
    if not (r.shape == w.shape == fwhm.shape):
        raise ValueError('USGS record length mismatch')
    w, fwhm = (_micrometers(a, wavelength_unit) for a in (w, fwhm))
    if (not np.isfinite(w).all() or not np.isfinite(fwhm).all()
            or np.any(w <= 0) or np.any(fwhm <= 0)):
        raise ValueError('invalid USGS wavelength or bandpass metadata')
    valid = np.isfinite(r) & ~np.isclose(r, USGS_DELETED, rtol=1e-6, atol=0) & (r >= 0)
    r[~valid] = np.nan
    for a in (r, w, fwhm, valid):
        a.setflags(write=False)
    return UsgsSpectrum(sample_id, variant, (rt, wt, ft), w, fwhm, r, valid,
                        tuple(file_sha256(p) for p in paths))


def matched_reference(scene, spectrum, *, tolerance_um):
    """Require band-by-band centers AND FWHM match; never silently resample."""
    if not np.isfinite(tolerance_um) or tolerance_um < 0:
        raise ValueError('provide a nonnegative documented grid tolerance')
    if (scene.wavelengths_um.shape != spectrum.wavelengths_um.shape
            or not np.allclose(scene.wavelengths_um, spectrum.wavelengths_um,
                               rtol=0, atol=tolerance_um)
            or not np.allclose(scene.fwhm_um, spectrum.fwhm_um,
                               rtol=0, atol=tolerance_um)):
        raise ValueError('spectral grid/response mismatch; validated resampling needed')
    valid = scene.band_valid & spectrum.valid
    return np.where(valid, spectrum.reflectance, np.nan), valid
