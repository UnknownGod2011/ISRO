"""Local-only, unlabeled, paired spectral-depth pilot (no truth or detector)."""
import argparse
import hashlib
import json
from pathlib import Path
import re

import numpy as np

from science.depth import continuum_depth
from science.public_data import file_sha256, open_aviris_reflectance, read_envi_header

VERSION = 'unlabeled-pilot-v1'
FLIGHT = 'f970619t01p02_r02_sc03'
NATIVE_SHA = '7070d75c7e7c0622bfba31cd0976fcf4b016a7859e9b5334b474b1121d3d1d05'
EVIDENCE = ('original_header', 'reflectance_readme', 'spectral_calibration', 'validity_documentation')
WINDOW, RANK, MAX_PIXELS = 21, 3, 4096


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False)+'\n', encoding='utf-8')


def text_field(m, key):
    v = m.get(key)
    if not isinstance(v, str) or not v.strip():
        raise ValueError(f'missing {key}')
    return v


def checked(base, record):
    expected = text_field(record, 'sha256')
    if not re.fullmatch('[0-9a-f]{64}', expected):
        raise ValueError('expected lowercase SHA-256')
    path = (base / text_field(record, 'path')).resolve()
    if file_sha256(path) != expected:
        raise ValueError(f'input SHA-256 mismatch: {path.name}')
    return path


def ints(v, n, name):
    if not isinstance(v, list) or len(v) != n or any(type(i) is not int for i in v):
        raise ValueError(f'{name} requires {n} integer entries')
    return v


def sg(x):
    k = np.arange(-(WINDOW//2), WINDOW//2+1, dtype=float)
    c = np.linalg.pinv(np.stack([np.ones_like(k), k, k*k], axis=1))[0]
    padded = np.pad(x, ((0, 0), (WINDOW//2, WINDOW//2)), mode='reflect')
    return np.lib.stride_tricks.sliding_window_view(padded, WINDOW, axis=1) @ c


def pca(x):
    mean = x.mean(axis=0)
    centered = x-mean
    _, basis = np.linalg.eigh(centered.T @ centered)
    u = basis[:, -RANK:]
    return mean + (centered @ u) @ u.T


def stats(v):
    return {'n': int(v.size), 'mean_pp': float(v.mean()), 'median_pp': float(np.median(v)),
            'mean_abs_pp': float(abs(v).mean()), 'quantiles_05_25_75_95_pp': np.quantile(v, [.05, .25, .75, .95]).tolist(),
            'min_pp': float(v.min()), 'max_pp': float(v.max())}


def run(manifest_path, output=None):
    path = Path(manifest_path).resolve()
    m = json.loads(path.read_text(encoding='utf-8'))
    if m.get('version') != VERSION or m.get('role') != 'development-only':
        raise ValueError('development-only versioned manifest required')
    kind = m.get('kind')
    if kind not in ('synthetic_fixture', 'cuprite_1997_scene03'):
        raise ValueError('unknown scene kind')
    for key in ('acquisition_id', 'source_url', 'metadata_source', 'metadata_review', 'reuse_terms'):
        text_field(m, key)
    header, raster = [checked(path.parent, m[key]) for key in ('header', 'raster')]
    records = m.get('evidence', {})
    protected = [path, header, raster]
    if kind == 'cuprite_1997_scene03':
        if m['acquisition_id'] != FLIGHT or m['raster']['sha256'] != NATIVE_SHA:
            raise ValueError('native scene-03 identity/hash required; no mirror substitution')
        if set(records) != set(EVIDENCE):
            raise ValueError('original product header, README, spectral and validity evidence required')
        protected.extend(checked(path.parent, records[k]) for k in EVIDENCE)
    elif records or m['acquisition_id'] != 'invented-envi-fixture':
        raise ValueError('fixture identity required')
    if output is not None and Path(output).resolve() in protected:
        raise ValueError('output would overwrite an input')
    scene = open_aviris_reflectance(header, raster, acquisition_id=m['acquisition_id'],
                                    source_url=m['source_url'], metadata_source=m['metadata_source'])
    if (scene.header_sha256 != m['header']['sha256'] or scene.raster_sha256 != m['raster']['sha256']):
        raise ValueError('input changed during verification')
    H, W, B = scene.raw.shape
    if kind == 'cuprite_1997_scene03':
        h = read_envi_header(header)
        if ((H, W, B) != (512, 614, 224) or h['interleave'].lower() != 'bip'
                or int(h['data type']) != 2 or int(h['byte order']) != 1 or scene.scale_factor != 10000):
            raise ValueError('native scene layout/scale differs from reported product')
    y, x, height, width = ints(m['region_yxhw'], 4, 'region')
    lo, hi = ints(m['bands_half_open'], 2, 'bands')
    if not (0 <= y < H and 0 <= x < W and 0 < height <= H-y and 0 < width <= W-x
            and height*width <= MAX_PIXELS):
        raise ValueError('explicit in-bounds pilot window of at most 4096 pixels required')
    if not (0 <= lo < hi <= B and hi-lo >= WINDOW and scene.band_valid[lo:hi].all()):
        raise ValueError('contiguous globally valid interval with at least 21 bands required')
    wave = scene.wavelengths_um[lo:hi]
    if not np.all(np.diff(wave) > 0):
        raise ValueError('increasing documented wavelengths required')
    probes = m['probes']
    if not isinstance(probes, dict) or not probes:
        raise ValueError('explicit named probe triples required')
    for name, triple in probes.items():
        a, b, c = ints(triple, 3, 'probe')
        if not lo <= a < b < c < hi:
            raise ValueError('probe outside selected interval or unordered')
    values, valid = scene.read(slice(y, y+height), slice(x, x+width))
    n = height*width
    a = values.reshape(n, B)[:, lo:hi]
    mask = valid.reshape(n, B)[:, lo:hi]
    complete = mask.all(axis=1)
    eligible = complete.copy()
    probe_coverage = {}
    for name, triple in probes.items():
        ix = np.array(triple)-lo
        d = continuum_depth(wave, a, *ix, valid=mask)
        usable = np.isfinite(d)
        probe_coverage[name] = {'raw_valid_anchors': int(mask[:, ix].all(axis=1).sum()),
                                'raw_usable_depth': int(usable.sum()),
                                'complete_and_usable': int((complete & usable).sum())}
        eligible &= usable
    raw = a[eligible].copy()
    if len(raw) <= RANK:
        raise ValueError('insufficient shared valid pixels for rank-three PCA')
    methods = {'raw': raw, 'savitzky_golay': sg(raw), 'pca': pca(raw)}
    for k, v in methods.items():
        invalid = ~np.isfinite(v) | (v < 0)
        if invalid.any():
            raise ValueError(f'{k}: {int(invalid.sum())} invalid spectral outputs on fixed population; no selective dropping')
    result = {}
    for name, triple in probes.items():
        depth = {k: continuum_depth(wave, v, *(np.array(triple)-lo)) for k, v in methods.items()}
        for k, d in depth.items():
            if not np.isfinite(d).all():
                raise ValueError(f'{name}/{k}: {int((~np.isfinite(d)).sum())} invalid outputs on fixed population; no selective dropping')
        result[name] = {'indices_zero_based': triple, 'wavelengths_um': scene.wavelengths_um[triple].tolist(),
                        'fwhm_um': scene.fwhm_um[triple].tolist(),
                        'depth_pp': {k: stats(v) for k, v in depth.items()},
                        'paired_shift_pp': {f'{u}_minus_{v}': stats(depth[u]-depth[v]) for u,v in
                            (('savitzky_golay','raw'), ('pca','raw'), ('pca','savitzky_golay'))}}
    return {'version': VERSION, 'kind': kind, 'role': 'development-only', 'acquisition_id': m['acquisition_id'],
            'manifest_sha256': file_sha256(path), 'header_sha256': scene.header_sha256, 'raster_sha256': scene.raster_sha256,
            'evidence_sha256': {k: v['sha256'] for k,v in records.items()}, 'metadata_review': m['metadata_review'],
            'source_url': m['source_url'], 'metadata_source': m['metadata_source'], 'reuse_terms': m['reuse_terms'],
            'scene_shape': [H,W,B], 'region_yxhw': m['region_yxhw'], 'bands_half_open': [lo,hi],
            'scale_factor': scene.scale_factor, 'ignore_value': scene.ignore_value, 'numpy_version': np.__version__,
            'wavelength_step_um_range': [float(np.diff(wave).min()), float(np.diff(wave).max())],
            'settings': {'sg_window': WINDOW, 'sg_order': 2, 'sg_domain': 'band index, reflect padding',
                         'pca_rank': RANK, 'pca_fit': 'same unlabeled eligible window, centered spectral covariance'},
            'coverage': {'pixels': n, 'globally_valid_bands': int(scene.band_valid.sum()), 'total_bands': B,
                         'valid_samples_all_bands': int(valid.sum()), 'total_samples_all_bands': n*B,
                         'valid_samples_selected': int(mask.sum()), 'total_samples_selected': n*(hi-lo),
                         'valid_pixels_per_selected_band': mask.sum(axis=0).tolist(), 'complete_pixels': int(complete.sum()),
                         'excluded_incomplete': int((~complete).sum()), 'excluded_raw_continuum': int((complete & ~eligible).sum()),
                         'common_pixels': int(eligible.sum()), 'common_fraction': float(eligible.mean()),
                         'common_mask_sha256': hashlib.sha256(eligible.astype('u1').tobytes()).hexdigest(),
                         'probe_input_coverage': probe_coverage, 'invalid_outputs': 0},
            'probes': result, 'interpretation': 'descriptive paired depth shifts only; raw is not truth; no labels, detection, accuracy or improvement claim',
            'calibration_limit': 'hashes verify supplied bytes, not semantic metadata correctness or inversion lineage',
            'reserved_holdout_accessed': False, 'int8_status': 'HOLD'}


def fixture(directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    header, raster = directory/'tiny.hdr', directory/'tiny.bip'
    p, b = np.arange(36)[:, None], np.arange(26)[None, :]
    data = (5000 + 11*p + 9*b - (p%5+1)*30*np.maximum(0, 4-abs(b-7))
            - (p%7+1)*21*np.maximum(0, 4-abs(b-17)) + ((p*13+b*7)%19-9)*4).astype('>i2').reshape(6,6,26)
    data[0,0,10] = -9999
    data[0,1,4] = -1
    data[0,2,[3,11]] = 0
    data[1,0,:] = -9999
    raster.write_bytes(data.tobytes())
    vec = lambda a: '{'+','.join(map(str,a))+'}'
    header.write_text('ENVI\nlines = 6\nsamples = 6\nbands = 26\ndata type = 2\nbyte order = 1\nheader offset = 0\ninterleave = bip\nreflectance scale factor = 10000\ndata ignore value = -9999\nwavelength units = nm\nwavelength = '+vec(range(2100,2360,10))+'\nfwhm = '+vec([10]*26)+'\nbbl = '+vec([1]*25+[0])+'\n', encoding='ascii')
    receipt = lambda f: {'path': f.name, 'sha256': file_sha256(f)}
    manifest = directory/'manifest.json'
    write_json(manifest, {'version': VERSION, 'kind': 'synthetic_fixture', 'role': 'development-only',
        'acquisition_id': 'invented-envi-fixture', 'source_url': 'generated locally', 'metadata_source': 'fabricated ENVI header',
        'metadata_review': 'invented values, not flight calibration', 'reuse_terms': 'generated test fixture',
        'header': receipt(header), 'raster': receipt(raster), 'region_yxhw': [0,0,6,6],
        'bands_half_open': [0,25], 'probes': {'probe_a': [3,7,11], 'probe_b': [13,17,21]}})
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument('--manifest', type=Path)
    inputs.add_argument('--fixture-dir', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    try:
        path = args.manifest if args.manifest else fixture(args.fixture_dir)
        report = run(path, args.output)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        write_json(args.output, report)
    except (OSError, ValueError, TypeError, KeyError, np.linalg.LinAlgError) as exc:
        parser.exit(1, f'pilot refused: {exc}\n')


if __name__ == '__main__':
    main()
