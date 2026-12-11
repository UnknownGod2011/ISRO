"""Independent NumPy golden vectors for the development-only FP32 tile graph."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from science import fp32_interface as fi
from science import projection_reuse as pr

VERSION = 'fp32-golden-v2'
SCENE_HW = (65, 614)
# Full adjacent pair with a true left edge, 6-column right tail, bottom 1x6, both narrow.
PAIRS = ((0, 0, 32, 32, 32), (32, 576, 32, 32, 6), (64, 576, 1, 32, 6),
         (10, 18, 3, 2, 3))
SINGLE = (64, 613, 1, 1)


def scene_fixture():
    y, x, band = np.ogrid[:SCENE_HW[0], :SCENE_HW[1], :fi.BANDS]
    scene = (.23 + .002*y + .0002*x + .0007*band + .008*((x+5*y+3*band) % 11)).astype('f4')
    mask = np.ones(scene.shape, dtype=bool)
    mask[..., 71] = False
    mask[40:45, 605:610] = False
    mask[63:, -2:, 103:110] = False
    # Negative zero is a finite placeholder whose bit pattern the bypass must preserve.
    scene[~mask] = -.375
    scene[64, 613, 103] = -0.0
    return scene, mask


def extract(scene, origin, core):
    """Independent global-coordinate edge replication in HWC."""
    y, x = origin
    h, w = core
    rows = [min(scene.shape[0] - 1, max(0, i)) for i in range(y-3, y+h+3)]
    cols = [min(scene.shape[1] - 1, max(0, i)) for i in range(x-3, x+w+3)]
    return scene[np.ix_(rows, cols)]


def spectral(samples, mask, weights):
    out = np.zeros_like(samples)
    radius = len(weights) // 2
    for band in range(samples.shape[-1]):
        for tap, weight in enumerate(weights):
            other = band + tap - radius
            if 0 <= other < samples.shape[-1]:
                allowed = np.all(mask[..., min(band, other):max(band, other)+1], axis=-1)
                out[..., band] += np.where(allowed, samples[..., other] * weight, 0.)
    return out


def pointwise(x, weights, bias):
    return x @ weights[:, :, 0, 0].T + bias


def depthwise(x, weights, bias):
    k = weights.shape[-1]
    h, w = (d - k + 1 for d in x.shape[:2])
    result = np.broadcast_to(bias, (h, w, len(bias))).copy()
    for y in range(k):
        for col in range(k):
            result += x[y:y+h, col:col+w] * weights[:, 0, y, col]
    return result


def oracle(tile, valid, parameters):
    """HWC implementation with float64 arithmetic and row-major attention neighbors."""
    x = tile.astype('f8')
    p = {name: value.astype('f8') for name, value in parameters.items()}
    pixel = np.any(valid, axis=-1)

    def conv(name, values, operation=pointwise):
        return operation(values, p[name + '.weight'], p[name + '.bias'])

    row = {}
    for branch in ('fine', 'coarse'):
        taps = spectral(x, valid, p['spectral_' + branch + '.weight'])
        full = conv('project_' + branch, taps)
        active = np.where(pixel[..., None], np.maximum(full, 0), 0)
        row[branch + '_full_projection'] = full
        row[branch + '_projection'] = active[3:-3, 3:-3]
        row[branch + '_spatial'] = np.maximum(conv('spatial_' + branch, active, depthwise), 0)

    fine = np.where(pixel[3:-3, 3:-3, None], row['fine_spatial'][2:-2, 2:-2], 0)
    coarse_mask = pixel[2:-2, 2:-2]
    coarse = np.where(coarse_mask[..., None], row['coarse_spatial'], 0)
    q, k, v = conv('q', fine), conv('k', coarse), conv('v', coarse)
    h, w = q.shape[:2]
    offsets = [(y, x) for y in range(3) for x in range(3)]
    neighbor = np.stack([coarse_mask[y:y+h, c:c+w] for y, c in offsets], axis=-1)
    scores = np.stack([(q * k[y:y+h, c:c+w]).sum(axis=-1)
                       for y, c in offsets], axis=-1) / np.sqrt(q.shape[-1])
    any_neighbor = neighbor.any(axis=-1)
    masked_max = np.where(neighbor, scores, -np.inf).max(axis=-1)
    safe_max = np.where(any_neighbor, masked_max, 0.)
    exp = np.exp(np.where(neighbor, scores - safe_max[..., None], -np.inf))
    denominator = exp.sum(axis=-1, keepdims=True)
    probabilities = np.divide(exp, denominator, out=np.zeros_like(exp), where=denominator != 0)
    mixed = np.zeros_like(q)
    for index, (y, c) in enumerate(offsets):
        mixed += probabilities[..., index, None] * v[y:y+h, c:c+w]
    fusion = fine + np.where(any_neighbor[..., None], conv('attention_out', mixed), 0)
    core = tile[3:-3, 3:-3]
    core_mask = valid[3:-3, 3:-3]
    correction = np.where(core_mask, conv('decoder', fusion), 0).astype('<f4')
    row.update(q=q, k=k, v=v, neighbor_mask=neighbor, scores=scores,
               probabilities=probabilities, mixed=mixed, fusion=fusion, correction=correction,
               restored=np.where(core_mask, core + correction, core))
    return {name: np.ascontiguousarray(a, dtype='u1' if a.dtype == bool else '<f4')
            for name, a in row.items()}


def model_input(tile):
    return tuple(torch.from_numpy(np.ascontiguousarray(a.transpose(2, 0, 1)[None])) for a in tile)


def observe(model, inputs):
    """Capture matching tensors at the real PyTorch operator boundaries."""
    traced = {}

    def hook(name):
        def capture(_, __, out):
            traced[name] = fi.bip(out.relu() if name.endswith('_spatial') else out)
        return capture

    def mixed(_, inputs):
        traced['mixed'] = fi.bip(inputs[0])

    modules = {'q': model.q, 'k': model.k, 'v': model.v,
               'fine_full_projection': model.project_fine, 'coarse_full_projection': model.project_coarse,
               'fine_spatial': model.spatial_fine, 'coarse_spatial': model.spatial_coarse}
    handles = [module.register_forward_hook(hook(name)) for name, module in modules.items()]
    handles.append(model.attention_out.register_forward_pre_hook(mixed))
    try:
        traced.update({name: fi.bip(a) for name, a in fi.trace(model, *inputs).items()})
    finally:
        for handle in handles:
            handle.remove()
    return traced


def compare(expected, observed, label):
    errors = {}
    for name, a in observed.items():
        b = expected[name]
        if a.shape != b.shape:
            raise ValueError(f'{label}.{name} shape {a.shape} expected {b.shape}')
        different = ~np.isclose(a, b, rtol=fi.RTOL, atol=fi.ATOL)
        if different.any():
            i = tuple(int(n) for n in np.argwhere(different)[0])
            raise ValueError(f'{label}.{name} HWC {i}: {a[i]} expected {b[i]}')
        errors[name] = float(np.max(np.abs(a-b)))
    return errors



def verify_bypass(observed, core, core_mask, label):
    if (observed['restored'][~core_mask].tobytes() != core[~core_mask].tobytes()
            or np.count_nonzero(observed['correction'][~core_mask])):
        raise ValueError(f'{label} invalid bypass differs')

def build_fixture():
    fi.check_model_source()
    scene, mask = scene_fixture()
    scene_bchw = model_input((scene, mask))
    model = fi.fixture_model()
    parameters = {name: np.ascontiguousarray(a.numpy(), dtype='<f4')
                  for name, a in model.state_dict().items()}
    arrays = {'weight.' + name: a for name, a in parameters.items()}
    tiles = []
    cases = [[(y, x, h, left), (y, x+left, h, right)] for y, x, h, left, right in PAIRS]
    cases.append([SINGLE])
    for case, descriptors in enumerate(cases):
        reference_tiles = (pr.scene_pair_at(*scene_bchw, *descriptors) if len(descriptors) == 2
                           else [fi.extract(*scene_bchw, SINGLE[:2], SINGLE[2:])])
        expected_rows = []
        for i, (y, x, h, w) in enumerate(descriptors):
            prefix = f'case{case}.tile{i}'
            tile, valid = (extract(a, (y, x), (h, w)) for a in (scene, mask))
            expected = oracle(tile, valid, parameters)
            model_args = model_input((tile, valid))
            for independent, production in zip(model_args, reference_tiles[i]):
                if fi.bip(independent).tobytes() != fi.bip(production).tobytes():
                    raise ValueError(f'{prefix} source samples or mask differ')
            observed = observe(model, model_args)
            errors = compare(expected, observed, prefix)
            core, core_mask = tile[3:-3, 3:-3], valid[3:-3, 3:-3]
            verify_bypass(observed, core, core_mask, prefix)
            arrays[prefix + '.input'] = np.ascontiguousarray(tile, dtype='<f4')
            arrays[prefix + '.input_mask'] = np.ascontiguousarray(valid, dtype='u1')
            arrays[prefix + '.output_mask'] = np.ascontiguousarray(core_mask, dtype='u1')
            for name, a in expected.items():
                arrays[prefix + '.' + name] = a
            tiles.append({
                'id': prefix, 'origin_yx': [y, x], 'core_hw': [h, w], 'input_hw': list(tile.shape[:2]),
                'max_abs_error_vs_oracle': errors,
                'empty_attention_neighborhoods': int((~expected['neighbor_mask'].any(axis=-1)).sum()),
            })
            expected_rows.append((expected, core, core_mask))
        for reuse in ((False, True) if len(reference_tiles) == 2 else ()):
            actual, calls = pr.schedule(reference_tiles, reuse)
            for out, (expected, core, core_mask), entry in zip(actual, expected_rows, tiles[-len(reference_tiles):]):
                row = {name: fi.bip(a) for name, a in out.items()}
                label = 'reuse' if reuse else 'dense'
                entry[label + '_max_abs_error_vs_oracle'] = compare(expected, row, entry['id'])
                tile_index = int(entry['id'][-1])
                entry[label + '_projection_sites'] = sum(calls[name][tile_index]['sites']
                                                         for name in pr.BRANCHES)
                verify_bypass(row, core, core_mask, entry['id'] + '.' + label)
    return {
        'version': VERSION, 'model_source_git_blob': fi.MODEL_BLOB, 'source_interface': fi.VERSION,
        'scope': 'analytic FP32 development fixture, no trained checkpoint',
        'scene_hw': list(SCENE_HW), 'halo': fi.HALO, 'atol': fi.ATOL, 'rtol': fi.RTOL,
        'layout': 'C-order HWC; 3x3 attention neighbors row-major; weight axes are original parameter axes',
        'numpy_version': np.__version__, 'torch_version': str(torch.__version__), 'tiles': tiles,
        'arrays': {name: fi.describe(a) for name, a in arrays.items()},
    }, arrays


def verify_bundle(output_dir):
    manifest = json.loads((output_dir / 'manifest.json').read_text(encoding='utf-8'))
    path = output_dir / 'fixture.npz'
    if manifest['version'] != VERSION or hashlib.sha256(path.read_bytes()).hexdigest() != manifest['npz_sha256']:
        raise ValueError('unexpected fixture version or NPZ SHA-256')
    with np.load(path, allow_pickle=False) as archive:
        if set(archive.files) != manifest['arrays'].keys():
            raise ValueError('array inventory differs')
        for name in archive.files:
            if fi.describe(archive[name]) != manifest['arrays'][name]:
                raise ValueError(f'array receipt differs: {name}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--verify', action='store_true', help='verify previously generated bundle')
    args = parser.parse_args()
    if args.verify:
        verify_bundle(args.output_dir)
        return
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    manifest, arrays = build_fixture()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    path = args.output_dir / 'fixture.npz'
    np.savez_compressed(path, **arrays)
    manifest['npz_sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
    (args.output_dir / 'manifest.json').write_text(json.dumps(manifest, indent=2, allow_nan=False)
                                                  + '\n', encoding='utf-8')
    verify_bundle(args.output_dir)


if __name__ == '__main__':
    main()
