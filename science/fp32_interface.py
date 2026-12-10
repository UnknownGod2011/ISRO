"""Versioned FP32 interface fixture, not a trained checkpoint or integer contract."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from science import fp32_model
from science.fp32_model import SignedResidualFP32

VERSION = 'fp32-dev-v1'
MODEL_BLOB = 'dd190fd5f80343a101c93a45c03c16668c7238a9'
BANDS, HEIGHT, WIDTH, HALO = 224, 32, 53, 3
ATOL, RTOL = 1e-6, 1e-6


def fixture_scene():
    """Invented coordinate-coded values, including seam impulses and mask gaps."""
    c, y, x = np.ogrid[:BANDS, :HEIGHT, :WIDTH]
    scene = (.25 + .001*c + .002*y + .003*x + .007*((c+2*y+3*x)%7)).astype(np.float32)
    scene[:, 15, 31] += .17
    scene[:, 16, 32] -= .12
    mask = np.ones_like(scene, dtype=bool)
    mask[70:73] = False
    mask[100:112, 8:13, 30:35] = False
    mask[:, 22:29, 42:49] = False
    # Deliberately nonzero finite placeholders: outputs must copy invalid slots.
    scene[~mask] = -.125
    return torch.from_numpy(scene[None]), torch.from_numpy(mask[None])


def fixture_model():
    """Analytically specified nontrained weights; no RNG or training-group access."""
    model = SignedResidualFP32().cpu().eval()
    with torch.no_grad():
        for i, (name, p) in enumerate(model.named_parameters()):
            k = torch.arange(p.numel(), dtype=torch.int64).reshape(p.shape)
            if name.startswith('spectral_'):
                v = (1 + k).float() / (p.numel()*(p.numel()+1)/2)
            elif name == 'decoder.weight':
                v = ((k % 11)-5).float() * .001
            elif name == 'decoder.bias':
                v = ((k % 7)-3).float() * .01
            elif name.endswith('bias'):
                v = (1+(k+i)%5).float() * .002
            else:
                v = (1+(k+i)%13).float() * (.0002 if name.startswith('project_') else .003)
            p.copy_(v)
    return model.requires_grad_(False)


def extract(scene, mask, origin, core):
    """Clip indices only at true scene edges; replicate samples AND masks there."""
    if (scene.ndim != 4 or scene.shape[:2] != (1, BANDS) or scene.dtype != torch.float32
            or mask.shape != scene.shape or mask.dtype != torch.bool or not torch.isfinite(scene).all()):
        raise ValueError('expected finite 1x224xHxW FP32 scene and full boolean mask')
    y, x = origin
    h, w = core
    H, W = scene.shape[-2:]
    if not (0 <= y < H and 0 <= x < W and 0 < h <= H-y and 0 < w <= W-x):
        raise ValueError('core outside scene')
    iy = torch.arange(y-HALO, y+h+HALO, device=scene.device).clamp(0, H-1)
    ix = torch.arange(x-HALO, x+w+HALO, device=scene.device).clamp(0, W-1)
    return tuple(a.index_select(2, iy).index_select(3, ix).contiguous() for a in (scene, mask))


def trace(model, x, mask):
    """Capture core-aligned post-ReLU/mask projections and pre-decoder fusion."""
    captured = {}
    pixel = mask.any(dim=1, keepdim=True)
    def projection(name):
        def hook(_, __, out):
            captured[name] = (out.relu()*pixel)[:, :, HALO:-HALO, HALO:-HALO].clone()
        return hook
    def fusion(_, inputs):
        captured['fusion'] = inputs[0].clone()
    handles = [model.project_fine.register_forward_hook(projection('fine_projection')),
               model.project_coarse.register_forward_hook(projection('coarse_projection')),
               model.decoder.register_forward_pre_hook(fusion)]
    try:
        with torch.inference_mode():
            restored, correction = model(x, mask, return_correction=True)
    finally:
        for handle in handles:
            handle.remove()
    return {**captured, 'restored': restored, 'correction': correction}


def bip(tensor):
    """Single-image B,C,H,W -> contiguous H,W,C, LE f32 or uint8 mask."""
    if tensor.ndim != 4 or tensor.shape[0] != 1 or tensor.dtype not in (torch.float32, torch.bool):
        raise ValueError('expected batch-one FP32 or boolean tensor')
    a = tensor.detach().cpu()[0].permute(1, 2, 0).numpy()
    return np.ascontiguousarray(a, dtype='u1' if tensor.dtype == torch.bool else '<f4')


def describe(array):
    return {'shape': list(array.shape), 'dtype': array.dtype.str,
            'sha256_c_order_bytes': hashlib.sha256(array.tobytes(order='C')).hexdigest()}


def check_model_source():
    """Fail closed if this version is used with different model source bytes."""
    source = Path(fp32_model.__file__).read_bytes()
    git_blob = hashlib.sha1(f'blob {len(source)}\0'.encode('ascii') + source).hexdigest()
    if git_blob != MODEL_BLOB:
        raise ValueError('model source changed; review and version the interface')


def build_fixture():
    check_model_source()
    scene, mask = fixture_scene()
    model = fixture_model()
    padded, padded_mask = extract(scene, mask, (0, 0), (HEIGHT, WIDTH))
    reference = trace(model, padded, padded_mask)
    arrays = {'scene': bip(scene), 'scene_mask': bip(mask)}
    for name, p in model.state_dict().items():
        arrays['weight.'+name] = np.ascontiguousarray(p.numpy(), dtype='<f4')
    descriptors = []
    for i, (y, x, h, w) in enumerate(((0, 0, 32, 32), (0, 32, 32, 21))):
        inp, valid = extract(scene, mask, (y, x), (h, w))
        observed = trace(model, inp, valid)
        prefix = f'tile{i}.'
        arrays[prefix+'input'] = bip(inp)
        arrays[prefix+'input_mask'] = bip(valid)
        core = scene[:, :, y:y+h, x:x+w]
        core_mask = mask[:, :, y:y+h, x:x+w]
        arrays[prefix+'output_mask'] = bip(core_mask)
        errors = {}
        for name, value in observed.items():
            expected = reference[name][:, :, y:y+h, x:x+w]
            torch.testing.assert_close(value, expected, atol=ATOL, rtol=RTOL)
            arrays[prefix+'expected_'+name] = bip(expected)
            errors[name] = float((value-expected).abs().max())
        torch.testing.assert_close(observed['restored'], core+observed['correction'], atol=0, rtol=0)
        if not torch.equal(observed['restored'][~core_mask], core[~core_mask]) or torch.count_nonzero(observed['correction'][~core_mask]):
            raise RuntimeError('invalid band bypass failed')
        descriptors.append({'id': i, 'origin_yx': [y, x], 'core_hw': [h, w],
            'input_hw': [h+2*HALO, w+2*HALO], 'halo_tblr': [HALO]*4,
            'scene_edge_padding_tblr': [max(0, HALO-y), max(0, y+h+HALO-HEIGHT),
                                        max(0, HALO-x), max(0, x+w+HALO-WIDTH)],
            'input_words': int(inp.numel()), 'output_words': int(core.numel()),
            'max_abs_error_vs_full': errors})
    manifest = {'interface_version': VERSION, 'model_source_git_blob': MODEL_BLOB,
                'evidence': 'fabricated nontrained FP32 development fixture only',
                'int8_status': 'HOLD', 'reserved_holdout_accessed': False,
                'scene_hw': [HEIGHT, WIDTH], 'bands': BANDS, 'band_order': 'index 0..223; no physical calibration',
                'tensor_layout': 'BCHW', 'transport_array_layout': 'HWC/BIP C-order',
                'weight_layout': 'native PyTorch parameter shape/order',
                'boundary_policy': 'development-v1 replicate scene edge sample and mask; no internal padding',
                'atol': ATOL, 'rtol': RTOL, 'torch_version': str(torch.__version__),
                'numpy_version': np.__version__, 'tiles': descriptors,
                'arrays': {name: describe(a) for name, a in arrays.items()}}
    return manifest, arrays


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output-dir', type=Path, required=True)
    args = p.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    manifest, arrays = build_fixture()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    np.savez(args.output_dir/'fixture.npz', **arrays)
    (args.output_dir/'manifest.json').write_text(json.dumps(manifest, indent=2, allow_nan=False)+'\n', encoding='utf-8')


if __name__ == '__main__':
    main()
