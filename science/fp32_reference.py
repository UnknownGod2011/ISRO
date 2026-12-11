"""Immutable historical smoke-test state, not a science-approved checkpoint.

Evaluation verifies the exact historical bytes without relying on portable
bitwise retraining. Regeneration is a separate strict producer check.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

from science import fp32_smoke as smoke

STATE_SHA256 = 'd27a55a868bb0ce6638d3f8c9deee1ec37da3094cf15a4eca2cf590e3a6f27f3'
INITIAL_SHA256 = '2613a589c3f947719a7cf8a084e0819b11d58c529950769cf4b6f3590b5d7bf1'
RAW_SHA256 = '5aea5b8c8925dee1b710f900be4c53645b1ae3c43f7a51d11009283817e20438'
RAW_BYTES = 48576
REFERENCE = Path(__file__).with_name('fixtures') / 'fp32-smoke-v1.f32le'


def load(path=REFERENCE):
    """Read fixed-order little-endian float32 bytes; never regenerate on failure."""
    if sys.byteorder != 'little':
        raise RuntimeError('historical state digest requires little-endian CPU')
    raw = Path(path).read_bytes()
    if len(raw) != RAW_BYTES or hashlib.sha256(raw).hexdigest() != RAW_SHA256:
        raise RuntimeError('historical reference payload hash/size mismatch')
    # Construct on CPU without changing the caller's RNG stream.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        model = smoke.SignedResidualFP32().cpu()
    if smoke.state_digest(model) != INITIAL_SHA256:
        raise RuntimeError('historical initialization hash mismatch')
    state, offset = {}, 0
    for name, template in model.state_dict().items():
        if template.dtype != torch.float32:
            raise RuntimeError('historical reference requires FP32 parameters')
        size = template.numel() * 4
        if offset + size > len(raw):
            raise RuntimeError('historical reference tensor layout exceeds payload')
        a = np.frombuffer(raw, dtype='<f4', count=template.numel(), offset=offset).copy()
        if not np.isfinite(a).all():
            raise RuntimeError('nonfinite historical reference tensor')
        state[name] = torch.from_numpy(a.reshape(tuple(template.shape)))
        offset += size
    if offset != len(raw):
        raise RuntimeError('historical reference tensor layout leaves trailing bytes')
    model.load_state_dict(state, strict=True)
    actual = smoke.state_digest(model)
    if actual != STATE_SHA256:
        raise RuntimeError('historical reference state digest mismatch')
    return model.eval().requires_grad_(False), {
        'source': 'immutable synthetic smoke reference v1',
        'initial_state_sha256': INITIAL_SHA256, 'final_state_sha256': actual}


def verify_regeneration():
    """Exact original training check; never accept a different state digest."""
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    model, report = smoke.fit(42)
    actual = smoke.state_digest(model)
    if (report['initial_state_sha256'] != INITIAL_SHA256
            or report['final_state_sha256'] != STATE_SHA256 or actual != STATE_SHA256):
        raise RuntimeError(f'original FP32 checkpoint regeneration mismatch: {actual}')
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--regenerate', action='store_true', help='also require exact producer retraining')
    args = p.parse_args()
    _, receipt = load()
    print(json.dumps(receipt, sort_keys=True), flush=True)
    if args.regenerate:
        print(json.dumps(verify_regeneration(), sort_keys=True), flush=True)


if __name__ == '__main__':
    main()
