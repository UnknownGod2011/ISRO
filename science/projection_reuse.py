"""Development-only left-tile FP32 projection reuse for fp32-dev-v1.

Only the two 224->16 pointwise branch projections are cached. Spectral
filtering and the rest of the original model execute on both complete tiles.
No learned checkpoint, training, quantization, or dataset is accessed.
"""
import argparse
import json
from pathlib import Path

import torch
from torch import nn

from science import fp32_interface as fi

OVERLAP = 2 * fi.HALO
BRANCHES = ('project_fine', 'project_coarse')
STAGES = ('fine_full_projection', 'coarse_full_projection', 'fine_projection',
          'coarse_projection', 'fusion', 'correction', 'restored')


class ProjectionProbe(nn.Module):
    """Instrument actual Conv2d inputs and optionally reuse the left suffix.

    Cache the pre-ReLU projection (including bias) and check its spectral
    input overlap before reuse. The original graph applies ReLU/mask later.
    One instance serves exactly one left/right pair with immutable weights.
    """
    def __init__(self, projection, reuse):
        super().__init__()
        self.projection = projection
        self.reuse = reuse
        self.calls = []
        self.spectral_suffix = self.projected_suffix = self.last = None
        self.tiles = 0

    def _compute(self, x):
        if x.shape[-1] == 0:
            raise ValueError('empty projection input')
        out = self.projection(x)
        self.calls.append({'shape_bchw': list(x.shape),
                           'sites': x.shape[0]*x.shape[2]*x.shape[3]})
        return out

    def forward(self, x):
        if self.tiles >= 2:
            raise ValueError('probe is scoped to one left/right tile pair')
        if self.reuse and self.tiles == 1:
            if (x.shape[-1] <= OVERLAP or self.spectral_suffix is None
                    or not torch.equal(x[..., :OVERLAP], self.spectral_suffix)):
                raise ValueError('spectral projection overlap differs; no reuse')
            out = torch.cat((self.projected_suffix, self._compute(x[..., OVERLAP:])), dim=-1)
        else:
            out = self._compute(x)
            if self.reuse:
                self.spectral_suffix = x[..., -OVERLAP:].clone()
                self.projected_suffix = out[..., -OVERLAP:].clone()
        self.tiles += 1
        self.last = out
        return out


def scene_pair(extra_invalid=False):
    scene, mask = fi.fixture_scene()
    if extra_invalid:
        # Cross the seam with an entirely invalid region and a partial band gap.
        # This includes all-invalid attention neighborhoods on both sides.
        mask[:, :, 11:21, 27:37] = False
        mask[:, 140:146, 4:8, 29:35] = False
        scene[~mask] = -.375  # preserve nonzero invalid placeholders on bypass
    return [fi.extract(scene, mask, (0, x), (fi.HEIGHT, w))
            for x, w in ((0, 32), (32, fi.WIDTH-32))]


def check_overlap(pair):
    if len(pair) != 2:
        raise ValueError('exactly two adjacent tiles required')
    (a, am), (b, bm) = pair
    # Runtime clipped cores are positive and at most 32x32. Both tiles
    # share a row extent; callers supply adjacent cores and true-edge halos.
    for x, mask in pair:
        if (x.ndim != 4 or x.shape[:2] != (1, fi.BANDS)
                or not all(OVERLAP < n <= 32 + OVERLAP for n in x.shape[-2:])
                or x.dtype != torch.float32 or x.device.type != 'cpu'
                or mask.shape != x.shape or mask.dtype != torch.bool
                or mask.device != x.device or not torch.isfinite(x).all()):
            raise ValueError('fp32-dev-v1 tile/mask shape or input differs')
    if a.shape[-2] != b.shape[-2]:
        raise ValueError('adjacent tiles must have equal padded heights')
    if not torch.equal(am[..., -OVERLAP:], bm[..., :OVERLAP]):
        raise ValueError('mask overlap differs; no reuse')
    if not torch.equal(a[..., -OVERLAP:], b[..., :OVERLAP]):
        raise ValueError('sample overlap differs; no reuse')



def scene_pair_at(scene, mask, left, right):
    """Extract a left/right pair from one scene using explicit (y, x, h, w)."""
    y, x, h, w = left
    ry, rx, rh, rw = right
    if (y != ry or h != rh or x + w != rx
            or not all(1 <= size <= 32 for size in (h, w, rw))):
        raise ValueError('left/right tile cores must be horizontally adjacent on one row')
    return [fi.extract(scene, mask, (ty, tx), (th, tw))
            for ty, tx, th, tw in (left, right)]

def schedule(pair, reuse):
    """Execute original forward with instrumented branch projections only."""
    check_overlap(pair)
    model = fi.fixture_model()
    probes = {name: ProjectionProbe(getattr(model, name), reuse) for name in BRANCHES}
    for name, probe in probes.items():
        setattr(model, name, probe)
    outputs = []
    for x, mask in pair:
        with torch.inference_mode():
            row = fi.trace(model, x, mask)
            row['fine_full_projection'] = probes['project_fine'].last.clone()
            row['coarse_full_projection'] = probes['project_coarse'].last.clone()
        core, valid = x[:, :, fi.HALO:-fi.HALO, fi.HALO:-fi.HALO], mask[:, :, fi.HALO:-fi.HALO, fi.HALO:-fi.HALO]
        if (not torch.equal(row['restored'][~valid], core[~valid])
                or torch.count_nonzero(row['correction'][~valid])):
            raise RuntimeError('invalid slot bypass differs')
        outputs.append(row)
    return outputs, {name: probe.calls for name, probe in probes.items()}


def compare(dense, reused):
    """Report first failing tile/stage/BCHW index in fixed diagnostic order."""
    errors, first = [], None
    if len(dense) != 2 or len(reused) != 2:
        raise ValueError('two output tiles required')
    for i, (a, b) in enumerate(zip(dense, reused)):
        row = {}
        for stage in STAGES:
            expected, actual = a[stage], b[stage]
            if actual.shape != expected.shape:
                row[stage] = None
                if first is None:
                    first = {'tile': i, 'stage': stage, 'reason': 'shape mismatch',
                             'dense_shape': list(expected.shape), 'reuse_shape': list(actual.shape)}
                continue
            finite = torch.isfinite(expected) & torch.isfinite(actual)
            delta = (expected-actual).abs()
            row[stage] = float(delta.max()) if finite.all() else None
            bad = ~finite | ~torch.isclose(actual, expected, atol=fi.ATOL, rtol=fi.RTOL)
            if first is None and bad.any():
                index = tuple(int(v) for v in bad.nonzero()[0])
                e, v = expected[index], actual[index]
                first = {'tile': i, 'stage': stage, 'index_bchw': list(index),
                         'dense': float(e) if torch.isfinite(e) else None,
                         'reuse': float(v) if torch.isfinite(v) else None,
                         'reason': 'outside tolerance' if finite[index] else 'nonfinite'}
        errors.append(row)
    return {'equivalent': first is None, 'first_mismatch': first, 'max_abs_error_by_tile': errors}


def case(extra_invalid=False):
    pair = scene_pair(extra_invalid)
    dense, calls_d = schedule(pair, False)
    reuse, calls_r = schedule(pair, True)
    counts = {}
    for name in BRANCHES:
        d, r = calls_d[name], calls_r[name]
        ds, rs = sum(c['sites'] for c in d), sum(c['sites'] for c in r)
        counts[name] = {'dense_calls': d, 'reuse_calls': r, 'dense_sites': ds,
                        'reuse_sites': rs, 'saved_sites': ds-rs}
    ds, rs = (sum(v[k] for v in counts.values()) for k in ('dense_sites', 'reuse_sites'))
    return {**compare(dense, reuse), 'projection_trace': counts,
            'dense_sites': ds, 'reuse_sites': rs, 'saved_sites': ds-rs,
            'saved_fraction': (ds-rs)/ds,
            'dense_conv_invocations': sum(len(v) for v in calls_d.values()),
            'reuse_conv_invocations': sum(len(v) for v in calls_r.values())}


def run():
    fi.check_model_source()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    return {'interface': fi.VERSION, 'model_source_git_blob': fi.MODEL_BLOB,
            'evidence': 'nontrained synthetic FP32 development only',
            'int8_status': 'HOLD', 'reserved_holdout_accessed': False,
            'atol': fi.ATOL, 'rtol': fi.RTOL, 'torch_version': str(torch.__version__),
            'cases': {'versioned_seam': case(), 'invalid_seam': case(True)}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    report = run()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    if not all(c['equivalent'] for c in report['cases'].values()):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
