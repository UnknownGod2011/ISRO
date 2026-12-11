"""Calibration-only Savitzky-Golay benchmark on invented absorption features."""
import argparse
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

from science.depth import continuum_depth, paired_depth_mae
from science.splits import directional_counts

GRID = np.linspace(2.10, 2.30, 81)
PROBES = ((22, 28, 34), (38, 44, 50))
TARGETS = ('A', 'B')
WINDOWS = (5, 7, 9, 11)
DEPTHS = (0.5, 1., 2., 5.)
NOISES = (0., 0.002, 0.005, 0.01)
FPR_CAP = 0.05  # illustrative empirical calibration target, not a field gate


@dataclass(frozen=True)
class Batch:
    role: str
    groups: np.ndarray
    truth: np.ndarray  # exact injected depth, pp, for A and B
    noisy: np.ndarray
    noise: np.ndarray


@dataclass(frozen=True)
class Frozen:
    groups: tuple
    window: int
    thresholds: tuple
    calibration_scores: tuple


def measure(spectra):
    return np.stack([continuum_depth(GRID, spectra, *p) for p in PROBES], axis=-1)


def make_batch(role, group_ids, seed=42):
    """Group-specific random streams; no shared backgrounds across disjoint IDs."""
    ids = tuple(group_ids)
    if not ids or len(set(ids)) != len(ids) or any(i < 0 for i in ids):
        raise ValueError('unique nonnegative group IDs required')
    rows = []
    for group in ids:
        rng = np.random.default_rng(np.random.SeedSequence([seed, group]))
        background = rng.uniform(.35, .8) + rng.uniform(-.8, .8) * (GRID - 2.20)
        widths = rng.integers(4, 6, size=2)
        shapes = np.stack([np.maximum(0., 1 - abs(np.arange(GRID.size) - p[1]) / w)
                           for p, w in zip(PROBES, widths)])
        cases = [(0., 0.)] + [(d, 0.) for d in DEPTHS] + [(0., d) for d in DEPTHS]
        for depths in cases:
            clean = background * (1 - np.asarray(depths) @ shapes / 100)
            if not np.allclose(measure(clean), depths, atol=1e-10, rtol=0):
                raise RuntimeError('injection failed exact-depth check')
            for noise in NOISES:
                rows.append((group, depths, clean + rng.normal(0, noise, GRID.size), noise))
    g, t, x, n = zip(*rows)
    return Batch(role, np.array(g), np.array(t), np.array(x), np.array(n))


def smooth(spectra, window):
    """Quadratic Savitzky-Golay FIR, reflect padding, independent per spectrum."""
    if window not in WINDOWS:
        raise ValueError('window not in predeclared candidate set')
    x = np.asarray(spectra, dtype=float)
    if x.ndim != 2 or x.shape[1] != GRID.size or not np.isfinite(x).all():
        raise ValueError('expected finite spectra on diagnostic grid')
    h = window // 2
    k = np.arange(-h, h + 1, dtype=float)
    coeff = np.linalg.pinv(np.stack([np.ones_like(k), k, k*k], axis=1))[0]
    windows = np.lib.stride_tricks.sliding_window_view(np.pad(x, ((0, 0), (h, h)), mode='reflect'), window, axis=1)
    return windows @ coeff


def _validate(batch, role):
    n = len(batch.groups)
    if (batch.role != role or n == 0 or batch.groups.shape != (n,)
            or not np.issubdtype(batch.groups.dtype, np.integer) or np.any(batch.groups < 0)
            or batch.truth.shape != (n, 2) or batch.noisy.shape != (n, GRID.size)
            or batch.noise.shape != (n,) or not np.isfinite(batch.noisy).all()
            or not np.isfinite(batch.truth).all() or np.any(batch.truth < 0)
            or not np.isin(batch.noise, NOISES).all()):
        raise ValueError(f'invalid {role} batch')
    if len(np.unique(batch.groups)) < 2:
        raise ValueError('at least two background groups required')


def _threshold(scores, truth, target):
    # Lowest threshold (>= decision) satisfying the empirical cap in BOTH
    # negative populations, with exact tie handling. Maximizes raw recall.
    limits = []
    for negative in ((truth == 0).all(axis=1), (truth[:, target] == 0) & (truth[:, 1-target] > 0)):
        v = np.sort(scores[negative])[::-1]
        if not v.size:
            raise ValueError('absent and directional confuser controls required')
        limits.append(float(np.nextafter(v[int(np.floor(FPR_CAP * v.size))], np.inf)))
    return max(limits)


def tune(calibration):
    """No holdout argument. Choose window by calibration depth MAE only."""
    _validate(calibration, 'calibration')
    raw = measure(calibration.noisy)
    if not np.isfinite(raw).all() or not (calibration.truth > 0).any(axis=0).all():
        raise ValueError('valid calibration depths and both positive classes required')
    scores = []
    for window in WINDOWS:
        depths = measure(smooth(calibration.noisy, window))
        if not np.isfinite(depths).all():
            raise ValueError('invalid calibration output; no sample dropping')
        # Equal weight to positive and negative MAE for each target.
        error = np.abs(depths - calibration.truth)
        positive = calibration.truth > 0
        objective = np.mean([error[:, j][mask].mean() for j in range(2)
                             for mask in (positive[:, j], ~positive[:, j])])
        scores.append((window, float(objective)))
    window = min(scores, key=lambda item: (item[1], item[0]))[0]
    thresholds = tuple(_threshold(raw[:, j], calibration.truth, j) for j in range(2))
    return Frozen(tuple(map(int, np.unique(calibration.groups))), window, thresholds, tuple(scores))


def _paired(truth, candidate, raw, groups):
    result = paired_depth_mae(truth, candidate, raw)
    # Resample complete background groups, not individual correlated cases.
    delta = np.abs(candidate-truth) - np.abs(raw-truth)
    ids = np.unique(groups)
    sums = np.array([delta[groups == i].sum() for i in ids])
    counts = np.array([(groups == i).sum() for i in ids])
    draw = np.random.default_rng(7103).integers(0, len(ids), size=(2000, len(ids)))
    boot = sums[draw].sum(axis=1) / counts[draw].sum(axis=1)
    result['paired_delta_ci95_pp'] = np.quantile(boot, [.025, .975]).tolist()
    result['background_groups'] = int(len(ids))
    return result


def evaluate(holdout, frozen):
    _validate(holdout, 'holdout')
    if set(holdout.groups) & set(frozen.groups):
        raise ValueError('calibration/holdout group overlap')
    raw, restored = measure(holdout.noisy), measure(smooth(holdout.noisy, frozen.window))
    if not np.isfinite(raw).all() or not np.isfinite(restored).all():
        raise ValueError('invalid evaluation output; no sample dropping')
    results = {}
    for j, name in enumerate(TARGETS):
        t = holdout.truth[:, j]
        labels = np.where(t > 0, 'present', np.where(holdout.truth[:, 1-j] > 0, 'confuser', 'absent'))
        strata = {'all': np.ones(len(t), dtype=bool), 'positive': t > 0,
                  'weak_positive': (t > 0) & (t <= 1), 'absent_or_confuser': t == 0}
        results[name] = {
            'depth': {key: _paired(t[m], restored[m, j], raw[m, j], holdout.groups[m])
                      for key, m in strata.items() if m.any()},
            'by_noise': {str(n): _paired(t[m], restored[m, j], raw[m, j], holdout.groups[m])
                         for n in NOISES if (m := holdout.noise == n).any()},
            'detection': {key: directional_counts(labels, values[:, j] >= frozen.thresholds[j])
                          for key, values in (('raw', raw), ('classical', restored))},
        }
    return results


def benchmark(calibration, holdout):
    frozen = tune(calibration)
    return {'evidence': 'synthetic diagnostic only; A/B are invented features, not minerals',
            'method': 'quadratic Savitzky-Golay', 'calibration_groups': list(frozen.groups),
            'holdout_groups': sorted(map(int, np.unique(holdout.groups))),
            'calibration_cases': len(calibration.groups), 'holdout_cases': len(holdout.groups),
            'window': frozen.window, 'calibration_objective_pp': dict(frozen.calibration_scores),
            'thresholds_pp': dict(zip(TARGETS, frozen.thresholds)), 'calibration_empirical_fpr_cap': FPR_CAP,
            'holdout': evaluate(holdout, frozen)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--output', type=Path)
    args = p.parse_args()
    report = benchmark(make_batch('calibration', range(32), args.seed),
                       make_batch('holdout', range(32, 96), args.seed))
    report['seed'] = args.seed
    output = json.dumps(report, indent=2, allow_nan=False) + '\n'
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(output, encoding='utf-8')
    else:
        print(output, end='')


if __name__ == '__main__':
    main()
