"""Paired synthetic comparison of the unchanged FP32 smoke checkpoint."""
import argparse
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
import torch

from science.classical import FPR_CAP, _threshold
from science.depth import continuum_depth
from science import fp32_smoke, fp32_reference

GRID = np.linspace(2.10, 2.30, 224)
PROBES = ((58, 76, 94), (104, 122, 140))
TARGETS = ('A', 'B')
METHODS = ('raw', 'classical', 'fp32')
METRICS = ('mae_pp', 'weak_mae_pp', 'recall', 'weak_recall', 'directional_fpr', 'absent_fpr', 'fpr')
WINDOWS = (5, 9, 13, 17, 21, 25)
NOISES = (0., .004, .012)
CALIBRATION = tuple(range(200, 216))
HOLDOUT = tuple(range(300, 332))
CHECKPOINT = 'd27a55a868bb0ce6638d3f8c9deee1ec37da3094cf15a4eca2cf590e3a6f27f3'


@dataclass(frozen=True)
class Frozen:
    seed: int
    groups: tuple
    window: int
    thresholds: tuple
    scores: tuple


def measure(spectra):
    depths = np.stack([continuum_depth(GRID, spectra, *p) for p in PROBES], axis=-1)
    if not np.isfinite(depths).all():
        raise ValueError('invalid depth; no selective output dropping')
    return depths


def groups_for(role, ids):
    ids = tuple(ids)
    allowed = {'calibration': CALIBRATION, 'holdout': HOLDOUT}[role]
    if (len(ids) < 2 or len(set(ids)) != len(ids) or not set(ids) <= set(allowed)):
        raise ValueError(f'{role} requires at least two distinct IDs from its reserved set')
    return ids


def tiles(seed, group):
    """One invented spatial background, three paired noise cases, 16 patch labels."""
    rng = np.random.default_rng(np.random.SeedSequence([seed, group]))
    cases = [(0., 0.)]*4 + [(d, 0.) for d in (.5, 1., 2., 5., .5, 1.)] + [(0., d) for d in (.5, 1., 2., 5., .5, 1.)]
    cases = np.asarray(cases)[rng.permutation(16)].reshape(4, 4, 2)
    index = np.clip((np.arange(38)-3)//8, 0, 3)
    truth = cases[index[:, None], index[None, :]]
    y, x = np.meshgrid(np.linspace(-1, 1, 38), np.linspace(-1, 1, 38), indexing='ij')
    background = (rng.uniform(.35, .8) + rng.uniform(-.8, .8)*(GRID-2.2)
                  + rng.uniform(-.04, .04)*x[..., None] + rng.uniform(-.04, .04)*y[..., None])
    shapes = np.stack([np.maximum(0., 1-abs(np.arange(224)-p[1])/width)
                       for p, width in zip(PROBES, rng.integers(10, 16, size=2))])
    clean = (background*(1-truth@shapes/100)).astype(np.float32)
    if not np.allclose(measure(clean), truth, atol=2e-5, rtol=0):
        raise RuntimeError('clean injection depth check failed')
    core_truth = truth[3:-3, 3:-3].reshape(-1, 2)
    for noise in NOISES:
        yield (clean + rng.normal(0, noise, clean.shape).astype(np.float32)), core_truth


def classical(spectra, window):
    """Same quadratic Savitzky-Golay family on the new 224-channel grid."""
    if window not in WINDOWS or spectra.ndim != 2 or spectra.shape[1] != 224:
        raise ValueError('invalid window or spectral shape')
    h = window//2
    k = np.arange(-h, h+1, dtype=float)
    coeff = np.linalg.pinv(np.stack([np.ones_like(k), k, k*k], axis=1))[0]
    p = np.pad(spectra.astype(float), ((0, 0), (h, h)), mode='reflect')
    return np.lib.stride_tricks.sliding_window_view(p, window, axis=1) @ coeff


def core(tile):
    return tile[3:-3, 3:-3].reshape(-1, 224)


def calibrate(seed, ids=CALIBRATION):
    """Only reserved calibration IDs can enter window or detector tuning."""
    ids = groups_for('calibration', ids)
    truths, raw, by_window = [], [], {w: [] for w in WINDOWS}
    for group in ids:
        for tile, truth in tiles(seed, group):
            x = core(tile)
            truths.append(truth)
            raw.append(measure(x))
            for w in WINDOWS:
                by_window[w].append(measure(classical(x, w)))
    truth, raw = np.concatenate(truths), np.concatenate(raw)
    positive = truth > 0
    scores = []
    for w, values in by_window.items():
        err = abs(np.concatenate(values)-truth)
        objective = np.mean([err[:, j][m].mean() for j in range(2)
                             for m in (positive[:, j], ~positive[:, j])])
        scores.append((w, float(objective)))
    window = min(scores, key=lambda item: (item[1], item[0]))[0]
    thresholds = tuple(_threshold(raw[:, j], truth, j) for j in range(2))
    return Frozen(seed, ids, window, thresholds, tuple(scores))


def frozen_model():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    model, report = fp32_reference.load()
    if report['final_state_sha256'] != CHECKPOINT or fp32_smoke.state_digest(model) != CHECKPOINT:
        raise RuntimeError('previous FP32 checkpoint hash did not reproduce')
    return model.eval().requires_grad_(False)


def group_stats(truth, depths, thresholds):
    """Return [method,target,metric,(numerator,denominator)] for one background."""
    stats = np.zeros((len(METHODS), 2, len(METRICS), 2), dtype=float)
    for i, method in enumerate(METHODS):
        for j in range(2):
            positive = truth[:, j] > 0
            weak = positive & (truth[:, j] <= 1)
            negative = ~positive
            confuser = negative & (truth[:, 1-j] > 0)
            absent = negative & ~confuser
            error = abs(depths[method][:, j]-truth[:, j])
            detection = depths[method][:, j] >= thresholds[j]
            for k, (v, m) in enumerate(((error, np.ones_like(positive)), (error, weak),
                                        (detection, positive), (detection, weak),
                                        (detection, confuser), (detection, absent), (detection, negative))):
                stats[i, j, k] = (v[m].sum(), m.sum())
    return stats


def summarize(stats, seed=7103, draws=2000):
    """Paired cluster bootstrap: same sampled background indices for all methods."""
    stats = np.asarray(stats, dtype=float)
    if (stats.ndim != 5 or stats.shape[1:] != (3, 2, len(METRICS), 2)
            or len(stats) < 2 or draws < 1 or not np.isfinite(stats).all()
            or np.any(stats[..., 1] <= 0)
            or not np.all(stats[..., 1] == stats[:, :1, ..., 1])):
        raise ValueError('complete paired group statistics required')
    totals = stats.sum(axis=0)
    point = totals[..., 0]/totals[..., 1]
    indices = np.random.default_rng(seed).integers(0, len(stats), size=(draws, len(stats)))
    sampled = stats[indices].sum(axis=1)
    boot = sampled[..., 0]/sampled[..., 1]
    def interval(v):
        return np.quantile(v, [.025, .975]).tolist()
    result = {}
    for j, target in enumerate(TARGETS):
        methods, contrasts = {}, {}
        for i, name in enumerate(METHODS):
            methods[name] = {m: {'value': float(point[i, j, k]), 'ci95': interval(boot[:, i, j, k]),
                                  'numerator': float(totals[i, j, k, 0]), 'n': int(totals[i, j, k, 1])}
                             for k, m in enumerate(METRICS)}
        for a, b in ((1, 0), (2, 0), (2, 1)):
            contrasts[f'{METHODS[a]}_minus_{METHODS[b]}'] = {
                m: {'delta': float(point[a, j, k]-point[b, j, k]),
                    'ci95': interval(boot[:, a, j, k]-boot[:, b, j, k])}
                for k, m in enumerate(METRICS)}
        result[target] = {'methods': methods, 'paired_differences': contrasts}
    return result


def evaluate(model, frozen, ids=HOLDOUT):
    ids = groups_for('holdout', ids)
    if set(ids) & set(frozen.groups) or fp32_smoke.state_digest(model) != CHECKPOINT:
        raise ValueError('holdout overlap or unfrozen checkpoint')
    stats = []
    with torch.inference_mode():
        for group in ids:
            truths, values = [], {m: [] for m in METHODS}
            for tile, truth in tiles(frozen.seed, group):
                x = core(tile)
                tensor = torch.from_numpy(tile.transpose(2, 0, 1).copy())[None]
                y = model(tensor)[0].permute(1, 2, 0).reshape(-1, 224).numpy()
                truths.append(truth)
                for name, spectra in (('raw', x), ('classical', classical(x, frozen.window)), ('fp32', y)):
                    values[name].append(measure(spectra))
            stats.append(group_stats(np.concatenate(truths), {m: np.concatenate(v) for m, v in values.items()}, frozen.thresholds))
    if fp32_smoke.state_digest(model) != CHECKPOINT:
        raise RuntimeError('evaluation changed weights')
    return summarize(stats)


def run(seed=20261210):
    model = frozen_model()
    frozen = calibrate(seed)
    return {'evidence': 'synthetic only; invented A/B dips, not mineral or field observations',
            'seed': seed, 'checkpoint_sha256': CHECKPOINT, 'checkpoint_training_seed': 42,
            'checkpoint_training_steps': fp32_smoke.STEPS, 'calibration_groups': list(frozen.groups),
            'holdout_groups': list(HOLDOUT), 'spectra_per_group': len(NOISES)*1024,
            'noise_std': list(NOISES), 'classical_window': frozen.window,
            'calibration_objective_pp': dict(frozen.scores),
            'shared_raw_calibrated_threshold_pp': dict(zip(TARGETS, frozen.thresholds)),
            'calibration_empirical_fpr_cap': FPR_CAP,
            'bootstrap': {'unit': 'background', 'draws': 2000, 'seed': 7103},
            'holdout': evaluate(model, frozen)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seed', type=int, default=20261210)
    p.add_argument('--output', type=Path)
    args = p.parse_args()
    report = json.dumps(run(args.seed), indent=2, allow_nan=False)+'\n'
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(report, encoding='utf-8')
    else:
        print(report, end='')


if __name__ == '__main__':
    main()
