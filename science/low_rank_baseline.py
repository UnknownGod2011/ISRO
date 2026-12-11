"""One calibration-selected centered PCA baseline on existing development fixtures.

No learned fit, reserved group generation, new corruption or sensor calibration.
Reuse the original paired generator, signed depth metric and detection statistics.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from science import diversity_ablation as da, feature_loss as fl
from science import paired_benchmark as pb, residual_diagnosis as rd
from science.classical import _threshold

RANKS = (1, 2, 3, 4, 6, 8, 12, 16)
METHODS = ('raw', 'classical', 'low_rank')
METRICS = da.METRICS + ('roc_directional_fpr', 'roc_recall', 'roc_absent_fpr', 'roc_weak_recall')


def decompose(spectra, valid):
    """Unsupervised per-core spectral subspace; no noise/label/clean oracle.

    Existing benchmark samples are all valid. Reject other masks rather than
    silently treating missing values as signal or changing eligible populations.
    """
    x, m = np.asarray(spectra, dtype=np.float64), np.asarray(valid)
    if (x.ndim != 2 or x.shape[1] != len(pb.GRID) or len(x) <= max(RANKS)
            or m.shape != x.shape or m.dtype != bool or not m.all()
            or not np.isfinite(x).all()):
        raise ValueError('finite all-valid core spectra required')
    mean = x.mean(axis=0)
    centered = x - mean
    _, basis = np.linalg.eigh(centered.T @ centered)
    return mean, centered, basis[:, ::-1]


def reconstruct(parts, rank):
    if not isinstance(rank, (int, np.integer)) or isinstance(rank, bool) or rank not in RANKS:
        raise ValueError('rank outside predeclared candidates')
    mean, centered, basis = parts
    u = basis[:, :rank]
    result = mean + (centered @ u) @ u.T
    if not np.isfinite(result).all():
        raise ValueError('nonfinite reconstruction')
    return result


def collect(role, ranks, windows):
    if role not in ('calibration', 'development'):
        raise ValueError('only calibration/development permitted; reserved test sealed')
    if not ranks or len(set(ranks)) != len(ranks) or not set(ranks) <= set(RANKS):
        raise ValueError('invalid rank candidates')
    if not windows or len(set(windows)) != len(windows) or not set(windows) <= set(pb.WINDOWS):
        raise ValueError('invalid classical windows')
    if role == 'development' and (len(ranks) != 1 or len(windows) != 1):
        raise ValueError('development uses only the calibration-selected settings')
    groups = rd.CALIBRATION if role == 'calibration' else rd.DEVELOPMENT
    if set(groups) & set(rd.RESERVED):
        raise ValueError('reserved overlap')
    keys = ['raw'] + [f'classical:{w}' for w in windows] + [f'low_rank:{r}' for r in ranks]
    truths, rows, receipts = [], {k: [] for k in keys}, []
    for group in groups:
        _, truth, noisy = rd.cases(role, group)
        truths.append(np.tile(truth, (len(noisy), 1)))
        one = {k: [] for k in keys}
        for noise, tile in zip(pb.NOISES, noisy, strict=True):
            x = pb.core(tile)
            valid = np.ones(x.shape, dtype=bool)  # unchanged all-valid source fixture
            digest = hashlib.sha256(x.tobytes()).hexdigest()
            parts = decompose(x, valid)
            one['raw'].append(pb.measure(x))
            for w in windows:
                one[f'classical:{w}'].append(pb.measure(pb.classical(x, w)))
            for r in ranks:
                one[f'low_rank:{r}'].append(pb.measure(reconstruct(parts, r)))
            if hashlib.sha256(x.tobytes()).hexdigest() != digest:
                raise RuntimeError('shared input mutated')
            receipts.append({'group': group, 'noise_std': noise, 'core_sha256': digest,
                             'truth_sha256': hashlib.sha256(truth.tobytes()).hexdigest(),
                             'valid_mask_sha256': hashlib.sha256(valid.tobytes()).hexdigest()})
        for key in keys:
            rows[key].append(np.concatenate(one[key]))
    return np.stack(truths), {k: np.stack(v) for k, v in rows.items()}, receipts


def calibrate():
    truth, values, receipts = collect('calibration', RANKS, pb.WINDOWS)
    t = truth.reshape(-1, 2)
    def objective(key):
        e = abs(values[key].reshape(-1, 2)-t)
        return float(np.mean([e[:, j][m].mean() for j in range(2)
                              for m in (t[:, j] > 0, t[:, j] == 0)]))
    scores = {name: {k: objective(f'{name}:{k}') for k in choices}
              for name, choices in (('classical', pb.WINDOWS), ('low_rank', RANKS))}
    window = min(scores['classical'], key=lambda k: (scores['classical'][k], k))
    rank = min(scores['low_rank'], key=lambda k: (scores['low_rank'][k], k))
    keys = dict(zip(METHODS, ('raw', f'classical:{window}', f'low_rank:{rank}')))
    thresholds, achieved = {}, {}
    for name, key in keys.items():
        v = values[key].reshape(-1, 2)
        thresholds[name] = tuple(_threshold(v[:, j], t, j) for j in range(2))
        achieved[name] = np.mean([da.group_stats(truth[g, :1024], values[key][g].reshape(3, 1024, 2), thresholds[name])
                                  for g in range(len(truth))], axis=0).tolist()
    return {'window': window, 'rank': rank, 'objective_pp': scores, 'thresholds_pp': thresholds,
            'calibration_metrics': achieved, 'input_receipts': receipts}


def evaluate(frozen):
    truth, values, receipts = collect('development', (frozen['rank'],), (frozen['window'],))
    n = len(truth)
    keys = dict(zip(METHODS, ('raw', f"classical:{frozen['window']}", f"low_rank:{frozen['rank']}")))
    indices = np.random.default_rng(7103).integers(0, n, size=(fl.DRAWS, n))
    weights = np.stack([np.ones(n, dtype=int)] + [np.bincount(row, minlength=n) for row in indices])
    samples, by_noise = {}, {}
    for name, key in keys.items():
        v = values[key]
        stats = np.stack([da.group_stats(truth[g, :1024], v[g].reshape(3, 1024, 2), frozen['thresholds_pp'][name])
                          for g in range(n)])
        fixed = np.einsum('bg,gjk->bjk', weights, stats)/weights.sum(axis=1)[:, None, None]
        roc = np.stack([fl.matched_roc(v, truth, j, weights) for j in range(2)], axis=1)
        samples[name] = np.concatenate([fixed, roc], axis=-1)
        err = abs(v-truth).reshape(n, 3, 1024, 2)
        by_noise[name] = {str(noise): dict(zip(pb.TARGETS, err[:, i].mean(axis=(0, 1)).tolist()))
                          for i, noise in enumerate(pb.NOISES)}

    def summary(v):
        return {t: {m: {'mean': float(v[0, j, k]), 'ci95': np.quantile(v[1:, j, k], [.025, .975]).tolist()}
                    for k, m in enumerate(METRICS)} for j, t in enumerate(pb.TARGETS)}

    labels = {t: {'all': int(truth[..., j].size), 'positive': int((truth[..., j] > 0).sum()),
                  'weak_positive': int(((truth[..., j] > 0) & (truth[..., j] <= 1)).sum()),
                  'directional_confuser': int(((truth[..., j] == 0) & (truth[..., 1-j] > 0)).sum()),
                  'both_absent': int((truth == 0).all(axis=-1).sum())}
              for j, t in enumerate(pb.TARGETS)}
    return {'methods': {k: summary(v) for k, v in samples.items()},
            'contrasts': {f'{a}_minus_{b}': summary(samples[a]-samples[b])
                          for a, b in (('classical', 'raw'), ('low_rank', 'raw'), ('low_rank', 'classical'))},
            'depth_mae_by_noise_pp': by_noise, 'label_counts_per_target': labels,
            'input_receipts': receipts}


def run():
    rd.check_roles()
    frozen = calibrate()
    return {'evidence': 'synthetic development only; centered PCA, not a published HyDRoS/FastHyDe implementation',
            'int8_status': 'HOLD', 'seed': rd.SEED, 'calibration_groups': rd.CALIBRATION,
            'development_groups': rd.DEVELOPMENT, 'reserved_unopened_groups': rd.RESERVED,
            'reserved_cases_generated': 0, 'rank_candidates': RANKS, 'classical_windows': pb.WINDOWS,
            'noise_std': pb.NOISES, 'validity': 'all valid, existing fixture; fail closed otherwise',
            'bootstrap_draws': fl.DRAWS, 'bootstrap_seed': 7103, 'target_directional_fpr': fl.CAP,
            'fixed_metric_names': da.METRICS, 'calibration': frozen, 'development': evaluate(frozen)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(run(), indent=2, allow_nan=False)+'\n', encoding='utf-8')


if __name__ == '__main__':
    main()
