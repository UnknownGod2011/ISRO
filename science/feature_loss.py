"""Prespecified feature-loss comparison; development only, INT8 HOLD."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from science import diversity_ablation as da, residual_diagnosis as rd, paired_benchmark as pb
from science import fp32_smoke as smoke
from science.classical import _threshold
from science.fp32_model import SignedResidualFP32

LOSSES = ('l1', 'feature')
ARM = 'high_varied'
WEIGHT = 1.0  # fixed before this experiment, not selected by observed results
CAP = .05
DRAWS = 1000


def depth_fraction(x):
    """Differentiable signed continuum depth in fractions, not percentage points."""
    values = []
    for l, p, r in pb.PROBES:
        t = (pb.GRID[p]-pb.GRID[l])/(pb.GRID[r]-pb.GRID[l])
        c = (1-t)*x[:, l] + t*x[:, r]
        if not torch.isfinite(c).all() or (c <= 1e-8).any() or (x[:, p] < 0).any():
            raise ValueError('invalid continuum or probe; no silent clamping')
        values.append(1-x[:, p]/c)
    return torch.stack(values, dim=-1).reshape(-1, 2)


def objective(out, clean, truth_pp, kind):
    l1 = (out-clean).abs().mean()
    if kind == 'l1':
        return l1
    if kind != 'feature':
        raise ValueError('unknown loss')
    truth = truth_pp/100
    d = depth_fraction(out)
    if d.shape != truth.shape or not torch.isfinite(d).all():
        raise ValueError('invalid depth or target shape')
    terms = []
    for j in range(2):
        pos = truth[:, j] > 0
        neg = truth[:, j] == 0
        if not pos.any() or not neg.any() or not (pos | neg).all():
            raise ValueError('known positive and target-absent controls required')
        terms.append((d[pos, j]-truth[pos, j]).abs().mean() + d[neg, j].relu().mean())
    return l1 + WEIGHT*torch.stack(terms).mean()


def fit(seed, kind):
    torch.manual_seed(seed)
    model = SignedResidualFP32().cpu()
    initial = smoke.state_digest(model)
    optimizer = torch.optim.Adam(model.parameters(), lr=.001)
    trace, losses = [], []
    for step, (group, phase) in enumerate(da.schedule(seed, ARM)):
        clean, truth, _ = rd.cases('train', group)
        white, wave = da.corruption(seed, step, phase)
        x, y = rd.tensor(clean + white + wave), rd.tensor(clean)[:, :, 3:-3, 3:-3]
        target = torch.from_numpy(truth.astype(np.float32))
        trace.append(hashlib.sha256(x.numpy().tobytes()+y.numpy().tobytes()+target.numpy().tobytes()).hexdigest())
        optimizer.zero_grad(set_to_none=True)
        loss = objective(model(x), y, target, kind)
        loss.backward()
        if not torch.isfinite(loss) or any(p.grad is None or not torch.isfinite(p.grad).all() for p in model.parameters()):
            raise RuntimeError('nonfinite loss or gradient')
        optimizer.step()
        if any(not torch.isfinite(p).all() for p in model.parameters()):
            raise RuntimeError('nonfinite parameter')
        losses.append(float(loss.detach()))
    return model.eval().requires_grad_(False), {'initial_hash': initial, 'final_hash': smoke.state_digest(model),
        'schedule': da.schedule(seed, ARM), 'input_hashes': trace, 'losses': losses}


def collect(role, models, windows):
    if role not in ('calibration', 'development'):
        raise ValueError('only calibration/development collection allowed')
    groups = rd.CALIBRATION if role == 'calibration' else rd.DEVELOPMENT
    keys = ['zero'] + [f'classical:{w}' for w in windows] + list(models)
    hashes = {k: smoke.state_digest(m) for k, m in models.items()}
    truths, rows = [], {k: [] for k in keys}
    with torch.inference_mode():
        for group in groups:
            _, truth, noisy = rd.cases(role, group)
            truths.append(np.tile(truth, (len(noisy), 1)))
            one = {k: [] for k in keys}
            for tile in noisy:
                x = pb.core(tile)
                one['zero'].append(pb.measure(x))
                for w in windows:
                    one[f'classical:{w}'].append(pb.measure(pb.classical(x, w)))
                tensor = rd.tensor(tile)
                for key, model in models.items():
                    y = model(tensor)[0].permute(1, 2, 0).reshape(-1, 224).numpy()
                    one[key].append(pb.measure(y))
            for key in keys:
                rows[key].append(np.concatenate(one[key]))
    if hashes != {k: smoke.state_digest(m) for k, m in models.items()}:
        raise RuntimeError('collection changed checkpoint')
    return np.stack(truths), {k: np.stack(v) for k, v in rows.items()}


def calibrate(models):
    truth, values = collect('calibration', models, pb.WINDOWS)
    t = truth.reshape(-1, 2)
    candidates = {}
    for w in pb.WINDOWS:
        e = abs(values[f'classical:{w}'].reshape(-1, 2)-t)
        candidates[w] = float(np.mean([e[:, j][m].mean() for j in range(2)
                                      for m in (t[:, j] > 0, t[:, j] == 0)]))
    window = min(candidates, key=lambda w: (candidates[w], w))
    keys = ['zero', f'classical:{window}', *models]
    thresholds, achieved = {}, {}
    for key in keys:
        v = values[key].reshape(-1, 2)
        thresholds[key] = tuple(_threshold(v[:, j], t, j) for j in range(2))
        achieved[key] = np.mean([da.group_stats(truth[g, :1024], values[key][g].reshape(3, 1024, 2), thresholds[key])
                                 for g in range(len(truth))], axis=0).tolist()
    return {'window': window, 'classical_scores': candidates, 'thresholds': thresholds,
            'calibration_metrics': achieved, 'model_hashes': {k: smoke.state_digest(m) for k, m in models.items()}}


def matched_roc(scores, truth, j, weights):
    """Evaluation functional at exactly 5% directional FPR, with tie interpolation.

    Each row of weights resamples complete groups. No thresholds are returned
    or applied to another dataset. The operating point is descriptive only.
    """
    if scores.shape != truth.shape or scores.ndim != 3 or not np.isfinite(scores).all():
        raise ValueError('complete paired finite scores required')
    pos = truth[..., j] > 0
    conf = (truth[..., j] == 0) & (truth[..., 1-j] > 0)
    absent = (truth == 0).all(axis=-1)
    weak = pos & (truth[..., j] <= 1)
    masks = (conf, pos, absent, weak)
    if not all(m.any(axis=1).all() for m in masks):
        raise ValueError('each group must have all control populations')
    if weights.ndim != 2 or weights.shape[1] != len(scores) or np.any(weights < 0) or np.any(weights.sum(axis=1) == 0):
        raise ValueError('invalid background weights')
    v = scores[..., j]
    neg = v[conf]
    gid = np.broadcast_to(np.arange(len(v))[:, None], v.shape)[conf]
    order = np.argsort(-neg, kind='stable')
    neg, gid = neg[order], gid[order]
    target = CAP*(weights @ conf.sum(axis=1))
    boundary = np.array([neg[np.searchsorted(np.cumsum(w[gid]), n, side='left')]
                         for w, n in zip(weights, target)])

    def counts(mask):
        above = np.zeros(len(weights))
        equal = np.zeros(len(weights))
        for g in range(len(v)):
            s = np.sort(v[g, mask[g]])
            lo = np.searchsorted(s, boundary, side='left')
            hi = np.searchsorted(s, boundary, side='right')
            above += weights[:, g]*(len(s)-hi)
            equal += weights[:, g]*(hi-lo)
        return above, equal, weights @ mask.sum(axis=1)

    above, equal, _ = counts(conf)
    alpha = (target-above)/equal
    if not np.isfinite(alpha).all() or np.any(alpha < -1e-9) or np.any(alpha > 1+1e-9):
        raise RuntimeError('ROC tie interpolation failed')
    alpha = np.clip(alpha, 0, 1)
    return np.stack([(a+alpha*b)/n for a,b,n in map(counts, masks)], axis=1)


def evaluate(models, frozen, draws=DRAWS):
    if frozen['model_hashes'] != {k: smoke.state_digest(m) for k, m in models.items()}:
        raise ValueError('unfrozen model')
    truth, values = collect('development', models, (frozen['window'],))
    n = len(truth)
    indices = np.random.default_rng(7103).integers(0, n, size=(draws, n))
    weights = np.stack([np.ones(n, dtype=int)] + [np.bincount(row, minlength=n) for row in indices])
    metric_names = da.METRICS + ('roc_directional_fpr', 'roc_recall', 'roc_absent_fpr', 'roc_weak_recall')
    samples, seed_means = {}, {}
    for key, v in values.items():
        stats = np.stack([da.group_stats(truth[g, :1024], v[g].reshape(3, 1024, 2), frozen['thresholds'][key])
                          for g in range(n)])
        fixed = np.einsum('bg,gjk->bjk', weights, stats)/weights.sum(axis=1)[:, None, None]
        roc = np.stack([matched_roc(v, truth, j, weights) for j in range(2)], axis=1)
        samples[key] = np.concatenate([fixed, roc], axis=-1)
        seed_means[key] = {t: dict(zip(metric_names, samples[key][0, j].tolist())) for j,t in enumerate(pb.TARGETS)}
    means = {'zero': samples['zero'], 'classical': samples[f"classical:{frozen['window']}"]}
    for name in LOSSES:
        means[name] = np.mean([samples[f'{name}:{s}'] for s in da.SEEDS], axis=0)

    def summary(v):
        return {t: {m: {'mean': float(v[0,j,k]), 'ci95': np.quantile(v[1:,j,k], [.025,.975]).tolist()}
                    for k,m in enumerate(metric_names)} for j,t in enumerate(pb.TARGETS)}
    return {'methods': {k: summary(v) for k,v in means.items()}, 'per_fit': seed_means,
            'contrasts': {f'{a}_minus_{b}': summary(means[a]-means[b])
                          for a,b in (('feature','l1'),('feature','zero'),('feature','classical'),('l1','zero'))}}


def run():
    rd.check_roles()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    models, training = {}, {}
    for seed in da.SEEDS:
        for kind in LOSSES:
            key = f'{kind}:{seed}'
            models[key], training[key] = fit(seed, kind)
        a, b = (training[f'{kind}:{seed}'] for kind in LOSSES)
        if any(a[k] != b[k] for k in ('initial_hash','schedule','input_hashes')):
            raise RuntimeError('unmatched training inputs')
    frozen = calibrate(models)
    return {'evidence': 'synthetic development only; no field or reserved-test validation',
            'int8_status': 'HOLD', 'reserved_unopened_groups': rd.RESERVED, 'reserved_cases_generated': 0,
            'training_groups': rd.TRAIN, 'calibration_groups': rd.CALIBRATION, 'development_groups': rd.DEVELOPMENT,
            'seeds': da.SEEDS, 'steps': da.STEPS, 'corruption_arm': ARM, 'feature_weight': WEIGHT,
            'target_directional_fpr': CAP, 'bootstrap_draws': DRAWS, 'bootstrap_seed': 7103,
            'fixed_metric_names': da.METRICS, 'training': training, 'calibration': frozen,
            'development': evaluate(models, frozen)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(run(), indent=2, allow_nan=False)+'\n', encoding='utf-8')


if __name__ == '__main__':
    main()
