"""Matched-budget 2x2 training-diversity diagnosis; no reserved-test access."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from science import fp32_smoke as smoke, paired_benchmark as pb, residual_diagnosis as rd
from science.fp32_model import SignedResidualFP32

SEEDS = (42, 43, 44)
ARMS = ('low_fixed', 'high_fixed', 'low_varied', 'high_varied')
METHODS = ('zero',) + ARMS
METRICS = ('mae_pp', 'weak_mae_pp', 'recall', 'directional_fpr', 'absent_fpr',
           'clean_confuser_bias_pp', 'clean_absent_bias_pp', 'clean_confuser_fpr')
STEPS = 12
WHITE_STD = .012
AMPLITUDE = .018


def schedule(seed, arm):
    """Nested low/high groups; each low group receives all three phases in varied arms."""
    if seed not in SEEDS or arm not in ARMS:
        raise ValueError('unregistered seed or arm')
    offset = 4 * SEEDS.index(seed)
    groups = rd.TRAIN[offset:] + rd.TRAIN[:offset]
    high = arm.startswith('high_')
    varied = arm.endswith('_varied')
    return tuple((groups[i if high else i % 4], i % 3 if varied else 0)
                 for i in range(STEPS))


def corruption(seed, step, phase):
    """Same step-specific white noise and sinusoid amplitude; only phase changes."""
    if seed not in SEEDS or not 0 <= step < STEPS or phase not in (0, 1, 2):
        raise ValueError('unregistered corruption')
    rng = np.random.default_rng(np.random.SeedSequence([rd.SEED, seed, step, 911]))
    white = rng.normal(0, WHITE_STD, (38, 38, 224)).astype(np.float32)
    stripe = (AMPLITUDE * np.sin(np.linspace(0., 40., 224) + phase*2*np.pi/3)).astype(np.float32)
    return white, stripe


def fit(seed, arm):
    torch.manual_seed(seed)
    model = SignedResidualFP32().cpu()
    initial = smoke.state_digest(model)
    optimizer = torch.optim.Adam(model.parameters(), lr=.001)
    losses = []
    for step, (group, phase) in enumerate(schedule(seed, arm)):
        clean, _, _ = rd.cases('train', group)
        white, stripe = corruption(seed, step, phase)
        x = rd.tensor(clean + white + stripe)
        y = rd.tensor(clean)[:, :, 3:-3, 3:-3]
        optimizer.zero_grad(set_to_none=True)
        loss = (model(x)-y).abs().mean()
        loss.backward()
        if not torch.isfinite(loss) or any(p.grad is None or not torch.isfinite(p.grad).all() for p in model.parameters()):
            raise RuntimeError('nonfinite loss or gradient')
        optimizer.step()
        if any(not torch.isfinite(p).all() for p in model.parameters()):
            raise RuntimeError('nonfinite parameter')
        losses.append(float(loss.detach()))
    return model.eval().requires_grad_(False), {'initial_hash': initial,
        'final_hash': smoke.state_digest(model), 'schedule': schedule(seed, arm), 'losses': losses}


def group_stats(truth, values, thresholds):
    """One background: scores by noise condition, pixel, target."""
    if values.shape != (len(pb.NOISES), len(truth), 2) or not np.isfinite(values).all():
        raise ValueError('complete finite paired scores required')
    absent = (truth == 0).all(axis=1)
    rows = []
    for j in range(2):
        positive = truth[:, j] > 0
        weak = positive & (truth[:, j] <= 1)
        confuser = (truth[:, j] == 0) & (truth[:, 1-j] > 0)
        if not all(m.any() for m in (positive, weak, confuser, absent)):
            raise ValueError('missing required label population')
        error = values[..., j] - truth[:, j]
        detected = values[..., j] >= thresholds[j]
        rows.append([abs(error).mean(), abs(error[:, weak]).mean(),
                     detected[:, positive].mean(), detected[:, confuser].mean(),
                     detected[:, absent].mean(), error[0, confuser].mean(),
                     error[0, absent].mean(), detected[0, confuser].mean()])
    return np.asarray(rows)


def evaluate(models, thresholds):
    """Identical development inputs across all seeds/arms, no fitting."""
    hashes = [smoke.state_digest(m) for row in models for m in row]
    all_groups = []
    with torch.inference_mode():
        for group in rd.DEVELOPMENT:
            _, truth, noisy = rd.cases('development', group)
            raw = np.stack([pb.measure(pb.core(x)) for x in noisy])
            tensors = [rd.tensor(x) for x in noisy]
            by_seed = []
            for row in models:
                scores = [raw] + [np.stack([pb.measure(m(x)[0].permute(1, 2, 0).reshape(-1, 224).numpy())
                                            for x in tensors]) for m in row]
                by_seed.append([group_stats(truth, v, thresholds) for v in scores])
            all_groups.append(by_seed)
    if hashes != [smoke.state_digest(m) for row in models for m in row]:
        raise RuntimeError('evaluation changed weights')
    return np.asarray(all_groups)  # group, seed, method, target, metric


def summarize(values, draws=2000):
    """Paired background bootstrap conditional on the three training runs per arm."""
    x = np.asarray(values, dtype=float)
    if (x.ndim != 5 or x.shape[1:] != (len(SEEDS), len(METHODS), 2, len(METRICS))
            or len(x) < 2 or not np.isfinite(x).all() or draws < 1):
        raise ValueError('invalid paired group/seed results')
    mean = x.mean(axis=1)
    index = np.random.default_rng(7103).integers(0, len(x), size=(draws, len(x)))
    def summary(v):
        return {target: {metric: {'mean': float(v[:, j, k].mean()),
                    'ci95': np.quantile(v[index, j, k].mean(axis=1), [.025, .975]).tolist()}
                    for k, metric in enumerate(METRICS)} for j, target in enumerate(pb.TARGETS)}
    zero, lf, hf, lv, hv = mean.transpose(1, 0, 2, 3)
    return {'methods': {name: summary(mean[:, i]) for i, name in enumerate(METHODS)},
            'contrasts': {name: summary(v) for name, v in {
                'background_main': ((hf-lf)+(hv-lv))/2,
                'corruption_main': ((lv-lf)+(hv-hf))/2,
                'interaction': (hv-lv)-(hf-lf),
                'high_fixed_minus_low_fixed': hf-lf,
                'high_varied_minus_low_varied': hv-lv,
                'low_varied_minus_low_fixed': lv-lf,
                'high_varied_minus_high_fixed': hv-hf,
                **{name+'_minus_zero': mean[:, i]-zero for i, name in enumerate(METHODS) if i}
            }.items()},
            'per_seed_means': {str(seed): {name: dict(zip(pb.TARGETS,
                [dict(zip(METRICS, r.tolist())) for r in x[:, s, i].mean(axis=0)]))
                for i, name in enumerate(METHODS)} for s, seed in enumerate(SEEDS)}}


def run():
    rd.check_roles()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    thresholds = rd.calibrate()
    models, records = [], {}
    for seed in SEEDS:
        pairs = [fit(seed, arm) for arm in ARMS]
        if len({r['initial_hash'] for _, r in pairs}) != 1:
            raise RuntimeError('unmatched initialization')
        models.append([m for m, _ in pairs])
        records[str(seed)] = dict(zip(ARMS, [r for _, r in pairs]))
    return {'evidence': 'synthetic development only', 'int8_status': 'HOLD',
            'train_groups': rd.TRAIN, 'calibration_groups': rd.CALIBRATION,
            'development_groups': rd.DEVELOPMENT, 'reserved_unopened_groups': rd.RESERVED,
            'reserved_cases_generated': 0, 'training_seeds': SEEDS, 'steps_per_fit': STEPS,
            'white_std': WHITE_STD, 'sinusoid_amplitude': AMPLITUDE,
            'thresholds_pp': dict(zip(pb.TARGETS, thresholds)), 'training': records,
            'results': summarize(evaluate(models, thresholds))}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(run(), indent=2, allow_nan=False)+'\n', encoding='utf-8')


if __name__ == '__main__':
    main()
