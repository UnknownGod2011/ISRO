"""Development-only residual diagnosis. Reserved test IDs are never generated."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from science import fp32_smoke as smoke, paired_benchmark as pb, fp32_reference
from science.classical import _threshold
from science.fp32_model import SignedResidualFP32

TRAIN = tuple(range(400, 412))
CALIBRATION = tuple(range(450, 458))
DEVELOPMENT = tuple(range(500, 516))
RESERVED = tuple(range(600, 632))
SEED = 20261211
METHODS = ('zero', 'frozen', 'broad')
CLASSES = ('absent', 'A_only', 'B_only')
METRICS = ('depth_mae_pp', 'recall', 'directional_fpr', 'absent_fpr', 'weak_mae_pp')


def check_roles():
    roles = (smoke.TRAIN_GROUPS, smoke.HOLDOUT_GROUPS, pb.CALIBRATION, pb.HOLDOUT,
             TRAIN, CALIBRATION, DEVELOPMENT, RESERVED)
    if len(set().union(*map(set, roles))) != sum(map(len, roles)):
        raise ValueError('group roles overlap')


def cases(role, group):
    allowed = {'train': TRAIN, 'calibration': CALIBRATION, 'development': DEVELOPMENT}
    if role not in allowed or group not in allowed[role]:
        raise ValueError('group not allowed; reserved test is sealed')
    rows = list(pb.tiles(SEED, group))
    clean, truth = rows[0]
    if pb.NOISES[0] != 0 or any(not np.array_equal(t, truth) for _, t in rows):
        raise RuntimeError('clean/noisy pairing changed')
    return clean, truth, [x for x, _ in rows]


def tensor(tile):
    return torch.from_numpy(tile.transpose(2, 0, 1).copy())[None]


def fit_broad():
    """Same initialization, graph, Adam, L1 and 12 steps; fresh group per step."""
    torch.manual_seed(42)
    model = SignedResidualFP32().cpu()
    initial = smoke.state_digest(model)
    optimizer = torch.optim.Adam(model.parameters(), lr=.001)
    losses = []
    for step, group in enumerate(TRAIN):
        clean, _, noisy = cases('train', group)
        x = tensor(noisy[step % len(pb.NOISES)])
        y = tensor(clean)[:, :, 3:-3, 3:-3]
        optimizer.zero_grad(set_to_none=True)
        loss = (model(x) - y).abs().mean()
        loss.backward()
        if not torch.isfinite(loss) or any(p.grad is None or not torch.isfinite(p.grad).all() for p in model.parameters()):
            raise RuntimeError('invalid gradient')
        optimizer.step()
        if any(not torch.isfinite(p).all() for p in model.parameters()):
            raise RuntimeError('invalid parameter')
        losses.append(float(loss.detach()))
    return model.eval().requires_grad_(False), {'initial_hash': initial, 'losses': losses,
                                               'final_hash': smoke.state_digest(model)}


def calibrate():
    """One shared raw-only operating point, calibrated on fresh groups."""
    scores, truths = [], []
    for group in CALIBRATION:
        _, truth, noisy = cases('calibration', group)
        for tile in noisy:
            scores.append(pb.measure(pb.core(tile)))
            truths.append(truth)
    scores, truths = np.concatenate(scores), np.concatenate(truths)
    return tuple(_threshold(scores[:, j], truths, j) for j in range(2))


def contrast(vector, target):
    """Center minus interpolated shoulder correction, reflectance units."""
    left, probe, right = pb.PROBES[target]
    t = (pb.GRID[probe] - pb.GRID[left]) / (pb.GRID[right] - pb.GRID[left])
    return vector[..., probe] - ((1-t)*vector[..., left] + t*vector[..., right])


def group_diagnostic(clean, truth, noisy, outputs, thresholds):
    """Fixed class summaries and full signed band vectors for one noise case."""
    masks = ((truth == 0).all(axis=1), truth[:, 0] > 0, truth[:, 1] > 0)
    if not np.all(np.sum(masks, axis=0) == 1) or not all(m.any() for m in masks):
        raise ValueError('expected exclusive absent/A-only/B-only controls')
    ideal = clean.astype(float) - noisy
    metrics, bands, depth_bias = [], [], []
    for method in METHODS:
        restored = outputs[method]
        scores = pb.measure(restored)
        err = scores - truth
        correction = restored.astype(float) - noisy
        bias = correction - ideal
        rows = []
        for j in range(2):
            present = truth[:, j] > 0
            other = masks[2-j]
            weak = present & (truth[:, j] <= 1)
            detected = scores[:, j] >= thresholds[j]
            rows.append([abs(err[:, j]).mean(), detected[present].mean(),
                         detected[other].mean(), detected[masks[0]].mean(), abs(err[weak, j]).mean()])
        metrics.append(rows)
        bands.append([[a[m].mean(axis=0) for a in (correction, ideal, bias)] for m in masks])
        depth_bias.append([err[m].mean(axis=0) for m in masks])
    return np.array(metrics), np.array(bands), np.array(depth_bias)


def original_target_correction():
    """Measure the correction taught by the original toy training generator."""
    rows = []
    for group in smoke.TRAIN_GROUPS:
        noisy, clean = smoke.make_tile(42, group)
        rows.append((clean-noisy[:, :, 3:-3, 3:-3]).mean(dim=(0, 2, 3)).numpy())
    return np.mean(rows, axis=0, dtype=float)


def evaluate(frozen, broad, thresholds):
    hashes = [smoke.state_digest(m) for m in (frozen, broad)]
    metrics, bands, depths = [], [], []
    with torch.inference_mode():
        for group in DEVELOPMENT:
            clean, truth, noisy = cases('development', group)
            group_rows = []
            for tile in noisy:
                raw = pb.core(tile)
                x = tensor(tile)
                outputs = {'zero': raw}
                for name, model in (('frozen', frozen), ('broad', broad)):
                    outputs[name] = model(x)[0].permute(1, 2, 0).reshape(-1, 224).numpy()
                group_rows.append(group_diagnostic(pb.core(clean), truth, raw, outputs, thresholds))
            m, b, d = map(np.stack, zip(*group_rows))
            metrics.append(m)
            bands.append(b)
            depths.append(d)
    if hashes != [smoke.state_digest(m) for m in (frozen, broad)]:
        raise RuntimeError('diagnostic changed weights')
    # Identical class/noise counts per group: equal group weighting equals case weighting.
    metrics, bands, depths = map(np.stack, (metrics, bands, depths))
    draws = np.random.default_rng(7103).integers(0, len(DEVELOPMENT), size=(2000, len(DEVELOPMENT)))
    def interval(values):
        return {'mean': float(values.mean()), 'ci95': np.quantile(values[draws].mean(axis=1), [.025, .975]).tolist()}
    summary, localization = {}, {}
    for i, name in enumerate(METHODS):
        summary[name] = {target: {metric: interval(metrics[:, :, i, j, k].mean(axis=1))
                                 for k, metric in enumerate(METRICS)} for j, target in enumerate(pb.TARGETS)}
        localization[name] = {}
        for n, noise in enumerate(pb.NOISES):
            localization[name][str(noise)] = {}
            for c, label in enumerate(CLASSES):
                b = bands[:, n, i, c]
                localization[name][str(noise)][label] = {
                    'mean_correction': b[:, 0].mean(axis=0).tolist(),
                    'mean_ideal_correction': b[:, 1].mean(axis=0).tolist(),
                    'mean_signed_error': b[:, 2].mean(axis=0).tolist(),
                    'probe_contrasts': {target: {'correction': interval(contrast(b[:, 0], j)),
                                                'error': interval(contrast(b[:, 2], j)),
                                                'depth_bias_pp': interval(depths[:, n, i, c, j])}
                                        for j, target in enumerate(pb.TARGETS)}}
    paired = {}
    for a, b in ((1, 0), (2, 0), (2, 1)):
        paired[f'{METHODS[a]}_minus_{METHODS[b]}'] = {
            target: {metric: interval((metrics[:, :, a, j, k]-metrics[:, :, b, j, k]).mean(axis=1))
                     for k, metric in enumerate(METRICS)} for j, target in enumerate(pb.TARGETS)}
    return summary, localization, paired


def run():
    check_roles()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    frozen, old_training = fp32_reference.load()
    if old_training['final_state_sha256'] != pb.CHECKPOINT or smoke.state_digest(frozen) != pb.CHECKPOINT:
        raise RuntimeError('original checkpoint hash mismatch')
    frozen.eval().requires_grad_(False)
    broad, training = fit_broad()
    if training['initial_hash'] != old_training['initial_state_sha256'] or len(TRAIN) != smoke.STEPS:
        raise RuntimeError('training initialization or update budget differs')
    thresholds = calibrate()
    summary, localization, paired = evaluate(frozen, broad, thresholds)
    original = original_target_correction()
    return {'evidence': 'synthetic development diagnosis only; no field or test validation',
            'int8_status': 'HOLD', 'seed': SEED, 'train_groups': list(TRAIN),
            'calibration_groups': list(CALIBRATION), 'development_groups': list(DEVELOPMENT),
            'reserved_unopened_groups': list(RESERVED), 'reserved_cases_generated': 0,
            'frozen_hash': pb.CHECKPOINT, 'original_initial_hash': old_training['initial_state_sha256'],
            'broad_training': training,
            'thresholds_pp': dict(zip(pb.TARGETS, thresholds)), 'grid_um_illustrative': pb.GRID.tolist(),
            'probe_indices_zero_based': pb.PROBES, 'noise_std': pb.NOISES,
            'original_training_mean_ideal_correction': original.tolist(),
            'original_training_probe_contrast': {t: float(contrast(original, j)) for j, t in enumerate(pb.TARGETS)},
            'decoder_bias': {name: m.decoder.bias.detach().numpy().tolist() for name, m in (('frozen', frozen), ('broad', broad))},
            'summary': summary, 'localization_by_noise_and_class': localization, 'paired': paired}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(run(), indent=2, allow_nan=False)+'\n', encoding='utf-8')


if __name__ == '__main__':
    main()
