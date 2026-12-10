"""Fixed-budget CPU training smoke test on fabricated 224-band tiles only."""
import argparse
import hashlib
import json
from pathlib import Path

import torch

from science.fp32_model import SignedResidualFP32

TRAIN_GROUPS = (0, 1, 2, 3)
HOLDOUT_GROUPS = (100, 101)
STEPS = 12


def make_tile(seed, group):
    """Separate random background streams; invented spectra and corruptions."""
    g = torch.Generator(device='cpu').manual_seed(seed * 100003 + group)
    w = torch.linspace(0., 1., 224)[None, :, None, None]
    row = torch.linspace(-1., 1., 38)[None, None, :, None]
    col = row.transpose(-2, -1)
    a, b = torch.rand(2, generator=g)
    base = .45 + .15 * a + .08 * b * (w - .5) + .03 * row + .02 * col
    dip = torch.exp(-((w - .68) / .025)**2) * (.01 + .03 * a) * (1 + .2 * row)
    clean = (base - dip).contiguous()
    # A common toy bias plus independent white noise; not a sensor model.
    noise = .012 * torch.randn(clean.shape, generator=g) + .018 * torch.sin(w * 40)
    return clean + noise, clean[:, :, 3:-3, 3:-3].contiguous()


def state_digest(model):
    digest = hashlib.sha256()
    for name, value in model.state_dict().items():
        digest.update(name.encode('utf-8'))
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def fit(seed=42):
    """Fit only TRAIN_GROUPS, fixed seed, step count and optimizer; no holdout argument."""
    torch.manual_seed(seed)
    model = SignedResidualFP32().cpu()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    tiles = [make_tile(seed, i) for i in TRAIN_GROUPS]
    def train_mae():
        with torch.no_grad():
            return sum((model(x) - y).abs().mean().item() for x, y in tiles) / len(tiles)
    before = train_mae()
    initial_hash = state_digest(model)
    losses = []
    for step in range(STEPS):
        x, target = tiles[step % len(tiles)]
        optimizer.zero_grad(set_to_none=True)
        loss = (model(x) - target).abs().mean()
        if not torch.isfinite(loss):
            raise RuntimeError('nonfinite training loss')
        loss.backward()
        if any(p.grad is None or not torch.isfinite(p.grad).all() for p in model.parameters()):
            raise RuntimeError('missing or nonfinite gradient')
        optimizer.step()
        if any(not torch.isfinite(p).all() for p in model.parameters()):
            raise RuntimeError('nonfinite parameter')
        losses.append(float(loss.detach()))
    return model, {'train_mae_before': before, 'train_mae_after': train_mae(),
                   'step_losses': losses, 'initial_state_sha256': initial_hash,
                   'final_state_sha256': state_digest(model)}


def run(seed=42):
    if set(TRAIN_GROUPS) & set(HOLDOUT_GROUPS):
        raise RuntimeError('group overlap')
    model, metrics = fit(seed)
    # Construct holdout only AFTER the final training state is fixed.
    model.eval()
    with torch.no_grad():
        raw, restored = [], []
        for group in HOLDOUT_GROUPS:
            x, y = make_tile(seed, group)
            raw.append((x[:, :, 3:-3, 3:-3] - y).abs().mean().item())
            restored.append((model(x) - y).abs().mean().item())
    if state_digest(model) != metrics['final_state_sha256']:
        raise RuntimeError('evaluation mutated model state')
    return {'evidence': 'fabricated training smoke only; no field or sensor validation',
            'seed': seed, 'steps': STEPS, 'train_groups': list(TRAIN_GROUPS),
            'holdout_groups': list(HOLDOUT_GROUPS), 'torch_version': str(torch.__version__),
            'input_shape': [1, 224, 38, 38], 'output_shape': [1, 224, 32, 32],
            'learned_weights_excluding_bias': sum(p.numel() for n,p in model.named_parameters() if not n.endswith('bias')),
            'total_parameters': sum(p.numel() for p in model.parameters()),
            'holdout_raw_mae': sum(raw)/len(raw), 'holdout_restored_mae': sum(restored)/len(restored),
            **metrics}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--output', type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    report = json.dumps(run(args.seed), indent=2, allow_nan=False) + '\n'
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(report, encoding='utf-8')
    else:
        print(report, end='')


if __name__ == '__main__':
    main()
