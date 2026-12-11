"""Deterministic synthetic metric diagnostic, NOT mineral or sensor validation."""
import argparse
import json
from pathlib import Path

import numpy as np
from science.depth import continuum_depth, paired_depth_mae

GRID = np.linspace(2.12, 2.24, 49)
LEFT, PROBE, RIGHT = 8, 24, 40
DEPTHS = (0., 0.5, 1., 2., 5.)
NOISES = (0., 0.002, 0.005)


def make_cases(seed, groups):
    """Independent background groups; repeated depth/noise cases within each group."""
    rng = np.random.default_rng(seed)
    shape = np.maximum(0., 1 - np.abs(GRID - GRID[PROBE]) / 0.018)
    records = []
    for group in range(groups):
        background = rng.uniform(0.3, 0.8) + rng.uniform(-0.7, 0.7) * (GRID - GRID[PROBE])
        for depth in DEPTHS:
            clean = background * (1 - depth / 100 * shape)
            for noise in NOISES:
                noisy = clean + rng.normal(0., noise, size=clean.shape)
                records.append((group, depth, noise, clean, noisy))
    return records


def smooth(x):
    out = x.copy()
    out[..., 1:-1] = (x[..., :-2] + 2 * x[..., 1:-1] + x[..., 2:]) / 4
    return out


def measure(x):
    return continuum_depth(GRID, x, LEFT, PROBE, RIGHT)


def run(seed=42, groups=64):
    if groups < 2:
        raise ValueError("at least two independent synthetic groups required")
    rows = make_cases(seed, groups)
    clean = np.stack([r[3] for r in rows])
    noisy = np.stack([r[4] for r in rows])
    target = np.array([r[1] for r in rows])
    if not np.allclose(measure(clean), target, atol=1e-10):
        raise RuntimeError("known-depth construction failed")
    raw, filtered = measure(noisy), measure(smooth(noisy))
    results = []
    for depth in DEPTHS:
        for noise in NOISES:
            idx = np.array([r[1] == depth and r[2] == noise for r in rows])
            results.append({"depth_pp": depth, "noise_std": noise,
                            **paired_depth_mae(target[idx], filtered[idx], raw[idx])})
    return {"evidence_type": "synthetic diagnostic only", "seed": seed,
            "independent_background_groups": groups, "cases": len(rows),
            "candidate": "three-tap smoother", "reference": "raw input",
            "grid_unit": "micrometers (illustrative, not AVIRIS calibration)",
            "anchor_indices": [LEFT, PROBE, RIGHT], "strata": results}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--groups", type=int, default=64)
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    report = json.dumps(run(args.seed, args.groups), indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(report, encoding="utf-8")
    else:
        print(report, end="")


if __name__ == "__main__":
    main()
