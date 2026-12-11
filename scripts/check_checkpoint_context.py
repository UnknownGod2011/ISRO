"""Compare exact smoke-checkpoint digests before/after existing test contexts.

Only fit the historical four training groups; never run its holdout evaluator.
This observational probe does not override the original fail-closed tests.
"""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import platform
import sys
import unittest
from unittest.mock import patch

import numpy as np
import scipy
import torch

from science import fp32_smoke as smoke, paired_benchmark as pb
from science import residual_diagnosis as rd

EXPECTED = pb.CHECKPOINT


def environment():
    cpu = Path('/proc/cpuinfo')
    lines = cpu.read_text().splitlines() if cpu.exists() else []
    return {
        'python': platform.python_version(), 'numpy': np.__version__,
        'scipy': scipy.__version__, 'torch': str(torch.__version__),
        'torch_git': torch.version.git_version,
        'cpu': next((s.split(':', 1)[1].strip() for s in lines if s.startswith('model name')), platform.machine()),
        'cpu_capability': torch.backends.cpu.get_cpu_capability(),
        'mkldnn': torch.backends.mkldnn.enabled,
        'threads': torch.get_num_threads(), 'interop_threads': torch.get_num_interop_threads(),
        'deterministic': torch.are_deterministic_algorithms_enabled(),
        'default_dtype': str(torch.get_default_dtype()),
        'float32_matmul_precision': torch.get_float32_matmul_precision(),
        'environment': {k: os.getenv(k) for k in (
            'ATEN_CPU_CAPABILITY', 'ONEDNN_MAX_CPU_ISA', 'DNNL_MAX_CPU_ISA',
            'MKL_CBWR', 'OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS')},
    }


def digest():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    updates, holder = [], []
    factory, step = smoke.SignedResidualFP32, torch.optim.Adam.step

    def capture(*args, **kwargs):
        model = factory(*args, **kwargs)
        holder.append(model)
        return model

    def record(optimizer, *args, **kwargs):
        out = step(optimizer, *args, **kwargs)
        updates.append(smoke.state_digest(holder[0]))
        return out

    with patch.object(smoke, 'SignedResidualFP32', side_effect=capture), patch.object(torch.optim.Adam, 'step', record):
        model, report = smoke.fit(42)
    inputs = []
    for group in smoke.TRAIN_GROUPS:
        x, y = smoke.make_tile(42, group)
        inputs.append(hashlib.sha256(x.numpy().tobytes()+y.numpy().tobytes()).hexdigest())
    actual = smoke.state_digest(model)
    if report['final_state_sha256'] != actual or len(updates) != smoke.STEPS:
        raise RuntimeError('inconsistent checkpoint diagnostic')
    return {'expected': EXPECTED, 'actual': actual, 'matches': actual == EXPECTED,
            'initial': report['initial_state_sha256'], 'inputs': inputs,
            'update_digests': updates, 'losses': report['step_losses'],
            'environment': environment()}


def run_context(context):
    # Run only the newly introduced tests or the real suite prefix preceding
    # the first failing class. Do not execute the failing classes/old holdouts.
    def flatten(suite):
        for item in suite:
            if isinstance(item, unittest.TestSuite):
                yield from flatten(item)
            else:
                yield item

    if context == 'low-rank':
        suite = unittest.defaultTestLoader.discover('tests', pattern='test_low_rank_baseline.py')
    else:
        cases = list(flatten(unittest.defaultTestLoader.discover('tests')))
        selected = []
        for case in cases:
            mod = case.__class__.__module__
            if mod >= 'test_paired_benchmark':
                break
            if context == 'old-prefix' and mod == 'test_low_rank_baseline':
                continue
            selected.append(case)
        suite = unittest.TestSuite(selected)
    if not suite.countTestCases():
        raise RuntimeError('empty diagnostic context')
    # Fail immediately if a reserved group ever reaches the actual generator.
    original = pb.tiles
    def guarded(seed, group):
        if group in rd.RESERVED or group in pb.HOLDOUT:
            raise AssertionError('sealed/holdout group generation in diagnostic')
        return original(seed, group)
    out = io.StringIO()
    with patch.object(pb, 'tiles', side_effect=guarded):
        result = unittest.TextTestRunner(stream=out, verbosity=1).run(suite)
    if not result.wasSuccessful():
        raise RuntimeError(out.getvalue())
    return result.testsRun


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--context', choices=('fresh', 'low-rank', 'old-prefix', 'full-prefix'), required=True)
    p.add_argument('--require-match', action='store_true')
    args = p.parse_args()
    if args.context == 'fresh':
        result = digest()
    else:
        count = run_context(args.context)
        result = digest()
        result['preceding_tests'] = count
    result['context'] = args.context
    print(json.dumps(result, sort_keys=True), flush=True)
    if args.require_match and not result['matches']:
        raise SystemExit('original checkpoint digest mismatch')


if __name__ == '__main__':
    main()
