#!/usr/bin/env bash
# Dataset-free regression suite on the pinned Linux CPU reference environment.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
unset PYTHONPATH PYTHONHOME
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python - <<'PY'
import sys
import numpy
import scipy
import torch

expected = ('3.13.5', '2.3.5', '1.17.0', '2.10.0+cpu')
actual = ('.'.join(map(str, sys.version_info[:3])), numpy.__version__,
          scipy.__version__, str(torch.__version__))
print(f'Python {actual[0]}, NumPy {actual[1]}, SciPy {actual[2]}, PyTorch {actual[3]}', flush=True)
if actual != expected or torch.version.cuda is not None or torch.version.hip is not None:
    raise SystemExit(f'Use the pinned CPU environment: {expected}')
PY
# Pin dispatch before Python imports numerical libraries. Keep exact digest guards.
export ATEN_CPU_CAPABILITY=avx2 ONEDNN_MAX_CPU_ISA=AVX2 DNNL_MAX_CPU_ISA=AVX2 MKL_CBWR=AVX2
python -m unittest discover -s tests -v
