# Hyperspectral restoration research

Independent research prototype for resource-efficient spectral restoration. This repository is not an official ISRO release or flight-qualified software.

Development starts with reproducible evaluation utilities and controlled synthetic tests, then verified public datasets and matched floating-point/quantized models. Scientific and hardware claims require measured evidence.

## Development status

See [PROGRESS.md](PROGRESS.md) for the latest verified evidence, reproducible interface fixtures, blockers and next handoffs. Follow [draft PR #1](https://github.com/UnknownGod2011/ISRO/pull/1) for current development work.

[Development handoff and reproduction](docs/HANDOFF.md) · [Data qualification](docs/native-source-verification.md) · [Science protocol](docs/science-protocol.md)

## First software work package

- [Data provenance](docs/data-provenance.md)
- [Evaluation diagnostic and reproduction commands](docs/stage1.md)
- `science/depth.py`: continuum-depth and paired error metrics.
- `science/synthetic.py`: known-depth synthetic diagnostic.
- `tests/test_depth.py`: regression checks.

Use separate branches and review changes via pull requests. Do not commit credentials, private correspondence, third-party restricted materials, raw datasets or unverified experimental claims.

## Dataset-free CPU regression

From a clean checkout on Linux x86-64 with CPython 3.13.5, create an isolated environment and install the pinned direct dependencies (public package downloads only):

```sh
python3.13 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt -r requirements-audit.txt
python -m pip install --index-url https://download.pytorch.org/whl/cpu 'torch==2.10.0+cpu'
```

Use the exact Python patch version 3.13.5. Transitive dependencies are resolved by pip; this is not a fully hashed dependency lock. Once the environment is installed, the single test command is:

```sh
bash scripts/test-cpu.sh
```

The script verifies Python 3.13.5, NumPy 2.3.5, SciPy 1.17.0 and PyTorch 2.10.0+cpu, disables GPU visibility, sets single-thread numerical-library defaults and runs the complete unittest suite. It verifies the bundled exact historical synthetic smoke-test reference before running the full suite; no downloaded datasets, external checkpoints, secrets or network access are needed. Cross-CPU retraining identity is separately reported, not claimed by a passing frozen-state suite. The strict producer check is `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m science.fp32_reference --regenerate`. See [checkpoint reproducibility](docs/fp32-reference-reproducibility.md). Tests use generated fixtures, including existing small synthetic training regressions; they are not new scientific tuning or evaluation of the reserved holdout. INT8 remains on hold.

The PR workflow `.github/workflows/cpu-regression.yml` runs the same command after installing public dependencies, with read-only contents permission, nonpersisted checkout credentials, commit-pinned actions and no artifact uploads. It uses `pull_request`, not `pull_request_target`. No branch protection or merge policy is changed.

At introduction, all 110 tests passed (7.122 s of unittest execution) in a fresh directory populated only with code/tests/requirements matching the prior PR's Git blobs and the new runner/workflow, using the already-installed pinned CPU dependencies. A literal remote clone and fresh dependency install were not verified because local GitHub DNS resolution failed. Local YAML parsing and permission assertions passed; hosted execution must be verified separately in Actions. No field, quantization or hardware-performance claim follows from this check.
