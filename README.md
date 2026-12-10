# Hyperspectral restoration research

Independent research prototype for resource-efficient spectral restoration. This repository is not an official ISRO release or flight-qualified software.

Development starts with reproducible evaluation utilities and controlled synthetic tests, then verified public datasets and matched floating-point/quantized models. Scientific and hardware claims require measured evidence.

## First software work package

- [Data provenance](docs/data-provenance.md)
- [Evaluation diagnostic and reproduction commands](docs/stage1.md)
- `science/depth.py`: continuum-depth and paired error metrics.
- `science/synthetic.py`: known-depth synthetic diagnostic.
- `tests/test_depth.py`: regression checks.

Use separate branches and review changes via pull requests. Do not commit credentials, private correspondence, third-party restricted materials, raw datasets or unverified experimental claims.
