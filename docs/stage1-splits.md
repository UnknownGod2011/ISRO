# Stage 1: split and detection eligibility validator

## Manifest contract

Call `science.splits.validate_splits(records, buffer=...)` before extracting training or evaluation patches. Each record has `split` (`train`, `validation`, `calibration`, or `test`), a canonical `acquisition_id`, a globally consistent geographic `block_id`, a `spatial_frame`, and `bounds` as `[xmin, ymin, xmax, ymax]` in that common documented planar coordinate system. A complete manifest must include all four roles. Acquisition and block IDs may repeat within a role, never across roles. Different IDs do not excuse geometric overlap. Boxes must have positive area and finite coordinates; the validator rejects mixed or missing frames. Half-open bounds can touch at zero buffer; a positive buffer requires at least that gap along one axis. Include the full input support (including halos), or choose a conservative buffer in the coordinate units. This is the strict independent-acquisition protocol, not a within-scene development split checker.

The manifest producer must independently verify canonical IDs, registration, coordinate units, actual patch support, and provenance. Matching frame strings alone does not prove alignment. Use block footprints, not one record per pixel; the current pairwise checker is intended for modest block manifests. Keep the 1995 mineral map separate from the 1997 imagery. No real split has been validated.

## Directional detection counts

Call `science.splits.directional_counts(labels, predictions)` for a specific mineral at an operating point frozen on development data. Labels must be `present`, independently verified target-`absent`, independently verified target-absent `confuser`, `unknown` (or null), or `ambiguous`. Never infer absence from a failed detector. Predictions are booleans, or null for abstention. False positives are positive predictions among verified absent and confuser samples only; unknown and ambiguous labels are excluded from both numerator and denominator and reported separately. Report the confuser subset separately; call again on each verified cross-mineral subset for directional confusion. Recall counts positive abstentions as misses. Negative abstentions stay in the negative denominator and are counted separately. An empty denominator returns null, not a passing zero. These are counts and point estimates, not confidence bounds or proof that the provisional gates passed. A later evaluator must use paired block/acquisition uncertainty and a minimum recall/coverage rule.

## Test evidence

`python -m unittest discover -s tests -v` passed 38/38 tests on Python 3.13.5 / NumPy 2.3.5 (25 existing and 13 new). Fixtures are fabricated, including a common synthetic coordinate grid and target-specific label examples. No field labels, AVIRIS/USGS acquisition records, or private data were used. Real source retrieval, flight metadata, registered block footprints and independently supported labels remain outstanding.
