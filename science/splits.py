"""Fail-closed Stage 1 split checks and target-specific detection counts."""
from collections.abc import Mapping
from math import isfinite
from numbers import Real
import re

import numpy as np


ROLES = ('train', 'validation', 'calibration', 'test')
LABELS = ('present', 'absent', 'confuser', 'unknown', 'ambiguous')


def _text(value, field):
    if not isinstance(value, str) or not value.strip() or value != value.strip():
        raise ValueError(f'{field} must be a nonempty trimmed string')
    return value


def _number(value, field):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real) or not isfinite(value):
        raise ValueError(f'{field} must be a finite number')
    return float(value)


def validate_splits(records, *, buffer=0):
    """Validate a complete acquisition-disjoint, geographically disjoint manifest.

    Each record requires split, acquisition_id, block_id, spatial_frame and
    bounds=(xmin, ymin, xmax, ymax). IDs are canonical, global IDs; all boxes
    must be registered in the same documented planar coordinate frame and
    expressed in its units. Bounds are half-open. Cross-role boxes must be
    separated by at least buffer along one axis (zero allows touching edges).
    Include the full input support/halo, or choose a conservative buffer.
    This checks supplied metadata, not the correctness of registration or IDs.
    Within-role overlap is permitted; all four roles must be represented.
    """
    gap = _number(buffer, 'buffer')
    if gap < 0:
        raise ValueError('buffer must be nonnegative')
    counts = dict.fromkeys(ROLES, 0)
    acquisitions, blocks, by_role = {}, {}, {r: [] for r in ROLES}
    frame = None
    for record in records:
        if not isinstance(record, Mapping):
            raise ValueError('each split record must be a mapping')
        role = _text(record.get('split'), 'split')
        if role not in counts:
            raise ValueError(f'unknown split: {role}')
        acquisition = _text(record.get('acquisition_id'), 'acquisition_id')
        block = _text(record.get('block_id'), 'block_id')
        current_frame = _text(record.get('spatial_frame'), 'spatial_frame')
        if frame is None:
            frame = current_frame
        elif frame != current_frame:
            raise ValueError('spatial frames differ; register in one common frame first')
        bounds = record.get('bounds')
        if not isinstance(bounds, (list, tuple)) or len(bounds) != 4:
            raise ValueError('bounds must contain xmin, ymin, xmax, ymax')
        x0, y0, x1, y1 = (_number(v, 'bounds') for v in bounds)
        if not (x0 < x1 and y0 < y1):
            raise ValueError('bounds must have positive area')
        for identifier, assigned, kind in ((acquisition, acquisitions, 'acquisition'),
                                            (block, blocks, 'spatial block')):
            previous = assigned.get(identifier)
            if previous is not None and previous != role:
                raise ValueError(f'{kind} ID shared across splits: {identifier}')
            assigned[identifier] = role
        for other_role, items in by_role.items():
            if other_role == role:
                continue
            for other_id, (a0, b0, a1, b1) in items:
                # A separating axis with at least the required gap is enough.
                if not (a0 - x1 >= gap or x0 - a1 >= gap or
                        b0 - y1 >= gap or y0 - b1 >= gap):
                    raise ValueError(f'spatial overlap or insufficient buffer: {block} vs {other_id}')
        by_role[role].append((block, (x0, y0, x1, y1)))
        counts[role] += 1
    if not all(counts.values()):
        raise ValueError('manifest must contain train, validation, calibration and test')
    return {'split_counts': counts, 'acquisition_count': len(acquisitions),
            'block_id_count': len(blocks), 'spatial_frame': frame, 'buffer': gap}



def validate_specimen_splits(records):
    """Validate role isolation for reviewed physical specimens and mixtures.

    Each record names every physical source specimen, including constituents of
    mixtures. ID aliases must be resolved by the provenance review before this
    check. Content SHA-256 means the reflectance record, not its shared grid.
    """
    counts = dict.fromkeys(ROLES, 0)
    specimen_roles, digest_roles = {}, {}
    record_ids = set()
    for record in records:
        if not isinstance(record, Mapping):
            raise ValueError('each specimen record must be a mapping')
        role = _text(record.get('split'), 'split')
        if role not in counts:
            raise ValueError(f'unknown split: {role}')
        record_id = _text(record.get('record_id'), 'record_id')
        if record_id in record_ids:
            raise ValueError(f'duplicate record ID: {record_id}')
        record_ids.add(record_id)
        digest = _text(record.get('reflectance_sha256'), 'reflectance_sha256')
        if re.fullmatch(r'[0-9a-f]{64}', digest) is None:
            raise ValueError('reflectance_sha256 must be 64 lowercase hexadecimal digits')
        sources = record.get('physical_specimen_ids')
        if not isinstance(sources, (list, tuple)) or not sources:
            raise ValueError('every record needs physical specimen IDs')
        specimens = [_text(source, 'physical_specimen_ids') for source in sources]
        if len(set(specimens)) != len(specimens):
            raise ValueError('physical specimen IDs must be unique within a record')
        if digest_roles.setdefault(digest, role) != role:
            raise ValueError(f'reflectance digest shared across splits: {digest}')
        for specimen in specimens:
            if specimen_roles.setdefault(specimen, role) != role:
                raise ValueError(f'physical specimen shared across splits: {specimen}')
        counts[role] += 1
    if not all(counts.values()):
        raise ValueError('manifest must contain train, validation, calibration and test')
    return {'split_record_counts': counts, 'unique_physical_specimens': len(specimen_roles),
            'unique_reflectance_records': len(digest_roles)}


def directional_counts(labels, predictions):
    """Evaluate one mineral at a frozen operating point on eligible truth.

    'confuser' means independently established target-absent, not merely a
    failed template match. 'unknown', None and 'ambiguous' are excluded from
    both rates. Predictions must be bool (including NumPy bool_) or None for
    abstention. Absent abstentions remain in the FPR denominator; present
    abstentions are misses. Empty denominators yield None, never zero.
    Call separately for each target/directional confuser population. Counts
    do not establish label provenance, independence or confidence intervals.
    """
    truth, pred = list(labels), list(predictions)
    if len(truth) != len(pred):
        raise ValueError('labels and predictions must have equal lengths')
    result = {'n': len(truth), 'positive_n': 0, 'negative_n': 0,
              'confuser_n': 0, 'true_positives': 0, 'false_positives': 0,
              'confuser_false_positives': 0, 'false_negatives': 0,
              'unknown_excluded': 0, 'ambiguous_excluded': 0,
              'positive_abstentions': 0, 'negative_abstentions': 0}
    for label, prediction in zip(truth, pred):
        if label is None:
            label = 'unknown'
        if not isinstance(label, str) or label not in LABELS:
            raise ValueError(f'unrecognized target label: {label!r}')
        if prediction is not None and not isinstance(prediction, (bool, np.bool_)):
            raise ValueError('predictions must be boolean or None')
        if label in ('unknown', 'ambiguous'):
            result[label + '_excluded'] += 1
            continue
        detected = prediction is not None and bool(prediction)
        if label == 'present':
            result['positive_n'] += 1
            result['true_positives' if detected else 'false_negatives'] += 1
            result['positive_abstentions'] += int(prediction is None)
        else:
            result['negative_n'] += 1
            result['false_positives'] += int(detected)
            result['negative_abstentions'] += int(prediction is None)
            if label == 'confuser':
                result['confuser_n'] += 1
                result['confuser_false_positives'] += int(detected)
    for rate, numerator, denominator in (
        ('recall', 'true_positives', 'positive_n'),
        ('false_positive_rate', 'false_positives', 'negative_n'),
        ('confuser_false_positive_rate', 'confuser_false_positives', 'confuser_n'),
    ):
        result[rate] = result[numerator] / result[denominator] if result[denominator] else None
    return result
