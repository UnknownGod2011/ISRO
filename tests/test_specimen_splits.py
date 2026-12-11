"""Split isolation for source specimens, replicates and mixture constituents."""

import hashlib
import unittest

from science.splits import ROLES, validate_specimen_splits


def record(name, split, *sources):
    return {'record_id': name, 'split': split, 'physical_specimen_ids': list(sources),
            'reflectance_sha256': hashlib.sha256(name.encode()).hexdigest()}


class SpecimenSplitTests(unittest.TestCase):
    def setUp(self):
        self.records = [record(role, role, role + '-source') for role in ROLES]

    def test_disjoint_roles_and_within_role_mixtures(self):
        self.records += [record('mixture', 'train', 'train-source', 'other-source'),
                         record('replicate', 'train', 'train-source')]
        counts = validate_specimen_splits(self.records)
        self.assertEqual(counts['split_record_counts']['train'], 3)
        self.assertEqual(counts['unique_physical_specimens'], 5)

    def test_mixture_constituent_cannot_leak(self):
        self.records += [record('test-mixture', 'test', 'test-source', 'train-source')]
        with self.assertRaisesRegex(ValueError, 'physical specimen shared across splits'):
            validate_specimen_splits(self.records)

    def test_identical_bytes_under_different_ids_cannot_leak(self):
        self.records[-1]['reflectance_sha256'] = self.records[0]['reflectance_sha256']
        with self.assertRaisesRegex(ValueError, 'reflectance digest shared across splits'):
            validate_specimen_splits(self.records)

    def test_rejects_incomplete_and_invalid_manifests(self):
        with self.assertRaisesRegex(ValueError, 'must contain'):
            validate_specimen_splits(self.records[:-1])
        for key, value in (('physical_specimen_ids', []), ('reflectance_sha256', ''),
                           ('physical_specimen_ids', ['sample', 'sample']), ('record_id', 'train')):
            changed = [dict(r) for r in self.records]
            changed[-1][key] = value
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                validate_specimen_splits(changed)
