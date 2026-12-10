import unittest

import numpy as np

from science.splits import directional_counts, validate_splits


def fixture():
    return [dict(split=role, acquisition_id=f'flight-{i}', block_id=f'block-{i}',
                 spatial_frame='synthetic-common-grid', bounds=[i*20, 0, i*20+10, 10])
            for i, role in enumerate(('train', 'validation', 'calibration', 'test'))]


class SplitTests(unittest.TestCase):
    def test_complete_disjoint_manifest(self):
        r = validate_splits(fixture(), buffer=10)
        self.assertEqual(r['split_counts'], dict.fromkeys(('train', 'validation', 'calibration', 'test'), 1))
        self.assertEqual(r['acquisition_count'], 4)
        self.assertEqual(r['block_id_count'], 4)

    def test_acquisition_leak_even_with_disjoint_blocks(self):
        rows = fixture()
        rows[3]['acquisition_id'] = rows[0]['acquisition_id']
        with self.assertRaisesRegex(ValueError, 'acquisition ID shared'):
            validate_splits(rows)

    def test_block_id_leak_across_acquisitions(self):
        rows = fixture()
        rows[3]['block_id'] = rows[0]['block_id']
        with self.assertRaisesRegex(ValueError, 'spatial block ID shared'):
            validate_splits(rows)

    def test_overlap_with_distinct_ids(self):
        rows = fixture()
        rows[3]['bounds'] = [9, 9, 19, 19]
        with self.assertRaisesRegex(ValueError, 'spatial overlap'):
            validate_splits(rows)

    def test_touching_and_buffer(self):
        rows = fixture()
        rows[1]['bounds'] = [10, 0, 20, 10]
        validate_splits(rows)
        with self.assertRaisesRegex(ValueError, 'insufficient buffer'):
            validate_splits(rows, buffer=1)
        with self.assertRaises(ValueError):
            validate_splits(fixture(), buffer=-1)

    def test_unknown_or_incompatible_coordinate_frame(self):
        for value in ('other-frame', '', None):
            rows = fixture()
            rows[3]['spatial_frame'] = value
            with self.subTest(value=value), self.assertRaises(ValueError):
                validate_splits(rows)

    def test_bad_bounds_and_missing_roles(self):
        for bounds in ([1, 1, 1, 2], [0, 0, float('nan'), 2], [False, 0, 10, 10], None):
            rows = fixture()
            rows[3]['bounds'] = bounds
            with self.subTest(bounds=bounds), self.assertRaises(ValueError):
                validate_splits(rows)
        for rows in ([], fixture()[:-1]):
            with self.assertRaisesRegex(ValueError, 'manifest must contain'):
                validate_splits(rows)

    def test_same_role_repeated_acquisition_is_allowed(self):
        rows = fixture()
        rows.append(dict(rows[0], block_id='another-block', bounds=[2, 2, 8, 8]))
        result = validate_splits(rows)
        self.assertEqual(result['split_counts']['train'], 2)
        self.assertEqual(result['acquisition_count'], 4)

    def test_invalid_role_or_missing_id(self):
        for changes in ({'split': 'holdout'}, {'acquisition_id': ' '}, {'block_id': None}):
            rows = fixture()
            rows[3].update(changes)
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                validate_splits(rows)


class DetectionTests(unittest.TestCase):
    def test_unknown_and_ambiguous_never_negative(self):
        labels = ['present', 'absent', 'confuser', 'absent', 'unknown', 'ambiguous', None]
        result = directional_counts(labels, [True, True, True, False, True, True, True])
        self.assertEqual(result['negative_n'], 3)
        self.assertEqual(result['false_positives'], 2)
        self.assertAlmostEqual(result['false_positive_rate'], 2/3)
        self.assertEqual(result['confuser_false_positive_rate'], 1.)
        self.assertEqual(result['unknown_excluded'], 2)
        self.assertEqual(result['ambiguous_excluded'], 1)
        self.assertEqual(result['recall'], 1.)

    def test_abstention_is_a_miss_not_dropped(self):
        r = directional_counts(['present', 'present', 'absent', 'confuser'], [None, np.bool_(True), None, False])
        self.assertEqual(r['positive_n'], 2)
        self.assertEqual(r['negative_n'], 2)
        self.assertEqual(r['false_negatives'], 1)
        self.assertEqual(r['positive_abstentions'], 1)
        self.assertEqual(r['negative_abstentions'], 1)
        self.assertEqual(r['recall'], 0.5)
        self.assertEqual(r['false_positive_rate'], 0.)

    def test_no_negative_evidence_is_undefined(self):
        r = directional_counts(['unknown', 'ambiguous', None], [True, False, None])
        self.assertEqual(r['negative_n'], 0)
        self.assertEqual(r['false_positives'], 0)
        self.assertIsNone(r['false_positive_rate'])
        self.assertIsNone(r['confuser_false_positive_rate'])
        self.assertIsNone(r['recall'])

    def test_reject_unrecognized_label_or_non_boolean_prediction(self):
        for labels, predictions in ((['typo'], [True]), (['absent'], [1]), (['absent'], [float('nan')]), (['present'], [])):
            with self.subTest(labels=labels, predictions=predictions), self.assertRaises(ValueError):
                directional_counts(labels, predictions)


if __name__ == '__main__':
    unittest.main()
