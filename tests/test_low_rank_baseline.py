"""Regression of a development-only comparator; never open reserved groups."""
import unittest
from unittest.mock import patch

import numpy as np

from science import low_rank_baseline as lr, paired_benchmark as pb, residual_diagnosis as rd


class LowRankBaselineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        original = rd.cases
        cls.seen = []
        def guard(role, group):
            if group not in {'calibration': rd.CALIBRATION, 'development': rd.DEVELOPMENT}[role]:
                raise AssertionError('unexpected group access')
            cls.seen.append((role, group))
            return original(role, group)
        with patch.object(rd, 'cases', side_effect=guard):
            cls.report = lr.run()

    def test_rank_one_and_independent_svd_reference(self):
        rng = np.random.default_rng(123)
        x = .5 + rng.normal(0, .02, (32, 1)) @ rng.normal(0, .1, (1, 224))
        valid = np.ones(x.shape, bool)
        np.testing.assert_allclose(lr.reconstruct(lr.decompose(x, valid), 1), x, atol=1e-12, rtol=0)
        noisy = x + rng.normal(0, .004, x.shape)
        before = noisy.copy()
        centered = noisy - noisy.mean(axis=0)
        u, s, vh = np.linalg.svd(centered, full_matrices=False)
        expected = noisy.mean(axis=0) + (u[:, :3]*s[:3]) @ vh[:3]
        actual = lr.reconstruct(lr.decompose(noisy, valid), 3)
        np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=0)
        np.testing.assert_array_equal(noisy, before)
        np.testing.assert_array_equal(valid, True)

    def test_invalid_masks_values_and_rank_fail_closed(self):
        x = np.ones((32, 224))
        m = np.ones(x.shape, bool)
        gap = m.copy()
        gap[0, 76] = False
        for a, b in ((x, gap), (x, m.astype(int)), (x, m[:, :-1]), (x[:, :-1], m[:, :-1]), (x*np.nan, m)):
            with self.assertRaises(ValueError):
                lr.decompose(a, b)
        parts = lr.decompose(x, m)
        for rank in (0, 5, 224, 3.0, True):
            with self.assertRaises(ValueError):
                lr.reconstruct(parts, rank)

    def test_role_access_and_single_development_setting(self):
        self.assertEqual(self.seen, [('calibration', g) for g in rd.CALIBRATION] +
                                    [('development', g) for g in rd.DEVELOPMENT])
        self.assertEqual(self.report['reserved_cases_generated'], 0)
        self.assertEqual(tuple(self.report['reserved_unopened_groups']), rd.RESERVED)
        with patch.object(rd, 'cases') as generator:
            for role in ('train', 'test', 'holdout', 'reserved'):
                with self.assertRaises(ValueError):
                    lr.collect(role, (3,), (21,))
            for ranks, windows in (((2, 3), (21,)), ((3,), (17, 21))):
                with self.assertRaisesRegex(ValueError, 'calibration-selected'):
                    lr.collect('development', ranks, windows)
            generator.assert_not_called()

    def test_calibration_selects_only_one_rank_and_window(self):
        c = self.report['calibration']
        self.assertEqual(c['rank'], min(c['objective_pp']['low_rank'], key=lambda k: (c['objective_pp']['low_rank'][k], k)))
        self.assertEqual(c['window'], min(c['objective_pp']['classical'], key=lambda k: (c['objective_pp']['classical'][k], k)))
        self.assertEqual(tuple(c['objective_pp']['low_rank']), lr.RANKS)
        self.assertEqual(tuple(c['objective_pp']['classical']), pb.WINDOWS)
        for metrics in c['calibration_metrics'].values():
            a = np.array(metrics)
            self.assertTrue((a[:, 3:5] <= .05 + 1e-12).all())

    def test_complete_paired_populations_and_receipts(self):
        r = self.report
        self.assertEqual(r['int8_status'], 'HOLD')
        for groups, receipts in ((rd.CALIBRATION, r['calibration']['input_receipts']),
                                 (rd.DEVELOPMENT, r['development']['input_receipts'])):
            self.assertEqual([(v['group'], v['noise_std']) for v in receipts],
                             [(g, noise) for g in groups for noise in pb.NOISES])
            self.assertEqual(len({v['valid_mask_sha256'] for v in receipts}), 1)
            self.assertTrue(all(len(v['core_sha256']) == len(v['truth_sha256']) == 64 for v in receipts))
        for counts in r['development']['label_counts_per_target'].values():
            self.assertEqual(counts, {'all': 49152, 'positive': 18432, 'weak_positive': 12288,
                                      'directional_confuser': 18432, 'both_absent': 12288})
        for method in r['development']['methods'].values():
            for target in method.values():
                self.assertAlmostEqual(target['roc_directional_fpr']['mean'], .05)
                self.assertEqual(set(target), set(lr.METRICS))
                self.assertTrue(all(np.isfinite(v['ci95']).all() for v in target.values()))

    def test_paired_contrasts_and_existing_controls(self):
        d = self.report['development']
        for j, target in enumerate(pb.TARGETS):
            # Published raw and SG values on this exact fixture (rounded).
            self.assertAlmostEqual(d['methods']['raw'][target]['mae_pp']['mean'], (.874654, .887105)[j], places=5)
            self.assertAlmostEqual(d['methods']['classical'][target]['mae_pp']['mean'], (.337911, .337610)[j], places=5)
            for metric in lr.METRICS:
                a = d['methods']['low_rank'][target][metric]['mean']
                b = d['methods']['classical'][target][metric]['mean']
                self.assertAlmostEqual(d['contrasts']['low_rank_minus_classical'][target][metric]['mean'], a-b)


if __name__ == '__main__':
    unittest.main()
