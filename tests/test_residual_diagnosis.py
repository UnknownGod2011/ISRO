import unittest
from unittest.mock import patch

import numpy as np

from science import residual_diagnosis as rd, paired_benchmark as pb


class ResidualDiagnosisTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.seen = []
        original = pb.tiles

        def guard(seed, group):
            cls.seen.append(group)
            if group in rd.RESERVED or group in pb.HOLDOUT or group in pb.CALIBRATION:
                raise AssertionError('forbidden group accessed')
            return original(seed, group)

        with patch.object(pb, 'tiles', side_effect=guard):
            cls.report = rd.run()

    def test_roles_disjoint_and_reserved_never_generated(self):
        rd.check_roles()
        self.assertEqual(self.seen, list(rd.TRAIN + rd.CALIBRATION + rd.DEVELOPMENT))
        self.assertEqual(self.report['reserved_cases_generated'], 0)
        self.assertEqual(self.report['reserved_unopened_groups'], list(rd.RESERVED))
        with patch.object(rd, 'RESERVED', (rd.TRAIN[0],)):
            with self.assertRaisesRegex(ValueError, 'roles overlap'):
                rd.check_roles()

    def test_no_reserved_or_cross_role_access(self):
        with patch.object(pb, 'tiles') as generator:
            for role, group in (('train', rd.DEVELOPMENT[0]), ('calibration', rd.TRAIN[0]),
                                ('development', rd.RESERVED[0]), ('test', rd.RESERVED[0])):
                with self.assertRaisesRegex(ValueError, 'group not allowed'):
                    rd.cases(role, group)
            generator.assert_not_called()

    def test_same_initialization_budget_and_frozen_hash(self):
        r = self.report
        self.assertEqual(r['frozen_hash'], pb.CHECKPOINT)
        self.assertEqual(r['original_initial_hash'], r['broad_training']['initial_hash'])
        self.assertEqual(len(r['broad_training']['losses']), 12)
        self.assertTrue(np.isfinite(r['broad_training']['losses']).all())
        self.assertNotEqual(r['broad_training']['initial_hash'], r['broad_training']['final_hash'])
        self.assertEqual(r['int8_status'], 'HOLD')

    def test_clean_pairing_and_zero_correction(self):
        clean, truth, noisy = rd.cases('development', rd.DEVELOPMENT[0])
        np.testing.assert_array_equal(clean, noisy[0])
        np.testing.assert_allclose(pb.measure(pb.core(clean)), truth, atol=2e-5, rtol=0)
        for by_class in self.report['localization_by_noise_and_class']['zero'].values():
            for row in by_class.values():
                np.testing.assert_array_equal(row['mean_correction'], np.zeros(224))

    def test_localized_signed_error_and_false_dip(self):
        clean, truth, _ = rd.cases('development', rd.DEVELOPMENT[0])
        raw = pb.core(clean)
        distorted = raw.copy()
        distorted[:, pb.PROBES[0][1]] -= .02
        metrics, bands, depth = rd.group_diagnostic(raw, truth, raw,
            {'zero': raw, 'frozen': distorted, 'broad': raw}, (.5, .5))
        self.assertAlmostEqual(rd.contrast(bands[1, 2, 0], 0), -.02, places=6)
        np.testing.assert_allclose(bands[1, 2, 0], bands[1, 2, 2])
        self.assertEqual(metrics[1, 0, 2], 1.)
        self.assertGreater(depth[1, 2, 0], 0)
        self.assertEqual(metrics[0, 0, 2], 0.)

    def test_calibration_control_populations(self):
        thresholds = self.report['thresholds_pp']
        scores, truth = [], []
        for group in rd.CALIBRATION:
            _, labels, noisy = rd.cases('calibration', group)
            for tile in noisy:
                scores.append(pb.measure(pb.core(tile)))
                truth.append(labels)
        scores, truth = np.concatenate(scores), np.concatenate(truth)
        for j, target in enumerate(pb.TARGETS):
            for m in ((truth == 0).all(axis=1), (truth[:, j] == 0) & (truth[:, 1-j] > 0)):
                self.assertLessEqual((scores[m, j] >= thresholds[target]).mean(), pb.FPR_CAP)

    def test_calibration_independent_of_development(self):
        original = rd.cases
        def guard(role, group):
            self.assertEqual(role, 'calibration')
            self.assertIn(group, rd.CALIBRATION)
            return original(role, group)
        with patch.object(rd, 'cases', side_effect=guard):
            self.assertEqual(dict(zip(pb.TARGETS, rd.calibrate())), self.report['thresholds_pp'])

    def test_paired_deltas_and_band_decomposition(self):
        r = self.report
        for target in pb.TARGETS:
            for metric in rd.METRICS:
                a = r['summary']['broad'][target][metric]['mean']
                b = r['summary']['zero'][target][metric]['mean']
                d = r['paired']['broad_minus_zero'][target][metric]
                self.assertAlmostEqual(d['mean'], a-b)
                self.assertEqual(len(d['ci95']), 2)
        for method in rd.METHODS:
            for by_class in r['localization_by_noise_and_class'][method].values():
                for row in by_class.values():
                    np.testing.assert_allclose(np.array(row['mean_correction'])-row['mean_ideal_correction'],
                                               row['mean_signed_error'], atol=1e-12)


if __name__ == '__main__':
    unittest.main()
