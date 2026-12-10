import unittest
from dataclasses import replace

import numpy as np

from science.classical import (GRID, WINDOWS, benchmark, evaluate, make_batch,
                               measure, smooth, tune)


class ClassicalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cal = make_batch('calibration', range(4), 17)
        cls.hold = make_batch('holdout', range(4, 8), 17)

    def test_quadratic_interior_and_constant(self):
        x = np.stack([np.ones_like(GRID), GRID**2])
        for w in WINDOWS:
            np.testing.assert_allclose(smooth(x, w)[:, 5:-5], x[:, 5:-5], atol=1e-12)
            np.testing.assert_allclose(smooth(x, w)[0], x[0], atol=1e-12)

    def test_known_injections_at_zero_noise(self):
        m = self.cal.noise == 0
        np.testing.assert_allclose(measure(self.cal.noisy[m]), self.cal.truth[m], atol=1e-10)

    def test_heldout_perturbation_cannot_change_tuning(self):
        a = benchmark(self.cal, self.hold)
        changed = replace(self.hold, noisy=np.full_like(self.hold.noisy, .5))
        b = benchmark(self.cal, changed)
        for key in ('window', 'thresholds_pp', 'calibration_objective_pp', 'calibration_groups'):
            self.assertEqual(a[key], b[key])
        self.assertNotEqual(a['holdout'], b['holdout'])

    def test_no_heldout_tuning_or_overlapping_groups(self):
        with self.assertRaisesRegex(ValueError, 'invalid calibration'):
            tune(self.hold)
        with self.assertRaisesRegex(ValueError, 'group overlap'):
            evaluate(replace(self.cal, role='holdout'), tune(self.cal))

    def test_group_rng_independent_of_order(self):
        a = make_batch('calibration', [2, 3], 9)
        b = make_batch('calibration', [5, 3, 2], 9)
        np.testing.assert_array_equal(a.noisy[a.groups == 2], b.noisy[b.groups == 2])

    def test_calibration_thresholds_control_each_negative_population(self):
        f = tune(self.cal)
        depths = measure(self.cal.noisy)
        for j, threshold in enumerate(f.thresholds):
            for m in ((self.cal.truth == 0).all(axis=1),
                      (self.cal.truth[:, j] == 0) & (self.cal.truth[:, 1-j] > 0)):
                self.assertLessEqual(np.mean(depths[m, j] >= threshold), .05)

    def test_paired_metrics_and_directional_denominators(self):
        r = benchmark(self.cal, self.hold)
        for target in ('A', 'B'):
            t = r['holdout'][target]
            d = t['depth']['all']
            self.assertEqual(d['n'], 144)
            self.assertEqual(d['background_groups'], 4)
            self.assertAlmostEqual(d['candidate_mae_pp']-d['reference_mae_pp'], d['added_science_mae_pp'])
            self.assertEqual(len(d['paired_delta_ci95_pp']), 2)
            for method in ('raw', 'classical'):
                counts = t['detection'][method]
                self.assertEqual(counts['positive_n'], 64)
                self.assertEqual(counts['negative_n'], 80)
                self.assertEqual(counts['confuser_n'], 64)
                self.assertEqual(counts['confuser_false_positive_rate'], counts['confuser_false_positives']/64)

    def test_deterministic_replay(self):
        self.assertEqual(benchmark(self.cal, self.hold), benchmark(self.cal, self.hold))

    def test_invalid_output_not_dropped(self):
        invalid = self.hold.noisy.copy()
        invalid[0, 28] = -1
        with self.assertRaisesRegex(ValueError, 'invalid evaluation output'):
            evaluate(replace(self.hold, noisy=invalid), tune(self.cal))


if __name__ == '__main__':
    unittest.main()
