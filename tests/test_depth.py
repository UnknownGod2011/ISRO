import unittest
import numpy as np
from science.depth import continuum_depth, paired_depth_mae
from science.synthetic import make_cases, measure, run, smooth


class DepthTests(unittest.TestCase):
    def test_irregular_grid_and_signed_depth(self):
        w = [1., 2., 4.]
        x = [[0.6, 0.64, 0.8], [0.6, 0.7, 0.8]]
        np.testing.assert_allclose(continuum_depth(w, x, 0, 1, 2), [4., -5.])

    def test_missing_and_degenerate_continuum(self):
        x = [[1., 0.9, 1.], [0., 0., 0.], [1., np.nan, 1.]]
        mask = [[True, True, False], [True] * 3, [True] * 3]
        self.assertTrue(np.isnan(continuum_depth([1, 2, 3], x, 0, 1, 2, mask)).all())

    def test_invalid_grid(self):
        with self.assertRaises(ValueError):
            continuum_depth([1, 1, 3], [1, 1, 1], 0, 1, 2)

    def test_arithmetic_agreement_is_not_science_recovery(self):
        d = paired_depth_mae([1., 2.], [0., 0.], [0., 0.])
        self.assertEqual(d["arithmetic_disagreement_pp"], 0.)
        self.assertEqual(d["candidate_mae_pp"], 1.5)

    def test_missing_candidate_is_not_silently_dropped(self):
        with self.assertRaises(ValueError):
            paired_depth_mae([1., 2.], [1., np.nan], [1., 2.])

    def test_known_depth_and_flattened_negative_control(self):
        rows = make_cases(11, 3)
        clean = np.stack([r[3] for r in rows])
        target = np.array([r[1] for r in rows])
        np.testing.assert_allclose(measure(clean), target, atol=1e-10)
        np.testing.assert_allclose(measure(np.ones_like(clean)), 0., atol=1e-10)
        self.assertGreater(np.mean(np.abs(measure(np.ones_like(clean)) - target)), 0.)

    def test_smoother_preserves_constant(self):
        x = np.ones((2, 49))
        np.testing.assert_array_equal(smooth(x), x)

    def test_reproducible_stratified_report(self):
        a, b = run(7, 4), run(7, 4)
        self.assertEqual(a, b)
        self.assertEqual(a["cases"], 60)
        self.assertEqual(len(a["strata"]), 15)
        self.assertTrue(all(r["n"] == 4 for r in a["strata"]))


if __name__ == "__main__":
    unittest.main()
