import unittest
from unittest.mock import patch

import numpy as np
import torch

from science import paired_benchmark as pb
from science import fp32_smoke


class PairedBenchmarkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = pb.frozen_model()
        cls.cal = pb.CALIBRATION[:2]
        cls.hold = pb.HOLDOUT[:2]
        cls.frozen = pb.calibrate(7, cls.cal)

    def test_checkpoint_matches_previous_smoke(self):
        self.assertEqual(fp32_smoke.state_digest(self.model), pb.CHECKPOINT)
        self.assertFalse(self.model.training)
        self.assertTrue(all(not p.requires_grad for p in self.model.parameters()))

    def test_exact_depth_and_background_determinism(self):
        x, truth = next(pb.tiles(7, self.cal[0]))
        self.assertEqual(x.shape, (38, 38, 224))
        np.testing.assert_allclose(pb.measure(pb.core(x)), truth, atol=2e-5, rtol=0)
        np.testing.assert_array_equal(x, next(pb.tiles(7, self.cal[0]))[0])
        self.assertFalse(np.array_equal(x, next(pb.tiles(7, self.hold[0]))[0]))
        self.assertEqual(int((truth[:, 0] > 0).sum()), 384)
        self.assertEqual(int((truth == 0).all(axis=1).sum()), 256)

    def test_classical_quadratic_reproduction(self):
        x = np.stack([np.ones(224), pb.GRID**2])
        for w in pb.WINDOWS:
            h = w//2
            np.testing.assert_allclose(pb.classical(x, w)[:, h:-h], x[:, h:-h], atol=1e-12)

    def test_reserved_roles_and_duplicate_ids(self):
        for ids in (self.hold, (self.cal[0], self.hold[0]), (self.cal[0],)*2):
            with self.assertRaisesRegex(ValueError, 'calibration requires'):
                pb.calibrate(7, ids)
        with self.assertRaisesRegex(ValueError, 'holdout requires'):
            pb.evaluate(self.model, self.frozen, self.cal)

    def test_calibration_cannot_access_holdout(self):
        original = pb.tiles
        seen = []
        def guard(seed, group):
            self.assertIn(group, self.cal)
            seen.append(group)
            return original(seed, group)
        with patch.object(pb, 'tiles', side_effect=guard):
            self.assertEqual(pb.calibrate(7, self.cal), self.frozen)
        self.assertEqual(seen, list(self.cal))

    def test_changed_holdout_leaves_frozen_parameters_unchanged(self):
        original = pb.tiles
        first = pb.evaluate(self.model, self.frozen, self.hold)
        def altered(seed, group):
            for tile, truth in original(seed, group):
                yield (np.full_like(tile, .5) if group in self.hold else tile), truth
        with patch.object(pb, 'tiles', side_effect=altered):
            second_frozen = pb.calibrate(7, self.cal)
            second = pb.evaluate(self.model, second_frozen, self.hold)
        self.assertEqual(second_frozen, self.frozen)
        self.assertNotEqual(first, second)
        self.assertEqual(fp32_smoke.state_digest(self.model), pb.CHECKPOINT)

    def test_calibration_fpr_cap_on_each_negative_population(self):
        rows = [(pb.measure(pb.core(tile)), truth) for i in self.cal for tile, truth in pb.tiles(7, i)]
        values, truth = (np.concatenate(v) for v in zip(*rows))
        for j, threshold in enumerate(self.frozen.thresholds):
            for mask in ((truth == 0).all(axis=1), (truth[:, j] == 0) & (truth[:, 1-j] > 0)):
                self.assertLessEqual(float((values[mask, j] >= threshold).mean()), pb.FPR_CAP)

    def test_paired_group_bootstrap_and_denominators(self):
        truth = np.array([[0, 0], [.5, 0], [0, 1], [0, 5], [2, 0]], dtype=float)
        depths = {'raw': truth.copy(), 'classical': truth.copy(), 'fp32': np.ones_like(truth)*3}
        s = pb.group_stats(truth, depths, (1.5, 1.5))
        r = pb.summarize([s, s], draws=100)
        a = r['A']['methods']['fp32']
        self.assertEqual(a['directional_fpr']['n'], 4)
        self.assertEqual(a['directional_fpr']['numerator'], 4)
        self.assertEqual(a['absent_fpr']['n'], 2)
        self.assertEqual(a['recall']['n'], 4)
        self.assertEqual(a['weak_recall']['n'], 2)
        self.assertEqual(r['A']['paired_differences']['classical_minus_raw']['mae_pp']['ci95'], [0., 0.])
        with self.assertRaises(ValueError):
            pb.summarize([s, s*0])

    def test_repeated_evaluation_and_invalid_depth(self):
        a = pb.evaluate(self.model, self.frozen, self.hold)
        b = pb.evaluate(self.model, self.frozen, self.hold)
        self.assertEqual(a, b)
        self.assertEqual(a['A']['methods']['raw']['mae_pp']['n'], 6144)
        x = np.ones((2, 224))
        x[0, pb.PROBES[0][1]] = -1
        with self.assertRaisesRegex(ValueError, 'invalid depth'):
            pb.measure(x)

    def test_modified_weights_rejected(self):
        import copy
        bad = copy.deepcopy(self.model)
        with torch.no_grad():
            bad.decoder.bias.add_(1)
        with self.assertRaisesRegex(ValueError, 'unfrozen checkpoint'):
            pb.evaluate(bad, self.frozen, self.hold)


if __name__ == '__main__':
    unittest.main()
