import unittest
from unittest.mock import patch

import numpy as np

from science import diversity_ablation as da, residual_diagnosis as rd, paired_benchmark as pb


class DiversityTests(unittest.TestCase):
    def test_matched_nested_schedule_and_rotating_low_panels(self):
        panels = []
        for seed in da.SEEDS:
            low = da.schedule(seed, 'low_fixed')
            high = da.schedule(seed, 'high_fixed')
            panels.append(set(g for g, _ in low))
            for a, b in (('low_fixed', 'low_varied'), ('high_fixed', 'high_varied')):
                fixed, varied = da.schedule(seed, a), da.schedule(seed, b)
                self.assertEqual(len(fixed), 12)
                self.assertEqual([g for g, _ in fixed], [g for g, _ in varied])
                self.assertEqual([p for _, p in fixed], [0]*12)
                self.assertEqual([p for _, p in varied].count(1), 4)
            self.assertEqual(len(set(g for g, _ in low)), 4)
            self.assertEqual(len(set(g for g, _ in high)), 12)
            self.assertTrue(set(g for g, _ in low) <= set(g for g, _ in high))
            for g in panels[-1]:
                self.assertEqual({p for q, p in da.schedule(seed, 'low_varied') if q == g}, {0,1,2})
        self.assertEqual(set.union(*panels), set(rd.TRAIN))
        self.assertEqual(sum(map(len, panels)), len(set.union(*panels)))

    def test_corruption_white_noise_matched_and_balanced_phases(self):
        noise, fixed = da.corruption(42, 0, 0)
        phases = []
        for phase in range(3):
            other, wave = da.corruption(42, 0, phase)
            np.testing.assert_array_equal(noise, other)
            phases.append(wave)
        np.testing.assert_array_equal(fixed, phases[0])
        np.testing.assert_allclose(np.mean(phases, axis=0), 0., atol=2e-9)
        self.assertFalse(np.array_equal(noise, da.corruption(42, 1, 0)[0]))

    def test_invalid_seed_arm_and_step(self):
        for seed, arm in ((9, 'low_fixed'), (42, 'bad')):
            with self.assertRaises(ValueError):
                da.schedule(seed, arm)
        with self.assertRaises(ValueError):
            da.corruption(42, 12, 0)

    def test_metrics_known_false_dips(self):
        truth = np.array([[0.,0.], [.5,0.], [0.,.5]])
        values = np.tile(truth, (3,1,1))
        values[:, 2, 0] += 1.
        stats = da.group_stats(truth, values, (.5,.5))
        self.assertEqual(stats[0, da.METRICS.index('directional_fpr')], 1.)
        self.assertEqual(stats[0, da.METRICS.index('clean_confuser_bias_pp')], 1.)
        self.assertEqual(stats[0, da.METRICS.index('absent_fpr')], 0.)
        self.assertEqual(stats[1, da.METRICS.index('directional_fpr')], 0.)
        values[0,0,0] = np.nan
        with self.assertRaises(ValueError):
            da.group_stats(truth, values, (.5,.5))

    def test_factorial_contrasts_and_paired_intervals(self):
        x = np.zeros((2,3,5,2,len(da.METRICS)))
        for i, v in enumerate((0, 10, 12, 4, 9)):
            x[:,:,i] = v
        s = da.summarize(x, draws=10)
        for name, value in (('background_main', 3.5), ('corruption_main', -4.5), ('interaction', 3.)):
            self.assertEqual(s['contrasts'][name]['A']['mae_pp'], {'mean': value, 'ci95': [value,value]})
        self.assertEqual(s['per_seed_means']['42']['high_varied']['A']['mae_pp'], 9.)

    def test_full_fit_access_guard_and_evaluation_roles(self):
        # Real fixed-budget fit for one arm, then one-model-per-arm evaluation
        # on two development groups; guard every actual source access.
        import torch
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        original = rd.cases
        seen = []
        def guard(role, group):
            allowed = {'train': rd.TRAIN, 'calibration': rd.CALIBRATION,
                       'development': rd.DEVELOPMENT}
            self.assertIn(group, allowed[role])
            self.assertNotIn(group, rd.RESERVED)
            seen.append((role, group))
            return original(role, group)
        with patch.object(rd, 'cases', side_effect=guard):
            model, report = da.fit(42, 'low_varied')
            thresholds = rd.calibrate()
            with patch.object(rd, 'DEVELOPMENT', rd.DEVELOPMENT[:2]):
                stats = da.evaluate([[model]*4]*3, thresholds)
        self.assertEqual(seen[:12], [('train',g) for g,_ in da.schedule(42,'low_varied')])
        self.assertEqual(seen[12:20], [('calibration',g) for g in rd.CALIBRATION])
        self.assertEqual(seen[20:], [('development',g) for g in rd.DEVELOPMENT[:2]])
        self.assertEqual(len(report['losses']), 12)
        self.assertNotEqual(report['initial_hash'], report['final_hash'])
        self.assertEqual(stats.shape, (2,3,5,2,len(da.METRICS)))
        self.assertTrue(np.isfinite(stats).all())


if __name__ == '__main__':
    unittest.main()
