import unittest
from unittest.mock import patch

import numpy as np
import torch

from science import feature_loss as fl, paired_benchmark as pb, residual_diagnosis as rd
from science import diversity_ablation as da


class FeatureLossTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)

    def test_differentiable_depth_matches_injected_truth(self):
        clean, truth, _ = rd.cases('train', rd.TRAIN[0])
        x = rd.tensor(clean)[:, :, 3:-3, 3:-3]
        np.testing.assert_allclose(fl.depth_fraction(x).numpy()*100, truth, atol=2e-5, rtol=0)
        self.assertLess(float(fl.objective(x, x, torch.from_numpy(truth).float(), 'feature')), 1e-6)

    def test_false_dip_penalty_and_gradient(self):
        clean, truth, _ = rd.cases('train', rd.TRAIN[0])
        y = rd.tensor(clean)[:, :, 3:-3, 3:-3].contiguous()
        x = y.clone()
        neg = torch.from_numpy(truth[:, 0] == 0).reshape(32,32)
        x[0, pb.PROBES[0][1], neg] -= .02
        x.requires_grad_(True)
        t = torch.from_numpy(truth).float()
        extra = fl.objective(x,y,t,'feature')-fl.objective(x,y,t,'l1')
        self.assertGreater(float(extra.detach()), .01)
        extra.backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        self.assertTrue((x.grad[0,pb.PROBES[0][1],neg] < 0).all())

    def test_invalid_continuum_and_unknown_loss(self):
        x = torch.zeros(1,224,2,2)
        with self.assertRaisesRegex(ValueError, 'invalid continuum'):
            fl.depth_fraction(x)
        with self.assertRaisesRegex(ValueError, 'unknown loss'):
            fl.objective(x,x,torch.zeros(4,2),'other')

    def test_matched_roc_interpolates_ties(self):
        truth = np.tile(np.array([[0,0],[.5,0],[0,.5],[0,1],[2,0]], dtype=float), (2,1,1))
        score = np.ones_like(truth)
        weights = np.array([[1,1],[2,0],[0,2]])
        np.testing.assert_allclose(fl.matched_roc(score,truth,0,weights), .05)
        perfect = fl.matched_roc(truth,truth,0,weights)
        np.testing.assert_allclose(perfect[:,0], .05)
        np.testing.assert_allclose(perfect[:,1], 1.)
        np.testing.assert_allclose(perfect[:,2], .05)
        np.testing.assert_allclose(perfect[:,3], 1.)

    def test_weighted_roc_matches_explicit_group_replication(self):
        truth = np.tile(np.array([[0,0],[.5,0],[0,.5],[0,1],[2,0]], dtype=float), (3,1,1))
        scores = truth + np.random.default_rng(9).normal(0,.5,truth.shape)
        weights = np.array([[2,0,1]])
        actual = fl.matched_roc(scores, truth, 0, weights)
        expected = fl.matched_roc(scores[[0,0,2]], truth[[0,0,2]], 0, np.ones((1,3),int))
        np.testing.assert_allclose(actual, expected)

    def test_calibration_only_thresholds_and_window(self):
        original = rd.cases
        seen = []
        def guard(role, group):
            self.assertEqual(role, 'calibration')
            self.assertIn(group, rd.CALIBRATION)
            seen.append(group)
            return original(role, group)
        with patch.object(rd, 'CALIBRATION', rd.CALIBRATION[:2]), patch.object(rd,'cases',side_effect=guard):
            frozen = fl.calibrate({})
            self.assertEqual(seen, list(rd.CALIBRATION))
        self.assertIn(frozen['window'], pb.WINDOWS)
        for stats in frozen['calibration_metrics'].values():
            self.assertTrue((np.array(stats)[:,[3,4]] <= .05+1e-12).all())

    def test_collect_rejects_reserved_and_other_roles(self):
        with patch.object(rd,'cases') as generator:
            for role in ('test','holdout','train'):
                with self.assertRaisesRegex(ValueError, 'only calibration/development'):
                    fl.collect(role, {}, ())
            generator.assert_not_called()

    def test_actual_matched_fits_use_same_training_bytes(self):
        original = rd.cases
        seen = []
        def guard(role, group):
            self.assertEqual(role, 'train')
            self.assertIn(group, rd.TRAIN)
            self.assertNotIn(group, rd.RESERVED)
            seen.append(group)
            return original(role, group)
        with patch.object(rd,'cases',side_effect=guard):
            _, a = fl.fit(42,'l1')
            _, b = fl.fit(42,'feature')
        self.assertEqual(seen, [g for g,_ in da.schedule(42,fl.ARM)]*2)
        for key in ('initial_hash','schedule','input_hashes'):
            self.assertEqual(a[key],b[key])
        self.assertNotEqual(a['final_hash'],b['final_hash'])
        self.assertEqual(len(a['losses']), da.STEPS)
        self.assertTrue(np.isfinite(b['losses']).all())

    def test_evaluation_does_not_calibrate_or_mutate_frozen_thresholds(self):
        truth = np.stack([np.tile(rd.cases('development',g)[1], (3,1)) for g in rd.DEVELOPMENT[:2]])
        keys = ['zero','classical:5']+[f'{k}:{s}' for k in fl.LOSSES for s in da.SEEDS]
        thresholds = dict.fromkeys(keys,(1.,1.))
        frozen = {'model_hashes':{},'window':5,'thresholds':thresholds}
        values = {k:truth.copy() for k in keys}
        def fake_collect(role, models, windows):
            self.assertEqual(role,'development')
            return truth,values
        with patch.object(fl,'collect',side_effect=fake_collect), patch.object(fl,'_threshold',side_effect=AssertionError('retuning')):
            a = fl.evaluate({},frozen,draws=10)
            values['feature:42'] += 2
            b = fl.evaluate({},frozen,draws=10)
        self.assertEqual(frozen['thresholds'],dict.fromkeys(keys,(1.,1.)))
        self.assertEqual(a['methods']['zero'],b['methods']['zero'])
        self.assertNotEqual(a['methods']['feature'],b['methods']['feature'])
        self.assertAlmostEqual(b['methods']['feature']['A']['roc_directional_fpr']['mean'],.05)


if __name__ == '__main__':
    unittest.main()
