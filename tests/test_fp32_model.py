import unittest
from unittest.mock import patch

import torch

from science.fp32_model import SignedResidualFP32, SpectralTaps
from science import fp32_smoke


class FP32Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.manual_seed(9)

    def test_default_tile_shape_and_weight_count(self):
        model = SignedResidualFP32()
        x = torch.rand(1, 224, 38, 38)
        out, correction = model(x, return_correction=True)
        self.assertEqual(out.shape, (1, 224, 32, 32))
        self.assertEqual(correction.shape, out.shape)
        self.assertEqual(sum(p.numel() for n,p in model.named_parameters() if not n.endswith('bias')), 11816)
        self.assertTrue(torch.equal(out, x[:, :, 3:-3, 3:-3]))
        self.assertEqual(torch.count_nonzero(correction), 0)

    def test_signed_residual_identity_and_mask(self):
        model = SignedResidualFP32(bands=4, features=4, attention=2)
        x = torch.rand(2, 4, 9, 11)
        mask = torch.tensor([True, True, False, True])
        with torch.no_grad():
            model.decoder.bias.copy_(torch.tensor([.1, -.1, .3, 0.]))
        out, corr = model(x, mask, return_correction=True)
        torch.testing.assert_close(out, x[:, :, 3:-3, 3:-3] + corr)
        self.assertTrue((corr[:, 0] > 0).all())
        self.assertTrue((corr[:, 1] < 0).all())
        self.assertTrue((corr[:, 2:] == 0).all())
        with torch.no_grad():
            model.decoder.bias.zero_()
        self.assertTrue(torch.equal(model(x, mask), x[:, :, 3:-3, 3:-3]))

    def test_finite_gradients_nonzero_through_attention(self):
        model = SignedResidualFP32(bands=6, features=4, attention=3)
        # Move off the zero head so the entire graph receives gradient signal.
        with torch.no_grad():
            model.decoder.weight.normal_(0, .1)
        x = torch.rand(2, 6, 10, 11, requires_grad=True)
        loss = model(x).square().mean()
        loss.backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        for name,p in model.named_parameters():
            with self.subTest(name=name):
                self.assertIsNotNone(p.grad)
                self.assertTrue(torch.isfinite(p.grad).all())
        self.assertGreater(model.v.weight.grad.abs().sum().item(), 0.)

    def test_fully_invalid_neighborhood_is_finite_and_identity(self):
        model = SignedResidualFP32(bands=4, features=4, attention=2)
        x = torch.rand(1, 4, 9, 9, requires_grad=True)
        mask = torch.zeros_like(x, dtype=torch.bool)
        out, correction = model(x, mask, return_correction=True)
        self.assertTrue(torch.equal(out, x[:, :, 3:-3, 3:-3]))
        self.assertTrue((correction == 0).all())
        out.sum().backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))

    def test_spectral_taps_do_not_cross_invalid_gap(self):
        taps = SpectralTaps(5)
        with torch.no_grad():
            taps.weight.fill_(1.)
        x = torch.tensor([1., 2., 100., 4., 5.]).view(1, 5, 1, 1)
        mask = torch.tensor([True, True, False, True, True]).view_as(x)
        torch.testing.assert_close(taps(x, mask).flatten(), torch.tensor([3., 3., 0., 9., 9.]))

    def test_halo_crop_matches_larger_window(self):
        model = SignedResidualFP32(bands=5, features=4, attention=3)
        with torch.no_grad():
            model.decoder.weight.normal_(0, .1)
        x = torch.rand(1, 5, 13, 14)
        mask = torch.rand_like(x) > .2
        full = model(x, mask)
        tile = model(x[:, :, 2:11, 3:13], mask[:, :, 2:11, 3:13])
        torch.testing.assert_close(tile, full[:, :, 2:5, 3:7], atol=1e-6, rtol=1e-6)

    def test_reject_invalid_input_contract(self):
        model = SignedResidualFP32(bands=4, features=4, attention=2)
        x = torch.ones(1, 4, 9, 9)
        for bad in (x.double(), x[:, :, :6], x[:, :3], x * float('nan')):
            with self.assertRaises(ValueError):
                model(bad)
        with self.assertRaises(ValueError):
            model(x, torch.ones(4))

    def test_fit_updates_without_accessing_holdout(self):
        # Real training smoke is run separately at the default full tile size.
        # Here observe group access directly and verify all training steps update.
        called = []
        original = fp32_smoke.make_tile
        def guarded(seed, group):
            self.assertIn(group, fp32_smoke.TRAIN_GROUPS)
            called.append(group)
            return original(seed, group)
        with patch.object(fp32_smoke, 'make_tile', side_effect=guarded), patch.object(fp32_smoke, 'STEPS', 2):
            model, report = fp32_smoke.fit(11)
        self.assertEqual(called, list(fp32_smoke.TRAIN_GROUPS))
        self.assertEqual(len(report['step_losses']), 2)
        self.assertNotEqual(report['initial_state_sha256'], report['final_state_sha256'])
        self.assertTrue(all(torch.isfinite(p).all() for p in model.parameters()))


if __name__ == '__main__':
    unittest.main()
