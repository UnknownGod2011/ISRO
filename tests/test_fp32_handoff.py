"""Independent numeric, geometry, work-count and integrity checks for the review package."""

import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from science import fp32_cost as cost, fp32_golden as gold, fp32_interface as fi
from science import projection_reuse as pr


class FP32GoldenTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.manifest, cls.arrays = gold.build_fixture()

    def test_geometry_and_projection_sites(self):
        tiles = self.manifest['tiles']
        self.assertEqual(len(tiles), 9)
        full, tail = tiles[2:4]
        self.assertEqual((tail['origin_yx'], tail['core_hw'], tail['input_hw']),
                         ([32, 608], [32, 6], [38, 12]))
        self.assertEqual(full['dense_projection_sites'] + tail['dense_projection_sites'], 3800)
        self.assertEqual(full['reuse_projection_sites'] + tail['reuse_projection_sites'], 3344)
        self.assertEqual(tiles[-1]['core_hw'], [1, 1])
        self.assertLess(max(max(t['max_abs_error_vs_oracle'].values()) for t in tiles), fi.ATOL)

    def test_mask_gap_and_fully_invalid_attention(self):
        samples = np.array([10., 20., 30., 40., 50.]).reshape(1, 1, 5)
        mask = np.array([True, True, False, True, True]).reshape(1, 1, 5)
        taps = gold.spectral(samples, mask, np.ones(5))
        np.testing.assert_array_equal(taps.reshape(-1), [30, 30, 0, 90, 90])
        arrays = self.arrays
        empty = ~arrays['case1.tile1.neighbor_mask'].any(axis=-1)
        self.assertTrue(empty.any())
        for stage in ('probabilities', 'mixed', 'fusion', 'correction'):
            self.assertFalse(arrays['case1.tile1.' + stage][empty].any())

    def test_signed_bypass_and_first_diff(self):
        a = self.arrays
        self.assertTrue(np.signbit(a['case4.tile0.restored'][0, 0, 103]))
        corr = a['case0.tile0.correction']
        self.assertLess(corr.min(), 0)
        self.assertGreater(corr.max(), 0)
        changed = corr.copy()
        changed[2, 3, 4] += .1
        with self.assertRaisesRegex(ValueError, r'correction HWC \(2, 3, 4\)'):
            gold.compare({'correction': corr}, {'correction': changed}, 'tile')

    def test_geometry_rejects_matching_bytes_at_wrong_origin(self):
        scene = torch.ones((1, 224, 8, 12))
        mask = torch.ones_like(scene, dtype=torch.bool)
        for right in ((0, 5, 4, 4), (1, 4, 4, 4), (0, 4, 3, 4)):
            with self.assertRaisesRegex(ValueError, 'horizontally adjacent'):
                pr.scene_pair_at(scene, mask, (0, 0, 4, 4), right)
        with self.assertRaisesRegex(ValueError, 'outside scene'):
            pr.scene_pair_at(scene, mask, (0, 6, 4, 4), (0, 10, 4, 4))

    def test_integrity_receipts_reject_tampering(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            archive = folder / 'fixture.npz'
            mask = np.ones((1, 1, 1), dtype='u1')
            np.savez(archive, mask=mask)
            manifest = {'version': gold.VERSION, 'npz_sha256': hashlib.sha256(archive.read_bytes()).hexdigest(),
                        'arrays': {'mask': fi.describe(mask)}}
            receipt = folder / 'manifest.json'
            receipt.write_text(json.dumps(manifest), encoding='utf-8')
            gold.verify_bundle(folder)
            np.savez(archive, mask=mask * 0)
            with self.assertRaisesRegex(ValueError, 'NPZ SHA-256'):
                gold.verify_bundle(folder)
            manifest['npz_sha256'] = hashlib.sha256(archive.read_bytes()).hexdigest()
            receipt.write_text(json.dumps(manifest), encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'array receipt differs: mask'):
                gold.verify_bundle(folder)


class FP32CostTests(unittest.TestCase):
    def test_parameter_and_convolution_mac_audit_uses_actual_modules(self):
        model = fi.fixture_model()
        weights = sum(p.numel() for n, p in model.named_parameters() if not n.endswith('.bias'))
        biases = sum(p.numel() for n, p in model.named_parameters() if n.endswith('.bias'))
        report = cost.run()
        self.assertEqual((report['weights'], report['biases']), (weights, biases))
        for h, w in ((32, 32), (32, 6), (1, 1)):
            actual = {}

            def count(name):
                def capture(module, _, out):
                    sites = out.numel() if module.weight.ndim == 1 else out[0, 0].numel()
                    actual[name] = sites * module.weight.numel()
                return capture

            handles = [module.register_forward_hook(count(name)) for name, module in model.named_children()]
            model(torch.ones((1, 224, h+6, w+6)))
            for handle in handles:
                handle.remove()
            actual.update(qk=h*w*72, av=h*w*72)
            self.assertEqual({row['operator']: row['macs'] for row in cost.operators(h, w)[0]}, actual)

    def test_only_projection_work_is_saved_and_memory_is_charged(self):
        dense = cost.tile(32, 6)
        reuse = cost.tile(32, 6, reuse=True)
        self.assertEqual(dense['macs']-reuse['macs'], 2*38*6*224*16)
        self.assertEqual(dense['traffic_bytes'], reuse['traffic_bytes'])
        self.assertEqual(cost.buffer('wide', 513, 73, copies=2)['ramb36e1'], 8)
        self.assertEqual(cost.row_transfer(3, 65, 8), 384)
        self.assertGreater(cost.buffers(32, 32, 'left_reuse')['ramb36e1'],
                           cost.buffers(32, 32, 'dense')['ramb36e1'])
