import unittest
from unittest.mock import patch

import torch

from science import fp32_interface as fi
from science import projection_reuse as pr


class ProjectionReuseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        cls.report = pr.run()

    def test_equivalence_in_both_cases(self):
        self.assertEqual(self.report['interface'], fi.VERSION)
        self.assertEqual(self.report['int8_status'], 'HOLD')
        self.assertFalse(self.report['reserved_holdout_accessed'])
        for case in self.report['cases'].values():
            self.assertTrue(case['equivalent'])
            self.assertIsNone(case['first_mismatch'])
            self.assertEqual(len(case['max_abs_error_by_tile']), 2)
            for row in case['max_abs_error_by_tile']:
                self.assertEqual(set(row), set(pr.STAGES))
                self.assertLessEqual(max(row.values()), fi.ATOL)

    def test_actual_conv_input_sizes_and_counts(self):
        for case in self.report['cases'].values():
            self.assertEqual(case['dense_sites'], 4940)
            self.assertEqual(case['reuse_sites'], 4484)
            self.assertEqual(case['saved_sites'], 456)
            self.assertAlmostEqual(case['saved_fraction'], 456/4940)
            self.assertEqual(case['dense_conv_invocations'], 4)
            self.assertEqual(case['reuse_conv_invocations'], 4)
            for branch in case['projection_trace'].values():
                self.assertEqual([c['shape_bchw'] for c in branch['dense_calls']],
                                 [[1,224,38,38], [1,224,38,27]])
                self.assertEqual([c['shape_bchw'] for c in branch['reuse_calls']],
                                 [[1,224,38,38], [1,224,38,21]])
                self.assertEqual(branch['saved_sites'], 228)

    def test_dense_matches_unwrapped_versioned_reference(self):
        _, arrays = fi.build_fixture()
        dense, _ = pr.schedule(pr.scene_pair(), False)
        for i, row in enumerate(dense):
            for name in ('fine_projection', 'coarse_projection', 'fusion', 'correction', 'restored'):
                expected = torch.from_numpy(arrays[f'tile{i}.expected_{name}'])
                actual = torch.from_numpy(fi.bip(row[name]))
                torch.testing.assert_close(actual, expected, atol=fi.ATOL, rtol=fi.RTOL)

    def test_invalid_neighborhoods_and_signed_bypass(self):
        pair = pr.scene_pair(True)
        outputs, _ = pr.schedule(pair, True)
        for (x, mask), row in zip(pair, outputs):
            core = x[:,:,3:-3,3:-3]
            valid = mask[:,:,3:-3,3:-3]
            self.assertTrue(torch.equal(row['restored'][~valid], core[~valid]))
            self.assertEqual(torch.count_nonzero(row['correction'][~valid]), 0)
            self.assertTrue((row['correction'] > 0).any())
            self.assertTrue((row['correction'] < 0).any())
            # Fully invalid 3x3 coarse-neighbor windows occur across the seam.
            pixel = mask.any(dim=1, keepdim=True)[:,:,2:-2,2:-2]
            none = ~torch.nn.functional.unfold(pixel.float(), 3).bool().any(dim=1)
            none = none.reshape(1, 1, *core.shape[-2:])
            self.assertTrue(none.any())
            self.assertEqual(torch.count_nonzero(row['fusion'][none.expand_as(row['fusion'])]), 0)

    def test_changed_samples_or_masks_rejected_before_reuse(self):
        for kind in ('mask', 'sample'):
            pair = pr.scene_pair()
            x, mask = pair[1]
            if kind == 'mask':
                mask[...,0] = ~mask[...,0]
            else:
                x[...,0] += .1
            with self.assertRaisesRegex(ValueError, kind+' overlap differs'):
                pr.schedule(pair, True)

    def test_spectral_cache_guard_and_scope(self):
        model = fi.fixture_model()
        p = pr.ProjectionProbe(model.project_fine, True)
        left = torch.ones(1,224,2,8)
        right = torch.ones(1,224,2,7)
        with torch.inference_mode():
            p(left)
            bad = right.clone()
            bad[...,0] += 1
            with self.assertRaisesRegex(ValueError, 'spectral projection overlap differs'):
                p(bad)
            self.assertEqual(len(p.calls), 1)
            p(right)
            self.assertEqual(p.calls[1]['sites'], 2)
            with self.assertRaisesRegex(ValueError, 'one left/right'):
                p(right)

    def test_first_mismatch_reports_location_and_nonfinite(self):
        dense, _ = pr.schedule(pr.scene_pair(), False)
        reused = [{k:v.clone() for k,v in row.items()} for row in dense]
        reused[1]['coarse_full_projection'][0,2,3,4] += .01
        reused[1]['restored'][0,0,0,0] += .1
        r = pr.compare(dense, reused)
        self.assertFalse(r['equivalent'])
        self.assertEqual(r['first_mismatch']['tile'], 1)
        self.assertEqual(r['first_mismatch']['stage'], 'coarse_full_projection')
        self.assertEqual(r['first_mismatch']['index_bchw'], [0,2,3,4])
        reused[0]['fine_full_projection'][0,0,0,0] = float('nan')
        r = pr.compare(dense, reused)
        self.assertEqual(r['first_mismatch']['reason'], 'nonfinite')
        self.assertIsNone(r['first_mismatch']['reuse'])

    def test_version_guard_and_reproducibility(self):
        with patch.object(fi, 'MODEL_BLOB', '0'*40):
            with self.assertRaisesRegex(ValueError, 'model source changed'):
                pr.run()
        self.assertEqual(self.report, pr.run())


if __name__ == '__main__':
    unittest.main()
