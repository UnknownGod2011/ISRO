import unittest
from unittest.mock import patch

import numpy as np
import torch

from science import fp32_interface as fi


class FP32InterfaceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        cls.scene, cls.mask = fi.fixture_scene()
        cls.manifest, cls.arrays = fi.build_fixture()

    def test_layout_and_word_counts(self):
        a = self.arrays
        for i, w in enumerate((32, 21)):
            d = self.manifest['tiles'][i]
            p = f'tile{i}.'
            self.assertEqual(a[p+'input'].shape, (38,w+6,224))
            self.assertEqual(a[p+'expected_restored'].shape, (32,w,224))
            self.assertEqual(a[p+'input'].dtype.str, '<f4')
            self.assertEqual(a[p+'input_mask'].dtype.str, '|u1')
            self.assertEqual(d['input_words'], a[p+'input'].size)
            self.assertEqual(d['output_words'], a[p+'expected_restored'].size)
            self.assertEqual(a[p+'expected_fusion'].shape, (32,w,16))
            for name in ('fine_projection','coarse_projection'):
                self.assertEqual(a[p+'expected_'+name].shape, (32,w,16))
            self.assertTrue(a[p+'input'].flags.c_contiguous)

    def test_real_overlap_and_no_internal_padding(self):
        a,b = (self.arrays[f'tile{i}.input'] for i in range(2))
        np.testing.assert_array_equal(a[:, -6:], b[:, :6])
        m,n = (self.arrays[f'tile{i}.input_mask'] for i in range(2))
        np.testing.assert_array_equal(m[:, -6:], n[:, :6])
        self.assertEqual(self.manifest['tiles'][0]['scene_edge_padding_tblr'], [3,3,3,0])
        self.assertEqual(self.manifest['tiles'][1]['scene_edge_padding_tblr'], [3,3,0,3])
        np.testing.assert_array_equal(b[3:-3, :3], self.arrays['scene'][:,29:32])

    def test_clipped_edge_replicates_samples_and_mask(self):
        x,m = fi.extract(self.scene, self.mask, (0,32), (32,21))
        for a in (x,m):
            self.assertTrue(torch.equal(a[:,:,:3], a[:,:,3:4].expand_as(a[:,:,:3])))
            self.assertTrue(torch.equal(a[:,:,-3:], a[:,:,-4:-3].expand_as(a[:,:,-3:])))
            self.assertTrue(torch.equal(a[:,:,:,-3:], a[:,:,:,-4:-3].expand_as(a[:,:,:,-3:])))
        with self.assertRaises(ValueError):
            fi.extract(self.scene,self.mask,(0,32),(32,32))

    def test_nontrivial_seam_and_full_reference(self):
        for d in self.manifest['tiles']:
            self.assertLessEqual(max(d['max_abs_error_vs_full'].values()), 1e-6)
        corr = np.concatenate([self.arrays[f'tile{i}.expected_correction'] for i in range(2)], axis=1)
        self.assertTrue((corr[:,30:34] > 0).any())
        self.assertTrue((corr[:,30:34] < 0).any())
        self.assertGreater(float(np.ptp(corr[:,30:34,0])), 1e-6)
        # A wrong internal edge replication must be detectably different.
        model = fi.fixture_model()
        bad, valid = fi.extract(self.scene[:,:,:,:32], self.mask[:,:,:,:32], (0,0), (32,32))
        result = fi.bip(fi.trace(model,bad,valid)['restored'])
        expected = self.arrays['tile0.expected_restored']
        self.assertGreater(float(np.max(np.abs(result[:,-3:]-expected[:,-3:]))), 1e-6)

    def test_signed_addback_and_invalid_mask(self):
        a = self.arrays
        for i in range(2):
            p = f'tile{i}.'
            valid = a[p+'output_mask'].astype(bool)
            core = a[p+'input'][3:-3,3:-3]
            r,c = a[p+'expected_restored'],a[p+'expected_correction']
            np.testing.assert_allclose(r, core+c, atol=fi.ATOL, rtol=fi.RTOL)
            np.testing.assert_array_equal(r[~valid],core[~valid])
            np.testing.assert_array_equal(c[~valid],0.)
        self.assertFalse(a['scene_mask'][25,45].any())

    def test_zero_head_identity_on_both_tiles(self):
        model = fi.fixture_model()
        with torch.no_grad():
            model.decoder.weight.zero_()
            model.decoder.bias.zero_()
        for d in self.manifest['tiles']:
            x,m = fi.extract(self.scene,self.mask,d['origin_yx'],d['core_hw'])
            out = fi.trace(model,x,m)
            self.assertTrue(torch.equal(out['restored'],x[:,:,3:-3,3:-3]))
            self.assertEqual(torch.count_nonzero(out['correction']),0)

    def test_changed_source_version_rejected(self):
        with patch.object(fi, 'MODEL_BLOB', '0'*40), self.assertRaisesRegex(ValueError, 'model source changed'):
            fi.build_fixture()

    def test_reproducible_payload_manifest(self):
        m,a = fi.build_fixture()
        self.assertEqual(self.manifest,m)
        self.assertEqual(set(self.arrays),set(a))
        for k,v in a.items():
            self.assertEqual(m['arrays'][k],fi.describe(v))
            np.testing.assert_array_equal(v,self.arrays[k])
        self.assertFalse(m['reserved_holdout_accessed'])
        self.assertEqual(m['int8_status'],'HOLD')


if __name__ == '__main__':
    unittest.main()
