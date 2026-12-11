import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from scipy.signal import savgol_filter

from science import cuprite_pilot as cp


class CupritePilotTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.manifest = cp.fixture(self.root/'fixture')
        self.config = json.loads(self.manifest.read_text())

    def update(self, **changes):
        self.config.update(changes)
        cp.write_json(self.manifest, self.config)

    def test_fixture_cli_and_repeat(self):
        a, b = self.root/'first.json', self.root/'second.json'
        subprocess.run([sys.executable, '-m', 'science.cuprite_pilot', '--fixture-dir',
                        str(self.root/'cli-fixture'), '--output', str(a)], check=True)
        subprocess.run([sys.executable, '-m', 'science.cuprite_pilot', '--manifest',
                        str(self.root/'cli-fixture'/'manifest.json'), '--output', str(b)], check=True)
        self.assertEqual(a.read_bytes(), b.read_bytes())
        self.assertEqual(json.loads(a.read_text())['kind'], 'synthetic_fixture')

    def test_exact_coverage_and_independent_paired_oracle(self):
        r = cp.run(self.manifest)
        c = r['coverage']
        self.assertEqual((c['pixels'], c['complete_pixels'], c['excluded_incomplete'],
                          c['excluded_raw_continuum'], c['common_pixels']), (36,33,3,1,32))
        self.assertEqual((c['globally_valid_bands'], c['valid_samples_all_bands'],
                          c['valid_samples_selected'], c['total_samples_selected']), (25,873,873,900))
        eligible = np.ones(36, dtype='u1')
        eligible[[0,1,2,6]] = 0
        self.assertEqual(c['common_mask_sha256'], hashlib.sha256(eligible.tobytes()).hexdigest())
        x = np.fromfile(self.manifest.parent/'tiny.bip', dtype='>i2').reshape(36,26)[eligible.astype(bool),:25]/10000.
        mean = x.mean(axis=0)
        u,s,v = np.linalg.svd(x-mean, full_matrices=False)
        oracle = {'raw': x, 'savitzky_golay': savgol_filter(x,21,2,axis=1,mode='mirror'),
                  'pca': mean + (u[:,:3]*s[:3]) @ v[:3]}
        for name, (l,p,h) in self.config['probes'].items():
            depths = {k: 100*(1-v[:,p]/((v[:,l]+v[:,h])/2)) for k,v in oracle.items()}
            for k, d in depths.items():
                self.assertEqual(r['probes'][name]['depth_pp'][k]['n'],32)
                self.assertAlmostEqual(r['probes'][name]['depth_pp'][k]['mean_pp'],d.mean(),places=10)
            for a,b in (('savitzky_golay','raw'),('pca','raw'),('pca','savitzky_golay')):
                q = r['probes'][name]['paired_shift_pp'][f'{a}_minus_{b}']
                self.assertEqual(q['n'],32)
                self.assertAlmostEqual(q['mean_pp'],(depths[a]-depths[b]).mean(),places=10)
                self.assertAlmostEqual(q['mean_abs_pp'],abs(depths[a]-depths[b]).mean(),places=10)
        self.assertFalse(r['reserved_holdout_accessed'])
        self.assertEqual(r['int8_status'],'HOLD')

    def test_corrupted_hash_rejected_before_reader(self):
        for key in ('header','raster'):
            with self.subTest(key=key):
                original = self.config[key]['sha256']
                self.config[key]['sha256'] = '0'*64
                self.update()
                with patch.object(cp,'open_aviris_reflectance') as reader:
                    with self.assertRaisesRegex(ValueError,'SHA-256 mismatch'):
                        cp.run(self.manifest)
                    reader.assert_not_called()
                self.config[key]['sha256'] = original

    def test_bad_band_bounds_role_and_probes_rejected(self):
        for key, value in (('bands_half_open',[0,26]),('region_yxhw',[0,0,7,6]),
                           ('probes',{'bad':[3,3,11]}),('role','test')):
            with self.subTest(key=key):
                original = self.config[key]
                self.update(**{key:value})
                with self.assertRaises(ValueError):
                    cp.run(self.manifest)
                self.update(**{key:original})

    def test_missing_calibration_metadata_rejected_even_with_matching_hash(self):
        h = self.manifest.parent/'tiny.hdr'
        h.write_text('\n'.join(line for line in h.read_text().splitlines() if not line.startswith('fwhm'))+'\n')
        self.config['header']['sha256'] = cp.file_sha256(h)
        self.update()
        with self.assertRaisesRegex(ValueError,'missing metadata: fwhm'):
            cp.run(self.manifest)

    def test_invalid_method_output_does_not_change_population(self):
        for bad in (float('nan'), -1., 0.):
            def invalid(x):
                result = x.copy()
                result[0,[3,11]] = bad
                return result
            with patch.object(cp,'pca',side_effect=invalid):
                with self.assertRaisesRegex(ValueError,'no selective dropping'):
                    cp.run(self.manifest)

    def test_fixture_cannot_be_rebranded_and_output_cannot_overwrite(self):
        with self.assertRaisesRegex(ValueError,'overwrite'):
            cp.run(self.manifest, self.manifest)
        self.update(kind='cuprite_1997_scene03',acquisition_id=cp.FLIGHT)
        with self.assertRaisesRegex(ValueError,'native scene-03 identity/hash'):
            cp.run(self.manifest)


if __name__ == '__main__':
    unittest.main()
