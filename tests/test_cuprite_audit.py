import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.io import savemat

from science import cuprite_audit as ca


class CupriteAuditTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / 'fixture.mat'
        savemat(self.path, {'X': np.zeros((3, 4, 5), dtype=np.int16),
                            'wavelength': np.arange(5, dtype=float),
                            'FWHM': np.ones(5), 'metadata': {'note': 'fixture'},
                            'other': np.ones((3, 4))}, do_compression=True)
        self.size = self.path.stat().st_size
        self.digest = hashlib.sha256(self.path.read_bytes()).hexdigest()

    def inspect(self, **kwargs):
        options = dict(expected_sha256=self.digest, expected_size=self.size)
        options.update(kwargs)
        return ca.inventory(self.path, **options)

    def test_inventory_metadata_only(self):
        result = self.inspect()
        self.assertEqual(result['observed_sha256'], self.digest)
        self.assertEqual(result['bytes'], self.size)
        self.assertTrue(result['checksum_verified'])
        self.assertEqual(result['three_dimensional_numeric_candidates'],
                         [{'name': 'X', 'shape': [3, 4, 5], 'matlab_class': 'int16'}])
        self.assertEqual(result['calibration_name_candidates']['wavelength_centers'], ['wavelength'])
        self.assertEqual(result['calibration_name_candidates']['bandpass'], ['FWHM'])
        self.assertEqual(result['calibration_name_candidates']['wavelength_units'], [])
        self.assertEqual(result['calibration_name_candidates']['acquisition'], ['metadata'])
        for key in ('calibration_verified', 'flight_match_verified', 'labels_assigned', 'redistribution_authorized'):
            self.assertFalse(result[key])
        for row in result['top_level_variables']:
            self.assertEqual(set(row), {'name', 'shape', 'matlab_class'})

    def test_wrong_size_rejected_before_parser(self):
        with patch.object(ca, 'whosmat') as parse:
            with self.assertRaisesRegex(ValueError, 'size mismatch'):
                self.inspect(expected_size=self.size+1)
            parse.assert_not_called()

    def test_same_size_wrong_hash_rejected_before_parser(self):
        with patch.object(ca, 'whosmat') as parse:
            with self.assertRaisesRegex(ValueError, 'SHA-256 mismatch'):
                self.inspect(expected_sha256='0'*64)
            parse.assert_not_called()

    def test_pinned_defaults_reject_fixture(self):
        with self.assertRaisesRegex(ValueError, 'size mismatch'):
            ca.inventory(self.path)

    def test_pointer_is_not_dataset(self):
        self.path.write_text('version https://git-lfs.github.com/spec/v1\noid sha256:'+ca.SHA256+'\nsize '+str(ca.SIZE)+'\n')
        with patch.object(ca, 'whosmat') as parse:
            with self.assertRaisesRegex(ValueError, 'size mismatch'):
                ca.inventory(self.path)
            parse.assert_not_called()

    def test_bad_expected_metadata(self):
        for kwargs in ({'expected_sha256': 'bad'}, {'expected_size': -1}, {'expected_size': True}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                self.inspect(**kwargs)


if __name__ == '__main__':
    unittest.main()
