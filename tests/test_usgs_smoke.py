import hashlib
import tempfile
import unittest
from pathlib import Path

from science.usgs_smoke import inspect_records


class USGSSmokeTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.paths = tuple(self.root / ('s07_AV97_' + name + '.txt')
                           for name in ('Kaolinite_KGa-1_fixture', 'Wavelengths_fixture', 'Bandpass_fixture'))
        self.write_records()

    def write_records(self, count=224, valid=True):
        values = [0.4] * count if valid else [-1.23e34] * count
        if valid:
            values[3] = -1.23e34
        for path, title, data in zip(self.paths, ('Kaolinite KGa-1 fixture', 'Wavelengths fixture nm', 'Bandpass fixture nm'),
                                     (values, [400 + 9*i for i in range(count)], [10]*count)):
            path.write_text(title + '\n' + '\n'.join(map(str, data)) + '\n', encoding='utf-8')

    def inspect(self, paths=None, **kwargs):
        options = {'sample_id': 'KGa-1', 'wavelength_unit': 'nm', 'unit_evidence': 'synthetic fixture titles only'}
        options.update(kwargs)
        return inspect_records(*(paths or self.paths), **options)

    def test_expected_count_units_masks_and_file_hashes(self):
        result = self.inspect()
        self.assertEqual(result['observed_channel_count'], 224)
        self.assertEqual(result['valid_reflectance_channels'], 223)
        self.assertEqual(result['masked_reflectance_channels'], 1)
        self.assertEqual(result['wavelength_range_um'][0], 0.4)
        self.assertEqual(result['fwhm_range_um'], [0.01, 0.01])
        self.assertEqual(result['source_wavelength_fwhm_unit'], 'nm')
        self.assertFalse(result['flight_match_verified'])
        self.assertFalse(result['source_authenticated'])
        for row, path in zip(result['records'], self.paths):
            self.assertEqual(row['sha256'], hashlib.sha256(path.read_bytes()).hexdigest())
            self.assertEqual(row['bytes'], path.stat().st_size)

    def test_equal_but_wrong_channel_counts(self):
        self.write_records(count=223)
        with self.assertRaisesRegex(ValueError, '224 channels'):
            self.inspect()

    def test_swapped_calibration_roles(self):
        with self.assertRaisesRegex(ValueError, 'record roles'):
            self.inspect((self.paths[0], self.paths[2], self.paths[1]))

    def test_wrong_variant(self):
        bad = self.paths[1].rename(self.root / 's07_AV95_Wavelengths.txt')
        with self.assertRaisesRegex(ValueError, 'variant mismatch'):
            self.inspect((self.paths[0], bad, self.paths[2]))

    def test_wrong_specimen(self):
        with self.assertRaisesRegex(ValueError, 'sample identifier'):
            self.inspect(sample_id='GDS82')

    def test_missing_unit_evidence(self):
        with self.assertRaisesRegex(ValueError, 'supporting evidence'):
            self.inspect(unit_evidence=' ')

    def test_no_usable_reflectance(self):
        self.write_records(valid=False)
        with self.assertRaisesRegex(ValueError, 'no valid reflectance'):
            self.inspect()


if __name__ == '__main__':
    unittest.main()
