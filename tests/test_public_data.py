import tempfile
import unittest
from pathlib import Path

import numpy as np

from science.public_data import (file_sha256, load_usgs_v7, matched_reference,
                                 open_aviris_reflectance, read_envi_header)


class PublicDataTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.header = self.root / 'cube.hdr'
        self.raster = self.root / 'cube.rfl'
        self.cube = np.arange(24, dtype=np.int16).reshape(2, 3, 4) + 100
        self.cube[0, 1, 0] = -9999

    def write_scene(self, interleave='bip', byte_order=0, offset=8):
        self.header.write_text(f'''ENVI
; sample fixture only
samples = 3
lines = 2
bands = 4
header offset = {offset}
data type = 2
byte order = {byte_order}
interleave = {interleave}
wavelength units = Nanometers
wavelength = {{2150, 2160,
 2170, 2180}}
fwhm = {{10,10,10,10}}
bbl = {{1,0,1,1}}
reflectance scale factor = 10000
data ignore value = -9999
''')
        axes = {'bip': (0, 1, 2), 'bil': (0, 2, 1), 'bsq': (2, 0, 1)}[interleave]
        dtype = '>i2' if byte_order else '<i2'
        self.raster.write_bytes(b'0' * offset + self.cube.transpose(axes).astype(dtype).tobytes())

    def open_scene(self):
        return open_aviris_reflectance(self.header, self.raster,
                                       acquisition_id='synthetic-fixture',
                                       source_url='fixture', metadata_source='fixture')

    def write_spectrum(self, values='0.1\n-1.23e34\n0.3\n0.4',
                       w='2.15\n2.16\n2.17\n2.18', f='0.01\n0.01\n0.01\n0.01'):
        paths = [self.root / f's07_AV97_{key}.txt' for key in ('sample', 'wave', 'fwhm')]
        for path, title, text in zip(paths, ('Sample fixture', 'Wavelengths', 'Bandpass'), (values,w,f)):
            path.write_text(title + '\n' + text + '\n')
        return paths

    def spectrum(self, paths=None):
        return load_usgs_v7(*(paths or self.write_spectrum()), sample_id='fixture',
                            variant='s07_AV97', wavelength_unit='microns')

    def test_layouts_endian_offset_and_window(self):
        for layout in ('bip', 'bil', 'bsq'):
            for order in (0, 1):
                with self.subTest(layout=layout, byte_order=order):
                    self.write_scene(layout, order)
                    scene = self.open_scene()
                    np.testing.assert_array_equal(scene.raw, self.cube)
                    values, valid = scene.read(slice(0,1), slice(1,3))
                    self.assertEqual(values.shape, (1,2,4))
                    self.assertFalse(valid[0,0,0])
                    self.assertTrue(np.isnan(values[0,0,0]))
                    self.assertFalse(valid[...,1].any())
                    self.assertAlmostEqual(values[0,1,2], self.cube[0,2,2]/10000)
                    self.assertFalse(scene.raw.flags.writeable)
                    np.testing.assert_allclose(scene.wavelengths_um, [2.15,2.16,2.17,2.18])
                    self.assertEqual(scene.raster_sha256, file_sha256(self.raster))

    def test_no_guessed_calibration(self):
        for field in ('reflectance scale factor', 'fwhm', 'bbl', 'wavelength units'):
            self.write_scene()
            self.header.write_text('\n'.join(line for line in self.header.read_text().splitlines()
                                              if not line.startswith(field + ' =')))
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, 'missing metadata'):
                self.open_scene()

    def test_reject_gain_and_offset(self):
        self.write_scene()
        with self.header.open('a') as stream:
            stream.write('data offset values = {1,1,1,1}\n')
        with self.assertRaisesRegex(ValueError, 'gain/offset'):
            self.open_scene()

    def test_raster_size_mismatch(self):
        self.write_scene()
        self.raster.write_bytes(self.raster.read_bytes()[:-1])
        with self.assertRaisesRegex(ValueError, 'byte count'):
            self.open_scene()

    def test_header_duplicate_and_unclosed(self):
        for content in ('ENVI\nbands=1\nbands=2\n', 'ENVI\nwavelength={1,2\n'):
            self.header.write_text(content)
            with self.assertRaises(ValueError):
                read_envi_header(self.header)

    def test_usgs_missing_values_and_grid(self):
        self.write_scene()
        scene, ref = self.open_scene(), self.spectrum()
        values, valid = matched_reference(scene, ref, tolerance_um=1e-9)
        np.testing.assert_array_equal(valid, [True,False,True,True])
        np.testing.assert_allclose(values, [0.1,np.nan,0.3,0.4], equal_nan=True)
        self.assertEqual(len(ref.sha256), 3)
        self.assertFalse(ref.reflectance.flags.writeable)

    def test_usgs_mismatched_lengths_and_variants(self):
        with self.assertRaisesRegex(ValueError, 'length'):
            self.spectrum(self.write_spectrum(values='0.2\n0.3'))
        paths = self.write_spectrum()
        paths[1] = paths[1].rename(self.root / 's07_AV95_wave.txt')
        with self.assertRaisesRegex(ValueError, 'variant'):
            self.spectrum(paths)

    def test_equal_length_is_not_calibration_match(self):
        self.write_scene()
        scene = self.open_scene()
        for kw in ({'w':'2.15\n2.165\n2.17\n2.18'}, {'f':'0.01\n0.01\n0.02\n0.01'}):
            ref = self.spectrum(self.write_spectrum(**kw))
            with self.assertRaisesRegex(ValueError, 'grid/response mismatch'):
                matched_reference(scene, ref, tolerance_um=1e-6)

    def test_malformed_usgs_numeric_rows(self):
        with self.assertRaises(ValueError):
            self.spectrum(self.write_spectrum(values='0.1 0.2\n0.3\n0.4'))

    def test_no_label_attachment_api(self):
        self.write_scene()
        with self.assertRaises(TypeError):
            open_aviris_reflectance(self.header, self.raster, acquisition_id='1997',
                                    source_url='fixture', metadata_source='fixture',
                                    labels='1995_map')


if __name__ == '__main__':
    unittest.main()
