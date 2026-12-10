"""Runtime-clipped FP32 pairs, not an integer wire or scene calibration test."""
import unittest

import numpy as np
import torch
from torch.nn import functional as F

from science import fp32_interface as fi
from science import projection_reuse as pr

# Scene H/W, row origin, left origin, core height, left/right core widths.
CASES = {
    'tail6': (32, 614, 0, 576, 32, 32, 6),
    'bottom_tail6': (37, 614, 32, 576, 5, 32, 6),
    'one_pixel_corner': (33, 33, 32, 0, 1, 32, 1),
    'both_narrow': (3, 5, 0, 0, 3, 2, 3),
}


def scene_for(spec):
    H, W, y0, x0, h, left, right = spec
    c, y, x = np.ogrid[:fi.BANDS, :H, :W]
    scene = (.25 + .001*c + .002*y + .0003*x + .007*((c+2*y+3*x)%7)).astype(np.float32)
    seam = x0 + left
    scene[:, y0, seam-1] += .17
    scene[:, y0, seam] -= .12
    mask = np.ones_like(scene, dtype=bool)
    mask[70:73] = False
    mask[100:112, -2:, -1] = False
    mask[140:146, 0, :] = False
    mask[150:156, -1, :] = False
    mask[:, y0+h//3:y0+max(h//3+1, 2*h//3), max(0, seam-2):seam+2] = False
    mask[:, -2:, -2:] = False
    scene[~mask] = -.375
    return torch.from_numpy(scene[None]), torch.from_numpy(mask[None])


def reference_extract(scene, mask, origin, core):
    """Independent global-coordinate oracle, not fi.extract or tile-local pad."""
    y, x = origin
    h, w = core
    H, W = scene.shape[-2:]
    iy = [min(H-1, max(0, i)) for i in range(y-3, y+h+3)]
    ix = [min(W-1, max(0, i)) for i in range(x-3, x+w+3)]
    return tuple(t[:, :, iy, :][:, :, :, ix].contiguous() for t in (scene, mask))


def observe(spec):
    H, W, y, x, h, left, right = spec
    scene, mask = scene_for(spec)
    cores = [((y, x), (h, left)), ((y, x+left), (h, right))]
    pair = [fi.extract(scene, mask, origin, core) for origin, core in cores]
    expected = [reference_extract(scene, mask, origin, core) for origin, core in cores]
    dense, calls_d = pr.schedule(pair, False)
    reused, calls_r = pr.schedule(pair, True)
    reference = fi.trace(fi.fixture_model(), *reference_extract(scene, mask, (y, x), (h, left+right)))
    return pair, expected, dense, reused, calls_d, calls_r, reference


class ClippedProjectionReuseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fi.check_model_source()
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        cls.observations = {name: observe(spec) for name, spec in CASES.items()}

    def test_clipped_parity_and_larger_reference(self):
        for name, spec in CASES.items():
            with self.subTest(case=name):
                _, _, dense, reused, _, _, reference = self.observations[name]
                report = pr.compare(dense, reused)
                self.assertTrue(report['equivalent'], report['first_mismatch'])
                self.assertIsNone(report['first_mismatch'])
                h, left, right = spec[-3:]
                for outputs in (dense, reused):
                    for i, (start, width) in enumerate(((0, left), (left, right))):
                        self.assertEqual(outputs[i]['restored'].shape, (1, fi.BANDS, h, width))
                        for stage, full in reference.items():
                            torch.testing.assert_close(outputs[i][stage], full[..., start:start+width],
                                                       atol=fi.ATOL, rtol=fi.RTOL)

    def test_global_samples_and_masks_including_replicated_halos(self):
        for name in CASES:
            with self.subTest(case=name):
                pair, expected, *_ = self.observations[name]
                for actual, oracle in zip(pair, expected):
                    for a, b in zip(actual, oracle):
                        self.assertTrue(torch.equal(a, b))
                for a, b in zip(pair[0], pair[1]):
                    self.assertTrue(torch.equal(a[..., -6:], b[..., :6]))
                for t in pair[1]:
                    # Every case ends at the true right and bottom scene edges.
                    self.assertTrue(torch.equal(t[..., -3:], t[..., -4:-3].expand_as(t[..., -3:])))
                    self.assertTrue(torch.equal(t[:, :, -3:], t[:, :, -4:-3].expand_as(t[:, :, -3:])))
                # At least one valid and one invalid sample in the right-edge mask.
                edge = pair[1][1][..., -1]
                self.assertTrue(edge.any())
                self.assertFalse(edge.all())

    def test_actual_projection_shapes_and_counts(self):
        for name, spec in CASES.items():
            with self.subTest(case=name):
                _, _, _, _, dense, reused, _ = self.observations[name]
                h, left, right = spec[-3:]
                H = h + 6
                for branch in pr.BRANCHES:
                    self.assertEqual(dense[branch], [
                        {'shape_bchw': [1, 224, H, left+6], 'sites': H*(left+6)},
                        {'shape_bchw': [1, 224, H, right+6], 'sites': H*(right+6)}])
                    self.assertEqual(reused[branch], [
                        {'shape_bchw': [1, 224, H, left+6], 'sites': H*(left+6)},
                        {'shape_bchw': [1, 224, H, right], 'sites': H*right}])
                self.assertEqual(sum(c['sites'] for v in dense.values() for c in v)
                                 - sum(c['sites'] for v in reused.values() for c in v), 12*H)

    def test_signed_bypass_and_invalid_neighborhoods(self):
        for name in CASES:
            with self.subTest(case=name):
                pair, _, dense, reused, *_ = self.observations[name]
                for outputs in (dense, reused):
                    self.assertTrue(any((r['correction'] > 0).any() for r in outputs))
                    self.assertTrue(any((r['correction'] < 0).any() for r in outputs))
                    for (x, mask), row in zip(pair, outputs):
                        core, valid = x[:, :, 3:-3, 3:-3], mask[:, :, 3:-3, 3:-3]
                        self.assertTrue(torch.equal(row['restored'][~valid], core[~valid]))
                        self.assertEqual(torch.count_nonzero(row['correction'][~valid]), 0)
                        torch.testing.assert_close(row['restored'], core+row['correction'], atol=0, rtol=0)
                        pixel = mask.any(dim=1, keepdim=True)[:, :, 2:-2, 2:-2]
                        none = ~F.unfold(pixel.float(), 3).bool().any(dim=1)
                        none = none.reshape(1, 1, *core.shape[-2:])
                        self.assertEqual(torch.count_nonzero(row['fusion'][none.expand_as(row['fusion'])]), 0)
        # Ensure the all-invalid neighborhood test is actually exercised.
        pair = self.observations['tail6'][0]
        self.assertTrue(any((~F.unfold(m.any(dim=1, keepdim=True)[:, :, 2:-2, 2:-2].float(), 3)
                              .bool().any(dim=1)).any() for _, m in pair))

    def test_clipped_overlap_mutations_fail_closed(self):
        pair = self.observations['tail6'][0]
        for kind in ('sample', 'mask'):
            with self.subTest(kind=kind):
                x, mask = (v.clone() for v in pair[1])
                if kind == 'sample':
                    x[..., 0] += .1
                else:
                    mask[..., 0] = ~mask[..., 0]
                with self.assertRaisesRegex(ValueError, kind+' overlap differs'):
                    pr.schedule([pair[0], (x, mask)], True)

    def test_invalid_clipped_shapes_and_dtypes_rejected(self):
        pair = self.observations['tail6'][0]
        x, m = pair[1]
        bad = [(x[..., :6], m[..., :6]), (x[:, :, :-1], m[:, :, :-1]),
               (x[:, :-1], m[:, :-1]), (x, m[..., :-1]), (x.double(), m),
               (x, m.float()), (x*float('nan'), m)]
        for bad_right in bad:
            with self.subTest(shape=tuple(bad_right[0].shape), dtype=bad_right[0].dtype):
                with self.assertRaises(ValueError):
                    pr.schedule([pair[0], bad_right], True)


if __name__ == '__main__':
    unittest.main()
