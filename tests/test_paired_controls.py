import unittest
import numpy as np

from science.paired_controls import blind_ridge, shrink


class Controls(unittest.TestCase):
    def setUp(self):
        self.x = np.random.default_rng(12).normal(.4,.01,(12,40)).astype('f4')
        self.m = np.ones_like(self.x, bool)
        self.m[:, 14] = False
        self.m[1, 23] = False

    def test_invalid_and_support(self):
        for f in (blind_ridge, lambda x,m:shrink(x,m,.01)):
            b = self.x.copy()
            b[~self.m] = np.nan
            a, z = f(self.x, self.m)
            y, w = f(b, self.m)
            np.testing.assert_array_equal(z,w)
            np.testing.assert_array_equal(a[self.m], y[self.m])
            np.testing.assert_array_equal(b[~self.m].view('u4'), y[~self.m].view('u4'))
            self.assertFalse(z[~self.m].any())
            self.assertTrue(w.any())

    def test_center_excluded(self):
        a, app = blind_ridge(self.x,self.m)
        b = self.x.copy()
        b[3,7] += .5
        y, _ = blind_ridge(b,self.m)
        self.assertTrue(app[3,7])
        self.assertEqual(a[3,7],y[3,7])
        self.assertFalse(app[:,11:18].any())

    def test_extremes(self):
        for mask in (self.m, np.zeros_like(self.m)):
            y, ok = shrink(self.x,mask,0)
            self.assertFalse(ok.any())
            np.testing.assert_array_equal(y,self.x)
        u = np.full_like(self.x,.5)
        a,_ = shrink(u,self.m,.01)
        np.testing.assert_array_equal(u,a)
        with self.assertRaises(ValueError):
            blind_ridge(u, u)
        with self.assertRaises(ValueError):
            shrink(u, self.m, np.nan)
