import unittest
import numpy as np
from anlamatlasi.density import DensityConfig,density_grid,contour_trace,outliers

class DensityTests(unittest.TestCase):
    def setUp(self):
        self.xy=np.array([[0.,0.],[.1,.1],[-.1,0.],[.1,-.1]])
        rng=np.random.default_rng(42)
        self.v=rng.normal(0,.001,(21,2048)).astype(np.float32)
        self.v[:20,0]+=1
        self.v[20,1]+=1
        self.v/=np.linalg.norm(self.v,axis=1,keepdims=True)
        self.ids=tuple(map(str,range(21)))

    def test_grid(self):
        x,y,z=density_grid(self.xy,DensityConfig(.2,32))
        self.assertEqual(z.shape,(32,32))
        self.assertTrue(np.isfinite(z).all())
        self.assertTrue((z>=0).all())

    def test_peak(self):
        x,y,z=density_grid(self.xy,DensityConfig(.2,64))
        iy,ix=np.unravel_index(z.argmax(),z.shape)
        self.assertLess(abs(x[ix]),.2)
        self.assertLess(abs(y[iy]),.2)

    def test_bandwidth(self):
        with self.assertRaises(ValueError):
            DensityConfig(0)

    def test_resolution(self):
        with self.assertRaises(ValueError):
            DensityConfig(.3,512)

    def test_wrong_space(self):
        with self.assertRaises(ValueError):
            density_grid(self.v)

    def test_nonfinite(self):
        a=self.xy.copy()
        a[0,0]=np.nan
        with self.assertRaises(ValueError):
            density_grid(a)

    def test_identical_coordinates(self):
        _,_,z=density_grid(np.zeros((4,2)))
        self.assertGreater(z.max(),0)

    def test_contour(self):
        self.assertEqual(contour_trace(density_grid(self.xy)).type,"contour")

    def test_lof(self):
        rows=outliers(self.v,self.ids,5,.05)
        self.assertEqual(rows[0]["row_id"],"20")
        self.assertTrue(rows[0]["outlier"])
        self.assertEqual(len(rows),21)

    def test_lof_2d_rejected(self):
        with self.assertRaises(ValueError):
            outliers(self.xy,["a","b","c","d"],2)

    def test_lof_duplicate_ids(self):
        with self.assertRaises(ValueError):
            outliers(self.v,["a"]*21,5)

    def test_lof_neighbors(self):
        with self.assertRaises(ValueError):
            outliers(self.v,self.ids,21)

    def test_lof_contamination(self):
        with self.assertRaises(ValueError):
            outliers(self.v,self.ids,5,.9)

    def test_lof_deterministic(self):
        self.assertEqual(outliers(self.v,self.ids,5),outliers(self.v,self.ids,5))
