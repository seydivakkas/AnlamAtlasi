import unittest
import numpy as np
from anlamatlasi.linguistic import EXPERIMENTS,evaluate,projection_quality

class LinguisticTests(unittest.TestCase):
    def setUp(self):
        self.x=np.zeros((8,2048),dtype=np.float32)
        angles=np.arange(8)*.3
        self.x[:,0]=np.cos(angles)
        self.x[:,1]=np.sin(angles)
        self.z=self.x[:,:2]
    def test_registry(self):
        self.assertEqual([e.id for e in EXPERIMENTS],[f"E{i:02d}" for i in range(1,14)])
    def test_nonblank(self):
        self.assertTrue(all(t.strip() for e in EXPERIMENTS for t in (e.anchor,e.related,e.contrast)))
    def test_ordering(self):
        self.assertEqual(evaluate(EXPERIMENTS[0],self.x[[0,1,7]])["ordering"],"related")
    def test_reverse(self):
        self.assertEqual(evaluate(EXPERIMENTS[0],self.x[[0,7,1]])["ordering"],"contrast")
    def test_tie(self):
        self.assertEqual(evaluate(EXPERIMENTS[0],self.x[[0,1,1]])["ordering"],"tie")
    def test_margin(self):
        r=evaluate(EXPERIMENTS[0],self.x[:3])
        self.assertAlmostEqual(r["margin"],r["related"]-r["contrast"])
    def test_count(self):
        with self.assertRaises(ValueError): evaluate(EXPERIMENTS[0],self.x)
    def test_dimension(self):
        with self.assertRaises(ValueError): evaluate(EXPERIMENTS[0],self.z[:3])
    def test_quality(self):
        q=projection_quality(self.x,self.z,self.z,2)
        self.assertAlmostEqual(q["PCA"],1)
        self.assertAlmostEqual(q["UMAP"],1)
    def test_quality_k(self):
        with self.assertRaises(ValueError): projection_quality(self.x,self.z,self.z,4)
    def test_quality_shape(self):
        with self.assertRaises(ValueError): projection_quality(self.x,self.z[:2],self.z,2)
    def test_quality_nonfinite(self):
        z=self.z.copy()
        z[0,0]=np.nan
        with self.assertRaises(ValueError): projection_quality(self.x,z,self.z,2)
