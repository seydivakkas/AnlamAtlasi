import unittest
import numpy as np
from anlamatlasi.similarity import pairwise,pair_score,threshold_pairs,vector_statistics

class SimilarityTests(unittest.TestCase):
    def setUp(self):
        self.x=np.zeros((3,2048),dtype=np.float32)
        self.x[0,0]=1
        self.x[1,0]=.8
        self.x[1,1]=.6
        self.x[2,0]=-1
    def test_pair(self):
        self.assertAlmostEqual(pair_score(self.x[:2]),.8,places=6)
    def test_negative(self):
        self.assertEqual(pair_score(self.x[[0,2]]),-1)
    def test_matrix(self):
        a=pairwise(self.x)
        np.testing.assert_allclose(a,a.T)
        np.testing.assert_allclose(a.diagonal(),1,atol=1e-6)
    def test_threshold(self):
        self.assertEqual([(i,j) for i,j,_ in threshold_pairs(pairwise(self.x),.7)],[(0,1)])
    def test_all_pairs(self):
        self.assertEqual(len(threshold_pairs(pairwise(self.x),-1)),3)
    def test_invalid_threshold(self):
        with self.assertRaises(ValueError): threshold_pairs(pairwise(self.x),2)
    def test_limit(self):
        with self.assertRaises(ValueError): pairwise(np.repeat(self.x[:1],201,axis=0))
    def test_dimension(self):
        with self.assertRaises(ValueError): pairwise(self.x[:,:2])
    def test_zero(self):
        with self.assertRaises(ValueError): vector_statistics(np.zeros(2048))
    def test_stats(self):
        s=vector_statistics(self.x[0])
        self.assertEqual(s["dimension"],2048)
        self.assertEqual(s["zero"],2047)
    def test_count(self):
        with self.assertRaises(ValueError): pair_score(self.x)
    def test_nonfinite(self):
        self.x[0,0]=np.nan
        with self.assertRaises(ValueError): pairwise(self.x)
