import unittest
import numpy as np
from anlamatlasi.clustering import ClusterConfig, cluster, quality, label_clusters, annotate

class ClusterTests(unittest.TestCase):
    def setUp(self):
        rng=np.random.default_rng(42)
        self.x=rng.normal(0,.001,(24,2048)).astype(np.float32)
        self.x[:12,0]+=1
        self.x[12:,1]+=1
        self.x/=np.linalg.norm(self.x,axis=1,keepdims=True)

    def test_kmeans(self):
        y=cluster(self.x,ClusterConfig(k=2))
        self.assertEqual(len(set(y)),2)
        self.assertEqual(len(set(y[:12])),1)
        self.assertNotEqual(y[0],y[-1])

    def test_seed(self):
        c=ClusterConfig(k=2)
        np.testing.assert_array_equal(cluster(self.x,c),cluster(self.x,c))

    def test_hdbscan(self):
        y=cluster(self.x,ClusterConfig("hdbscan",min_cluster_size=4,min_samples=3))
        self.assertEqual(y.shape,(24,))
        self.assertTrue(np.any(y>=0))

    def test_invalid_k(self):
        with self.assertRaises(ValueError):
            cluster(self.x,ClusterConfig(k=25))

    def test_invalid_hdbscan(self):
        with self.assertRaises(ValueError):
            cluster(self.x,ClusterConfig("hdbscan",min_cluster_size=25))

    def test_invalid_shape(self):
        with self.assertRaises(ValueError):
            cluster(self.x[:,:2],ClusterConfig())

    def test_quality(self):
        q=quality(self.x,[0]*12+[1]*12)
        self.assertGreater(q["score"],.8)
        self.assertEqual(q["evaluated"],24)

    def test_noise_exclusion(self):
        q=quality(self.x,[-1]+[0]*11+[1]*12)
        self.assertEqual(q["evaluated"],23)

    def test_undefined(self):
        self.assertIsNone(quality(self.x,[-1]*24)["score"])
        self.assertIsNone(quality(self.x,[0]*24)["score"])
        self.assertIsNone(quality(self.x,list(range(24)))["score"])

    def test_sampling(self):
        q=quality(self.x,[0]*12+[1]*12,max_samples=12)
        self.assertTrue(q["sampled"])
        self.assertEqual(q["evaluated"],12)

    def test_labels(self):
        names=label_clusters(["İSTANBUL şehir","İstanbul şehir","Python kod","Python yazılım","gürültü"],[0,0,1,1,-1])
        self.assertIn("istanbul",names[0])
        self.assertIn("python",names[1])
        self.assertNotIn(-1,names)

    def test_empty_vocabulary(self):
        self.assertEqual(label_clusters(["ve","bir"],[0,1]),{0:[],1:[]})

    def test_annotate(self):
        rows=[{"row_id":"a","text":"a","metadata":{}},{"row_id":"b","text":"b","metadata":{}}]
        out,key=annotate(rows,["b","a"],[1,-1],{1:["konu"]})
        self.assertIn("Gürültü",out[0]["metadata"][key])
        self.assertIn("konu",out[1]["metadata"][key])
        self.assertEqual(rows[0]["metadata"],{})

    def test_bad_identity(self):
        with self.assertRaises(ValueError):
            annotate([{"row_id":"a","metadata":{}}],["b"],[0],{})
