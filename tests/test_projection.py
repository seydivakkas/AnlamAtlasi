import unittest
import numpy as np
from anlamatlasi.projection import Projection, ProjectionConfig, compare

class ProjectionTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        self.x = rng.normal(size=(12,2048)).astype(np.float32)
        self.x /= np.linalg.norm(self.x, axis=1, keepdims=True)
        self.ids = tuple(str(i) for i in range(12))

    def test_pca(self):
        p = Projection(ProjectionConfig())
        self.assertEqual(p.fit(self.x,self.ids).shape,(12,2))
        self.assertEqual(p.row_ids,self.ids)
        self.assertEqual(p.explained_variance.shape,(2,))

    def test_transform(self):
        p = Projection(ProjectionConfig())
        p.fit(self.x,self.ids)
        np.testing.assert_allclose(p.transform(self.x),p.coordinates,atol=1e-5)

    def test_invalid_dim(self):
        with self.assertRaises(ValueError):
            Projection(ProjectionConfig()).fit(self.x[:,:2],self.ids)

    def test_duplicate_ids(self):
        with self.assertRaises(ValueError):
            Projection(ProjectionConfig()).fit(self.x,["x"]*12)

    def test_nonfinite(self):
        self.x[0,0] = np.nan
        with self.assertRaises(ValueError):
            Projection(ProjectionConfig()).fit(self.x,self.ids)

    def test_unfitted(self):
        with self.assertRaises(RuntimeError):
            Projection(ProjectionConfig()).transform(self.x)

    def test_identical(self):
        with self.assertRaises(ValueError):
            Projection(ProjectionConfig()).fit(np.repeat(self.x[:1],12,axis=0),self.ids)

    def test_umap_and_comparison(self):
        p,u = compare(self.x,self.ids,ProjectionConfig("UMAP",neighbors=5))
        self.assertEqual(u.coordinates.shape,(12,2))
        self.assertEqual(u.row_ids,p.row_ids)
        self.assertEqual(u.transform(self.x[:1]).shape,(1,2))
        self.assertIsNone(u.explained_variance)

    def test_umap_small(self):
        with self.assertRaises(ValueError):
            Projection(ProjectionConfig("UMAP")).fit(self.x[:3],self.ids[:3])

    def test_three_dimensional_comparison_and_transform(self):
        pca, umap = compare(self.x, self.ids, ProjectionConfig("UMAP", neighbors=5, dimensions=3))
        for model in (pca, umap):
            self.assertEqual(model.coordinates.shape, (12, 3))
            self.assertEqual(model.row_ids, self.ids)
            self.assertEqual(model.transform(self.x[:1]).shape, (1, 3))
            self.assertGreater(float(np.std(model.coordinates[:, 2])), 0)

    def test_invalid_config(self):
        with self.assertRaises(ValueError):
            ProjectionConfig(neighbors=1)
