import unittest
try:
    import numpy as np
except ImportError:
    np = None
from anlamatlasi.embedding import validate_vectors, EmbeddingError

@unittest.skipIf(np is None, "NumPy required for vector contract tests")
class VectorTests(unittest.TestCase):
    def test_normalized(self):
        a = np.zeros((2, 2048), dtype=np.float32)
        a[:, 0] = 1
        self.assertEqual(validate_vectors(a, 2).shape, (2, 2048))

    def test_wrong_dimension(self):
        with self.assertRaises(EmbeddingError):
            validate_vectors(np.zeros((1, 4)), 1)

    def test_nan(self):
        a = np.zeros((1, 2048))
        a[0, 0] = np.nan
        with self.assertRaises(EmbeddingError):
            validate_vectors(a, 1)

    def test_zero_norm(self):
        with self.assertRaises(EmbeddingError):
            validate_vectors(np.zeros((1, 2048)), 1)

    def test_inf(self):
        a = np.zeros((1, 2048))
        a[0, 0] = np.inf
        with self.assertRaises(EmbeddingError):
            validate_vectors(a, 1)
