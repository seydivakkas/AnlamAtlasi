import unittest
from anlamatlasi.dashboard import validate_layout,combine,load_layout
class DashboardTests(unittest.TestCase):
    def test_layout(self):
        self.assertEqual(validate_layout([{"id":0,"kind":"bar","width":1}])[0]["id"],0)
    def test_duplicate(self):
        row={"id":0,"kind":"bar","width":1}
        with self.assertRaises(ValueError):validate_layout([row,row])
    def test_and(self):
        self.assertEqual(combine(["a","b","c"],[["a","b"],["b","c"]],"AND"),["b"])
    def test_or(self):
        self.assertEqual(combine(["a","b","c"],[["a"],["c"]],"OR"),["a","c"])
    def test_empty(self):
        self.assertEqual(combine(["a"],[[]],"AND"),[])
    def test_load(self):
        self.assertEqual(load_layout(b"[]"),[])
