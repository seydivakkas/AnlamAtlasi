import unittest
import numpy as np
from anlamatlasi.search import SearchIndex, literal_search

class SearchTests(unittest.TestCase):
    def setUp(self):
        self.v = np.zeros((4,2048),dtype=np.float32)
        self.v[0,0]=1
        self.v[1,0]=0.8
        self.v[1,1]=0.6
        self.v[2,1]=1
        self.v[3,0]=-1
        self.ids=("a","b","c","d")
        self.idx=SearchIndex(self.v,self.ids)

    def test_nearest(self):
        self.assertEqual([r["row_id"] for r in self.idx.neighbors("a",2)],["b","c"])

    def test_farthest(self):
        r=self.idx.neighbors("a",1,True)[0]
        self.assertEqual(r["row_id"],"d")
        self.assertAlmostEqual(r["distance"],2)

    def test_query_document(self):
        idx=SearchIndex(self.v,self.ids,"document")
        self.assertEqual(idx.rank(self.v[0],1,role="query")[0]["row_id"],"a")

    def test_role_mismatch(self):
        with self.assertRaises(ValueError):
            self.idx.rank(self.v[0],1,role="query")

    def test_excludes_self(self):
        self.assertEqual(len(self.idx.neighbors("a",99)),3)

    def test_unknown_id(self):
        with self.assertRaises(ValueError):
            self.idx.neighbors("missing")

    def test_duplicate_id(self):
        with self.assertRaises(ValueError):
            SearchIndex(self.v,["a"]*4)

    def test_invalid_query(self):
        with self.assertRaises(ValueError):
            self.idx.rank(np.zeros(2048))

    def test_invalid_k(self):
        with self.assertRaises(ValueError):
            self.idx.rank(self.v[0],0)

    def test_tie(self):
        idx=SearchIndex(self.v[[0,0]],["b","a"])
        self.assertEqual([r["row_id"] for r in idx.rank(self.v[0])],["a","b"])

    def test_turkish_literal(self):
        rows=[{"text":"IŞIK ve İSTANBUL"},{"text":"Başka"}]
        self.assertEqual(literal_search(rows,"ışık"),rows[:1])
        self.assertEqual(literal_search(rows,"istanbul"),rows[:1])

    def test_literal_not_regex(self):
        rows=[{"text":"a.b"},{"text":"axb"}]
        self.assertEqual(literal_search(rows,"a.b"),rows[:1])

    def test_empty_literal(self):
        self.assertEqual(literal_search([{"text":"a"}]," "),[])
