import unittest
import numpy as np
from anlamatlasi.atlas import build_atlas, selected_ids, selected_records

class AtlasTests(unittest.TestCase):
    def setUp(self):
        self.rows = [{"row_id":"a","text":"Türkçe","metadata":{"tag":"X"}},
                     {"row_id":"b","text":"İkinci","metadata":{"tag":"Y"}},
                     {"row_id":"c","text":"Üçüncü","metadata":{}}]
        self.ids = ("b","a","c")
        self.coords = np.array([[1,2],[3,4],[5,6]])

    def test_identity_order(self):
        f = build_atlas(self.rows,self.coords,self.ids)
        self.assertEqual(list(f.data[0].customdata[0]),["b"])
        self.assertEqual(f.data[0].text[0],"İkinci")
        self.assertEqual(f.data[0].x[0],1)

    def test_categories(self):
        f = build_atlas(self.rows,self.coords,self.ids,"tag")
        self.assertEqual(len(f.data),3)

    def test_modes(self):
        for mode in ("pan","zoom","select","lasso"):
            self.assertEqual(build_atlas(self.rows,self.coords,self.ids,mode=mode).layout.dragmode,mode)

    def test_bad_ids(self):
        with self.assertRaises(ValueError):
            build_atlas(self.rows,self.coords,("a","a","c"))

    def test_bad_coords(self):
        with self.assertRaises(ValueError):
            build_atlas(self.rows,[[1,2]],self.ids)

    def test_single_selection(self):
        self.assertEqual(selected_ids({"selection":{"points":[{"customdata":["b"]}]}},self.ids),("b",))

    def test_multi_selection(self):
        event={"selection":{"points":[{"customdata":["a"]},{"customdata":["b"]},{"customdata":["a"]},{"customdata":["unknown"]}]}}
        self.assertEqual(selected_ids(event,self.ids),("a","b"))

    def test_empty_selection(self):
        self.assertEqual(selected_ids({},self.ids),())

    def test_malformed_selection(self):
        self.assertEqual(selected_ids({"selection":{"points":[{},{"customdata":[3]},{"customdata":"a"}]}},self.ids),())

    def test_selected_records(self):
        self.assertEqual([r["row_id"] for r in selected_records(self.rows,("b","a"))],["b","a"])
