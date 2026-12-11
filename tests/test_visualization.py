import unittest
import numpy as np
from anlamatlasi.atlas import build_atlas
from anlamatlasi.visualization import VisualConfig, style_points, cluster_label_trace

class VisualizationTests(unittest.TestCase):
    def setUp(self):
        self.rows=[{"row_id":"a","text":"a","metadata":{"cluster":"Küme 0: konu"}},
                   {"row_id":"b","text":"b","metadata":{"cluster":"Küme 0: konu"}},
                   {"row_id":"c","text":"c","metadata":{"cluster":"Gürültü / küme dışı"}}]
        self.xy=np.array([[0.,0.],[2.,4.],[8.,8.]])
        self.ids=("a","b","c")
    def figure(self):
        return build_atlas(self.rows,self.xy,self.ids)
    def test_size(self):
        self.assertEqual(style_points(self.figure(),VisualConfig(size=12)).data[0].marker.size,12)
    def test_opacity(self):
        self.assertEqual(style_points(self.figure(),VisualConfig(opacity=.25)).data[0].marker.opacity,.25)
    def test_hidden(self):
        self.assertFalse(style_points(self.figure(),VisualConfig(points=False)).data[0].visible)
    def test_defaults(self):
        self.assertEqual(VisualConfig(),VisualConfig(5,.8,True,True,True,True))
    def test_invalid_size(self):
        with self.assertRaises(ValueError): VisualConfig(size=0)
    def test_invalid_opacity(self):
        with self.assertRaises(ValueError): VisualConfig(opacity=float("nan"))
    def test_identity(self):
        f=style_points(self.figure(),VisualConfig(size=20))
        self.assertEqual(list(f.data[0].customdata[0]),["a"])
        np.testing.assert_array_equal(self.xy,[[0,0],[2,4],[8,8]])
    def test_labels(self):
        t=cluster_label_trace(self.rows,self.xy,self.ids,"cluster")
        self.assertEqual(list(t.text),["Küme 0: konu"])
        self.assertEqual(list(t.x),[1])
        self.assertEqual(list(t.y),[2])
    def test_missing_labels(self):
        self.assertEqual(len(cluster_label_trace(self.rows,self.xy,self.ids,None).text),0)
    def test_alignment(self):
        with self.assertRaises(ValueError): cluster_label_trace(self.rows,self.xy,("a","a","c"),"cluster")
