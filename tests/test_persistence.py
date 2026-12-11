import unittest
import json
from dataclasses import asdict
from anlamatlasi.persistence import *
from anlamatlasi.visualization import VisualConfig
import plotly.graph_objects as go

class PersistenceTests(unittest.TestCase):
    def setUp(self):
        self.rows=[{"row_id":"a","text":"Türkçe","metadata":{"n":1}},{"row_id":"b","text":"=1+1","metadata":{}}]
        self.v=asdict(VisualConfig())
        self.p={"neighbors":15,"distance":.1,"metric":"cosine","seed":42}
    def raw(self):
        return encode_session(self.rows,["a"],self.v,self.p)
    def test_roundtrip(self):
        self.assertEqual(decode_session(self.raw())["records"],self.rows)
    def test_selection(self):
        self.assertEqual(selected_rows(self.rows,["b"]),self.rows[1:])
    def test_csv(self):
        self.assertIn("Türkçe",csv_bytes(self.rows).decode("utf-8-sig"))
        self.assertIn("'=1+1",csv_bytes(self.rows).decode("utf-8-sig"))
    def test_json(self):
        self.assertEqual(json.loads(json_bytes(self.rows)),self.rows)
    def test_version(self):
        d=json.loads(self.raw());d["version"]=2
        with self.assertRaises(ValueError):decode_session(json_bytes(d))
    def test_invalid_selection(self):
        with self.assertRaises(ValueError):encode_session(self.rows,["x"],self.v,self.p)
    def test_duplicate(self):
        with self.assertRaises(ValueError):encode_session(self.rows*2,[],self.v,self.p)
    def test_visual(self):
        with self.assertRaises(ValueError):encode_session(self.rows,[],{**self.v,"size":0},self.p)
    def test_projection(self):
        with self.assertRaises(ValueError):encode_session(self.rows,[],self.v,{**self.p,"metric":"invalid"})
    def test_nonfinite(self):
        with self.assertRaises(ValueError):decode_session(b'{"version":NaN}')
    def test_html(self):
        h=chart_html(go.Figure(go.Scatter(x=[1],y=[2])))
        self.assertIn(b"Plotly.newPlot",h)
        self.assertIn(b"<html>",h)
