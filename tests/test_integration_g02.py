import unittest
from anlamatlasi.workspace import WORKSPACES,set_records
from anlamatlasi.dataset import parse_dataset,DatasetError
class IntegrationTests(unittest.TestCase):
    def test_six_workspaces(self):
        self.assertEqual(len(set(WORKSPACES)),6)
    def test_data_revision(self):
        state={}
        a=[{"row_id":"a","text":"A","metadata":{}}]
        set_records(state,a)
        state["projection_result"]="fixture"
        set_records(state,a)
        self.assertEqual(state["projection_result"],"fixture")
        set_records(state,[{"row_id":"a","text":"B","metadata":{}}])
        self.assertNotIn("projection_result",state)
    def test_duplicate_json(self):
        with self.assertRaises(DatasetError):
            parse_dataset(b'[{"a":"x","a":"y"}]',"x.json")
    def test_nonfinite_json(self):
        for raw in (b'[{"a":NaN}]',b'[{"a":1e999}]'):
            with self.assertRaises(DatasetError):
                parse_dataset(raw,"x.json")
