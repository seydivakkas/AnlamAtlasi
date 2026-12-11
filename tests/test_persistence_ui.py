import unittest
from streamlit.testing.v1 import AppTest
class PersistenceUITests(unittest.TestCase):
    def test_empty_restore(self):
        a=AppTest.from_string("from anlamatlasi.persistence_ui import render_session\nrender_session()").run()
        self.assertFalse(a.exception)
        self.assertTrue(a.button[0].disabled)
    def test_export_panel(self):
        a=AppTest.from_string("import plotly.graph_objects as go\nfrom anlamatlasi.persistence_ui import render_exports\nrender_exports([],[],go.Figure())").run()
        self.assertFalse(a.exception)
