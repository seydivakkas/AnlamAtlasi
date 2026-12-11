import unittest
from streamlit.testing.v1 import AppTest
class PerformanceUITests(unittest.TestCase):
    def test_panel(self):
        a=AppTest.from_string("from anlamatlasi.performance_ui import render_performance\nrender_performance()").run()
        self.assertFalse(a.exception)
        self.assertGreaterEqual(len(a.metric),3)
        a.button[0].click().run()
        self.assertFalse(a.exception)
