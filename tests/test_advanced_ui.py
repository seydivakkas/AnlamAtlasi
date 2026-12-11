import unittest
from streamlit.testing.v1 import AppTest
class AdvancedUITests(unittest.TestCase):
    def test_panel(self):
        a=AppTest.from_string("from anlamatlasi.advanced_ui import render_advanced\nrender_advanced()").run()
        self.assertFalse(a.exception)
        a.button[0].click().run()
        self.assertFalse(a.exception)
        self.assertTrue(a.success)
