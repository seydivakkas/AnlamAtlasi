import unittest
from streamlit.testing.v1 import AppTest

class VisualizationUITests(unittest.TestCase):
    def test_controls_and_reset(self):
        app=AppTest.from_string("""
from anlamatlasi.visualization_ui import render_visual_controls
import streamlit as st
c=render_visual_controls()
st.write(c.size,c.opacity,c.points,c.contours,c.labels,c.outliers)
""").run()
        self.assertFalse(app.exception)
        self.assertEqual(app.slider[0].value,5)
        app.slider[0].set_value(12).run()
        app.slider[1].set_value(.3).run()
        for i in range(4):
            app.checkbox[i].set_value(False).run()
        self.assertFalse(app.exception)
        self.assertEqual(app.slider[0].value,12)
        self.assertEqual(app.slider[1].value,.3)
        self.assertTrue(all(not c.value for c in app.checkbox))
        app.button[0].click().run()
        self.assertFalse(app.exception)
        self.assertEqual(app.slider[0].value,5)
        self.assertEqual(app.slider[1].value,.8)
        self.assertTrue(all(c.value for c in app.checkbox))
