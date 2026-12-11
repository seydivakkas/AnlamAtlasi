import unittest
from streamlit.testing.v1 import AppTest
class SimilarityUITests(unittest.TestCase):
    def test_inputs(self):
        app=AppTest.from_string("from anlamatlasi.similarity_ui import render_similarity\nrender_similarity()").run()
        self.assertFalse(app.exception)
        self.assertEqual(len(app.text_area),2)
        self.assertTrue(app.button[0].disabled)
        app.text_area[0].set_value("A").run()
        app.text_area[1].set_value("B").run()
        app.checkbox[0].set_value(True).run()
        self.assertFalse(app.button[0].disabled)
    def test_results(self):
        app=AppTest.from_string("import numpy as np\nfrom anlamatlasi.similarity_ui import render_results\nx=np.zeros((2,2048),dtype=np.float32)\nx[:,0]=1\nrender_results(['A','B'],x)").run()
        self.assertFalse(app.exception)
        app.slider[0].set_value(.95).run()
        app.selectbox[0].select(1).run()
        self.assertFalse(app.exception)
        self.assertEqual(app.slider[0].value,.95)
