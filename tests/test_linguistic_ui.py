import unittest
from streamlit.testing.v1 import AppTest
class LinguisticUITests(unittest.TestCase):
    def test_experiment_controls(self):
        a=AppTest.from_string("from anlamatlasi.linguistic_ui import render_linguistic\nrender_linguistic()").run()
        self.assertFalse(a.exception)
        self.assertTrue(a.button[0].disabled)
        a.radio[0].set_value("Özel deney").run()
        self.assertEqual(len(a.text_area),3)
        for i in range(3):
            a.text_area[i].set_value(str(i)).run()
        a.checkbox[0].set_value(True).run()
        self.assertFalse(a.exception)
        self.assertFalse(a.button[0].disabled)
    def test_quality_controls(self):
        a=AppTest.from_string("import numpy as np\nfrom types import SimpleNamespace\nfrom anlamatlasi.linguistic_ui import render_quality\nx=np.eye(8,2048,dtype=np.float32)\np=SimpleNamespace(coordinates=x[:,:2])\nrender_quality(x,p,p,'s','m')").run()
        self.assertFalse(a.exception)
        a.button[0].click().run()
        self.assertFalse(a.exception)
        self.assertEqual(len(a.metric),2)
