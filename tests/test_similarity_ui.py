import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from streamlit.testing.v1 import AppTest


class SimilarityUITests(unittest.TestCase):
    def test_inputs(self):
        with TemporaryDirectory() as folder:
            (Path(folder) / "model.safetensors").touch()
            app = AppTest.from_string(
                f"import streamlit as st\nst.session_state['shared:model:path']={folder!r}\n"
                "from anlamatlasi.similarity_ui import render_similarity\nrender_similarity()"
            ).run(timeout=15)
            self.assertFalse(app.exception)
            self.assertEqual(len(app.text_area), 2)
            self.assertEqual(len(app.checkbox), 0)
            self.assertTrue(app.button[0].disabled)
            app.text_area[0].set_value("A").run(timeout=15)
            app.text_area[1].set_value("B").run(timeout=15)
            self.assertFalse(app.button[0].disabled)

    def test_results(self):
        app = AppTest.from_string(
            "import numpy as np\nfrom anlamatlasi.similarity_ui import render_results\n"
            "x=np.zeros((2,2048),dtype=np.float32)\nx[:,0]=1\nrender_results(['A','B'],x)"
        ).run(timeout=15)
        self.assertFalse(app.exception)
        app.slider[0].set_value(0.95).run(timeout=15)
        app.selectbox[0].select(1).run(timeout=15)
        self.assertFalse(app.exception)
        self.assertEqual(app.slider[0].value, 0.95)
