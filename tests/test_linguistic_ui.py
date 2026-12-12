import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from streamlit.testing.v1 import AppTest


class LinguisticUITests(unittest.TestCase):
    def test_experiment_controls(self):
        with TemporaryDirectory() as folder:
            (Path(folder) / "model.safetensors").touch()
            a = AppTest.from_string(
                f"import streamlit as st\nst.session_state['shared:model:path']={folder!r}\n"
                "from anlamatlasi.linguistic_ui import render_linguistic\nrender_linguistic()"
            ).run(timeout=15)
            self.assertFalse(a.exception)
            self.assertEqual(len(a.checkbox), 0)
            self.assertFalse(a.button[0].disabled)
            a.radio[0].set_value("Özel deney").run(timeout=15)
            self.assertEqual(len(a.text_area), 3)
            self.assertTrue(a.button[0].disabled)
            for i in range(3):
                a.text_area[i].set_value(str(i)).run(timeout=15)
            self.assertFalse(a.exception)
            self.assertFalse(a.button[0].disabled)

    def test_quality_controls(self):
        a = AppTest.from_string(
            "import numpy as np\nfrom types import SimpleNamespace\n"
            "from anlamatlasi.linguistic_ui import render_quality\n"
            "x=np.eye(8,2048,dtype=np.float32)\np=SimpleNamespace(coordinates=x[:,:2])\n"
            "render_quality(x,p,p,'s','m')"
        ).run(timeout=15)
        self.assertFalse(a.exception)
        a.button[0].click().run(timeout=15)
        self.assertFalse(a.exception)
        self.assertEqual(len(a.metric), 2)
