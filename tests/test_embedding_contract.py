import tempfile
import unittest
from pathlib import Path
from anlamatlasi.embedding import Engine, Settings, EmbeddingError, fingerprint

class EmbeddingContractTests(unittest.TestCase):
    def test_batch_invalid(self):
        with self.assertRaises(ValueError):
            Settings(Path("."), batch_size=0)

    def test_token_limit_invalid(self):
        with self.assertRaises(ValueError):
            Settings(Path("."), max_tokens=8193)

    def test_device_invalid(self):
        with self.assertRaises(ValueError):
            Settings(Path("."), device="other")

    def test_requires_code_review(self):
        with self.assertRaisesRegex(EmbeddingError, "REVIEW_LOCAL"):
            Engine(Settings(Path("."))).load()

    def test_missing_layout(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaisesRegex(EmbeddingError, "MODEL_LAYOUT"):
                fingerprint(Path(d))

    def test_missing_weights(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            (p / "config.json").write_text("{}")
            (p / "modules.json").write_text("[]")
            with self.assertRaisesRegex(EmbeddingError, "MODEL_WEIGHTS"):
                fingerprint(p)

    def test_close_before_load(self):
        e = Engine(Settings(Path(".")))
        e.close()
        self.assertIsNone(e.model)
