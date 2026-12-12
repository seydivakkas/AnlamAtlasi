import unittest
from graphlib import CycleError
from pathlib import Path
from tempfile import TemporaryDirectory
from anlamatlasi.__main__ import detect_model_status
from anlamatlasi.config import Config
from anlamatlasi.registry import load_features, load_tasks, manifest
from anlamatlasi.orchestrator import Task, Orchestrator, State


class FoundationTests(unittest.TestCase):
    def test_scope(self):
        self.assertEqual(len(load_features()), 46)

    def test_tasks(self):
        self.assertEqual(len(load_tasks()), 8)

    def test_manifest(self):
        self.assertTrue(all(len(v) == 64 for v in manifest().values()))

    def test_order(self):
        seen = []
        o = Orchestrator((Task("b", ("a",)), Task("a")))
        r = o.run({"a": lambda: seen.append("a"), "b": lambda: seen.append("b")})
        self.assertEqual(seen, ["a", "b"])
        self.assertEqual(r["b"].state, State.PASSED)

    def test_failure_blocks(self):
        o = Orchestrator((Task("a"), Task("b", ("a",))))
        def fail():
            raise ValueError("failure")
        r = o.run({"a": fail})
        self.assertEqual(r["a"].state, State.FAILED)
        self.assertEqual(r["b"].state, State.BLOCKED)

    def test_cycle(self):
        with self.assertRaises(CycleError):
            Orchestrator((Task("a", ("b",)), Task("b", ("a",))))

    def test_unknown_dependency(self):
        with self.assertRaises(ValueError):
            Orchestrator((Task("a", ("b",)),))

    def test_duplicate(self):
        with self.assertRaises(ValueError):
            Orchestrator((Task("a"), Task("a")))

    def test_missing_handler(self):
        self.assertEqual(Orchestrator((Task("a"),)).run({})["a"].state, State.FAILED)

    def test_offline(self):
        with self.assertRaises(ValueError):
            Config(offline=False)

    def test_dimension(self):
        with self.assertRaises(ValueError):
            Config(embedding_dimension=12)

    def test_reexecution(self):
        o = Orchestrator((Task("a"),))
        o.run({"a": lambda: None})
        with self.assertRaises(RuntimeError):
            o.run({})

    def test_detect_model_status(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.assertEqual(detect_model_status(root), "WEIGHTS_NOT_FOUND")
            model_dir = root / "models" / "Bilge-embedding-1B"
            model_dir.mkdir(parents=True)
            (model_dir / "config.json").write_text("{}", encoding="utf-8")
            (model_dir / "modules.json").write_text("[]", encoding="utf-8")
            (model_dir / "model.safetensors").write_bytes(b"weights")
            self.assertEqual(detect_model_status(root), "LOCAL_READY")
