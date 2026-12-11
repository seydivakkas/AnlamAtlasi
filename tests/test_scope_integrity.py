import json
import shutil
import tempfile
import unittest
from pathlib import Path

from anlamatlasi.registry import APPROVED, ROOT, manifest, verify_manifest


class ScopeIntegrityTests(unittest.TestCase):
    def test_verified_manifest(self):
        self.assertEqual(verify_manifest(), manifest())

    def check_mutation(self, path, mutate):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for file in (*APPROVED, *APPROVED.values()):
                target = root / file
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(ROOT / file, target)
            target = root / path
            data = json.loads(target.read_text(encoding="utf-8"))
            mutate(data)
            target.write_text(json.dumps(data), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "REGISTRY_INTEGRITY_FAILURE"):
                verify_manifest(root)

    def test_title_mutation(self):
        self.check_mutation("registry/features.json",
                            lambda d: d["features"][0].update(title="changed"))

    def test_module_mutation(self):
        self.check_mutation("registry/features.json",
                            lambda d: d["features"][0].update(module="M14"))

    def test_feature_removal(self):
        self.check_mutation("registry/features.json", lambda d: d["features"].pop())

    def test_dependency_mutation(self):
        self.check_mutation("registry/tasks.json",
                            lambda d: d[1].update(dependencies=[]))
