"""Validate the approved scope and task definitions."""
import json
from pathlib import Path
from hashlib import sha256
from .orchestrator import Task, Orchestrator

ROOT = Path(__file__).resolve().parents[1]


def load_features(path: Path = ROOT / "registry/features.json"):
    data = json.loads(path.read_text(encoding="utf-8"))
    rows = data["features"]
    expected = {f"F{i:02d}" for i in range(1, 47)}
    if data["version"] != "1.1" or len(rows) != 46 or {r["id"] for r in rows} != expected:
        raise ValueError("Invalid feature scope")
    if any(not r["title"].strip() or r["module"] not in {f"M{i:02d}" for i in range(2, 15)} for r in rows):
        raise ValueError("Invalid feature entry")
    return rows


def load_tasks(path: Path = ROOT / "registry/tasks.json"):
    rows = json.loads(path.read_text(encoding="utf-8"))
    tasks = tuple(Task(r["id"], tuple(r["dependencies"])) for r in rows)
    Orchestrator(tasks)
    return tasks


def manifest():
    return {name: sha256((ROOT / name).read_bytes()).hexdigest()
            for name in ("registry/features.json", "registry/tasks.json")}


APPROVED = {
    "registry/features.json": "registry/approved/features.v1.1.json",
    "registry/tasks.json": "registry/approved/tasks.m00.v1.0.json",
}


def verify_manifest(root: Path = ROOT):
    """Compare exact file bytes against the approved baseline using SHA-256."""
    verified = {}
    for current, baseline in APPROVED.items():
        expected = sha256((root / baseline).read_bytes()).hexdigest()
        actual = sha256((root / current).read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError(f"REGISTRY_INTEGRITY_FAILURE: {current}")
        verified[current] = actual
    return verified
