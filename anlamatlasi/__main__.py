import json
from pathlib import Path

from .config import Config
from .registry import ROOT, load_features, load_tasks, verify_manifest


def detect_model_status(root: Path = ROOT) -> str:
    """Report whether local Bilge-embedding-1B weights are present on disk."""
    model_path = Config().model_path
    folder = model_path if model_path.is_absolute() else root / model_path
    if not folder.is_dir():
        return "WEIGHTS_NOT_FOUND"
    has_layout = (folder / "config.json").is_file() and (folder / "modules.json").is_file()
    has_weights = any(p.is_file() and p.stat().st_size > 0 for p in folder.glob("*.safetensors"))
    return "LOCAL_READY" if (has_layout and has_weights) else "WEIGHTS_NOT_FOUND"


def main():
    verified = verify_manifest()
    print(
        json.dumps(
            {
                "features": len(load_features()),
                "tasks": len(load_tasks()),
                "manifest": verified,
                "model_status": detect_model_status(),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
