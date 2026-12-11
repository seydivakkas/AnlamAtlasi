"""Explicit real-model acceptance CLI."""
import argparse
import json
from pathlib import Path
from .embedding import Engine, Settings

def main():
    p = argparse.ArgumentParser()
    p.add_argument("path", type=Path)
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    p.add_argument("--reviewed-local-code", action="store_true")
    args = p.parse_args()
    engine = Engine(Settings(args.path, device=args.device, allow_custom_code=args.reviewed_local_code))
    try:
        vectors = engine.encode(["Bilgisayarım yavaş çalışıyor.", "Bilgisayarımın performansı düşük.", "Bugün hava yağmurlu."], prompt="sts")
        print(json.dumps({"shape": list(vectors.shape), "model_sha256": engine.identity,
                          "similarities": (vectors @ vectors.T).tolist(), "telemetry": engine.telemetry}, indent=2))
    finally:
        engine.close()

if __name__ == "__main__":
    main()
