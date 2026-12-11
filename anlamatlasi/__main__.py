import json
from .registry import load_features, load_tasks, verify_manifest

def main():
    verified = verify_manifest()
    print(json.dumps({"features": len(load_features()), "tasks": len(load_tasks()),
                      "manifest": verified, "model_status": "NOT_INTEGRATED"}, indent=2))

if __name__ == "__main__":
    main()
