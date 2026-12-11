import json
from .registry import load_features, load_tasks, manifest

def main():
    print(json.dumps({"features": len(load_features()), "tasks": len(load_tasks()),
                      "manifest": manifest(), "model_status": "NOT_INTEGRATED"}, indent=2))

if __name__ == "__main__":
    main()
