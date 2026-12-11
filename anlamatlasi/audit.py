import json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
GATES={f"G{i:02d}" for i in range(1,10)}
STATUS={"PASS","PARTIAL","FAIL","UNVERIFIED","DEFERRED"}
def verify_audit(root=ROOT):
    scope=json.loads((root/"registry/features.json").read_text(encoding="utf-8"))["features"]
    rows=json.loads((root/"registry/acceptance.g01.json").read_text(encoding="utf-8"))["features"]
    if len(rows)!=46 or [(r["id"],r["module"],r["title"]) for r in rows]!=[(r["id"],r["module"],r["title"]) for r in scope]:
        raise ValueError("Audit scope mismatch")
    for row in rows:
        if set(row["gates"])!=GATES or not set(row["gates"].values())<=STATUS:
            raise ValueError("Invalid gates")
        for key in ("backend","ui","test"):
            item=row[key]
            path=root/item["path"]
            if not path.is_file() or item["symbol"] not in path.read_text(encoding="utf-8"):
                raise ValueError("Missing evidence: "+row["id"]+" "+key)
    return rows
if __name__=="__main__":
    print("Source evidence inventory:",len(verify_audit()),"features; 414 gates; not functional acceptance")
