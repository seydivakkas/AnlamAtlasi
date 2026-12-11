"""Data-only dashboard layout and shared row-ID selections."""
import json
KINDS=("bar","histogram","scatter","line","box","pie","heatmap")
def validate_layout(rows):
    if not isinstance(rows,list) or len(rows)>12:
        raise ValueError("En fazla 12 panel")
    seen=set()
    for row in rows:
        if not isinstance(row,dict) or set(row)!={"id","kind","width"} or type(row["id"]) is not int or row["id"]<0 or row["id"] in seen or row["kind"] not in KINDS or row["width"] not in (1,2):
            raise ValueError("Geçersiz panel")
        seen.add(row["id"])
    return rows
def combine(ids,selections,mode):
    if mode not in ("AND","OR"):
        raise ValueError("Invalid mode")
    active=[set(x) for x in selections if x is not None]
    if not active:return list(ids)
    allowed=set.intersection(*active) if mode=="AND" else set.union(*active)
    return [i for i in ids if i in allowed]
def load_layout(raw):
    if len(raw)>65536:raise ValueError("Layout too large")
    return validate_layout(json.loads(raw))
