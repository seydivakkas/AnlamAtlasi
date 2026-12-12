"""Portable data-only sessions; no pickle or executable objects."""
import csv
import io
import json
import math
from dataclasses import asdict
from .visualization import VisualConfig
from .projection import ProjectionConfig

MAX_BYTES=20*1024*1024
MAX_ROWS=100000

def json_bytes(value):
    return json.dumps(value,ensure_ascii=False,allow_nan=False,indent=2).encode("utf-8")

def validate_records(records):
    if not isinstance(records,list) or len(records)>MAX_ROWS:
        raise ValueError("Invalid records")
    seen=set()
    for r in records:
        if not isinstance(r,dict) or set(r)!={"row_id","text","metadata"}:
            raise ValueError("Invalid record schema")
        if not isinstance(r["row_id"],str) or not r["row_id"] or r["row_id"] in seen:
            raise ValueError("Invalid row ID")
        if not isinstance(r["text"],str) or not r["text"].strip() or not isinstance(r["metadata"],dict):
            raise ValueError("Invalid text or metadata")
        seen.add(r["row_id"])
    json_bytes(records)
    return seen

def selected_rows(records,ids):
    wanted=set(ids)
    return [r for r in records if r["row_id"] in wanted]

def csv_bytes(records):
    validate_records(records)
    fields=sorted({k for r in records for k in r["metadata"]})
    out=io.StringIO(newline="")
    writer=csv.writer(out)
    writer.writerow(["row_id","text",*["metadata:"+k for k in fields]])
    def safe(value):
        s=str(value)
        return "'"+s if s.lstrip().startswith(("=","+","-","@")) or s.startswith(("\t","\r","\n")) else s
    for r in records:
        writer.writerow([safe(r["row_id"]),safe(r["text"]),*[safe(json.dumps(r["metadata"][k],ensure_ascii=False)) if k in r["metadata"] else "" for k in fields]])
    return out.getvalue().encode("utf-8-sig")

def encode_session(records,selected,visual,projection,source=None):
    data={"version":1,"records":records,"selected":list(selected),"visual":visual,"projection":projection}
    if source:
        data.update(version=2, source=source)
    raw=json_bytes(data)
    decode_session(raw)
    return raw

def decode_session(raw):
    if len(raw)>MAX_BYTES:
        raise ValueError("Session exceeds 20 MiB")
    data=json.loads(raw.decode("utf-8"),parse_constant=lambda x: (_ for _ in ()).throw(ValueError("Nonfinite JSON")))
    fields = {"version","records","selected","visual","projection"}
    if not isinstance(data,dict) or type(data.get("version")) is not int or data["version"] not in (1, 2):
        raise ValueError("Unsupported session schema")
    if data["version"] == 2:
        fields.add("source")
    if set(data) != fields:
        raise ValueError("Unsupported session schema")
    if data["version"] == 2:
        source = data["source"]
        if (not isinstance(source, dict) or not set(source) <= {"filename", "name", "url", "revision", "license"}
                or any(not isinstance(value, str) or len(value) > 2048 for value in source.values())):
            raise ValueError("Invalid dataset source")
    ids=validate_records(data["records"])
    selected=data["selected"]
    if not isinstance(selected,list) or any(not isinstance(i,str) or i not in ids for i in selected) or len(set(selected))!=len(selected):
        raise ValueError("Invalid selection")
    v=data["visual"]
    if not isinstance(v,dict) or set(v)!=set(asdict(VisualConfig())) or type(v["size"]) is not int or type(v["opacity"]) not in (int,float) or any(type(v[k]) is not bool for k in ("points","contours","labels","outliers")):
        raise ValueError("Invalid visual settings")
    VisualConfig(**v)
    p=data["projection"]
    if not isinstance(p,dict) or set(p)!={"neighbors","distance","metric","seed"}:
        raise ValueError("Invalid projection settings")
    if type(p["neighbors"]) is not int or not 2<=p["neighbors"]<=100 or type(p["seed"]) is not int or not 0<=p["seed"]<2**32 or type(p["distance"]) not in (float,int) or not math.isfinite(p["distance"]) or not 0<=p["distance"]<=1 or p["metric"] not in ("cosine","euclidean","manhattan"):
        raise ValueError("Invalid projection settings")
    ProjectionConfig("UMAP",p["neighbors"],p["distance"],p["metric"],p["seed"])
    return data

def chart_html(fig):
    return fig.to_html(full_html=True,include_plotlyjs=True).encode("utf-8")
