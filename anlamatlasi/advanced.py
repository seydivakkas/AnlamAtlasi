"""Data-only bridge to the local WebGPU frontend."""
import json
from pathlib import Path
import numpy as np

def gpu_payload(coordinates, ids, size=5, opacity=.8, colors=None):
    a=np.asarray(coordinates,dtype=np.float32)
    ids=list(ids)
    if a.shape!=(len(ids),2) or not np.isfinite(a).all() or len(set(ids))!=len(ids):
        raise ValueError("Invalid GPU coordinates")
    if not 1<=size<=30 or not .05<=opacity<=1:
        raise ValueError("Invalid style")
    if len(a)>100000:
        raise ValueError("GPU preview limit: 100000 points")
    if len(a):
        center=(a.max(axis=0)+a.min(axis=0))/2
        span=max(float(np.ptp(a,axis=0).max()),1e-6)
        a=(a-center)/span*1.7
    rgb=np.asarray(colors if colors is not None else [[.16,.48,.78]]*len(a),dtype=np.float32).reshape(-1,3)
    if rgb.shape!=(len(a),3) or not np.isfinite(rgb).all() or np.any((rgb<0)|(rgb>1)):
        raise ValueError("Invalid colors")
    return {"points":np.column_stack((a,rgb)).tolist(),"size":size,"opacity":opacity}

def renderer_html(payload):
    template=(Path(__file__).parent/"frontend"/"webgpu.html").read_text(encoding="utf-8")
    safe=json.dumps(payload,allow_nan=False).replace("<","\\u003c").replace(">","\\u003e").replace("&","\\u0026")
    return template.replace("__ATLAS_PAYLOAD__",safe)

MEDIA_TYPES={".png":"image/png",".jpg":"image/jpeg",".jpeg":"image/jpeg",".webp":"image/webp",".gif":"image/gif",".wav":"audio/wav",".mp3":"audio/mpeg",".m4a":"audio/mp4",".ogg":"audio/ogg",".mp4":"video/mp4",".webm":"video/webm"}

def media_type(name):
    suffix=Path(name).suffix.lower()
    if suffix not in MEDIA_TYPES:
        raise ValueError("Unsupported media")
    return MEDIA_TYPES[suffix]

def media_matches(records, field, name):
    # Compare basename only; never read a path supplied by dataset metadata.
    basename=Path(name.replace("\\","/")).name
    return [r for r in records if isinstance(r["metadata"].get(field),str) and Path(r["metadata"][field].replace("\\","/")).name==basename]
