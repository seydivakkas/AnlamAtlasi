"""Measured process-local timings and optional hardware telemetry."""
import time
import platform
import math
from collections import deque
from threading import Lock
from functools import wraps
import psutil

_history=deque(maxlen=500)
_lock=Lock()

def record(operation, elapsed, count=None, **extra):
    if not math.isfinite(elapsed) or elapsed<0 or (count is not None and count<0):
        raise ValueError("Invalid timing")
    row={"operation":operation,"elapsed_s":elapsed,"count":count,
         "items_per_s":count/elapsed if count is not None and elapsed>0 else None,
         "timestamp":time.time(),**extra}
    with _lock:
        _history.append(row)
    return row.copy()

def history():
    with _lock:
        return [r.copy() for r in _history]

def clear_history():
    with _lock:
        _history.clear()

def timed(name):
    def decorate(fn):
        @wraps(fn)
        def wrapped(*args,**kwargs):
            start=time.perf_counter()
            try:
                result=fn(*args,**kwargs)
            except Exception:
                record(name,time.perf_counter()-start,status="error")
                raise
            record(name,time.perf_counter()-start,status="ok")
            return result
        return wrapped
    return decorate

def hardware_snapshot():
    mem=psutil.virtual_memory()
    result={"platform":platform.platform(),"cpu":platform.processor() or None,
            "logical_cpu":psutil.cpu_count(),"cpu_percent":psutil.cpu_percent(interval=.15),
            "ram_total":mem.total,"ram_used":mem.total-mem.available,
            "process_rss":psutil.Process().memory_info().rss,
            "gpu_status":"PyTorch not installed","gpus":[]}
    try:
        import torch
        result["gpu_status"]="CUDA unavailable"
        if torch.cuda.is_available():
            result["gpu_status"]="CUDA available"
            for i in range(torch.cuda.device_count()):
                row={"name":torch.cuda.get_device_name(i),"index":i,
                     "total":torch.cuda.get_device_properties(i).total_memory,
                     "device_used":None,"allocated":None,"reserved":None,"utilization":None}
                try:
                    free,total=torch.cuda.mem_get_info(i)
                    row["device_used"]=total-free
                    row["allocated"]=torch.cuda.memory_allocated(i)
                    row["reserved"]=torch.cuda.memory_reserved(i)
                except (RuntimeError,OSError,AttributeError):
                    pass
                try:
                    row["utilization"]=torch.cuda.utilization(i)
                except Exception:
                    pass
                result["gpus"].append(row)
    except ImportError:
        pass
    except Exception as exc:
        result["gpu_status"]="CUDA telemetry unavailable: "+type(exc).__name__
    return result
