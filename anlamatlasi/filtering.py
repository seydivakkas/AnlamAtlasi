"""Shared row-ID filtering and distribution helpers."""
import json
import math
from dataclasses import dataclass
from collections import Counter

def value_of(row, field):
    return len(row["text"]) if field is None else row["metadata"].get(field)

def category_token(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True)

def numeric(value):
    if isinstance(value, bool):
        return None
    try:
        n = float(value)
    except (ValueError, TypeError, OverflowError):
        return None
    return n if math.isfinite(n) else None

@dataclass(frozen=True)
class Predicate:
    field: str | None
    categories: tuple[str, ...] | None = None
    bounds: tuple[float, float] | None = None

    def __post_init__(self):
        if self.categories is not None and self.bounds is not None:
            raise ValueError("Choose one predicate type")
        if self.bounds is not None:
            lo, hi = self.bounds
            if not math.isfinite(lo) or not math.isfinite(hi) or lo > hi:
                raise ValueError("Invalid bounds")

    def matches(self, row):
        value = value_of(row, self.field)
        if self.categories is not None:
            return category_token(value) in self.categories
        if self.bounds is not None:
            n = numeric(value)
            return n is not None and self.bounds[0] <= n <= self.bounds[1]
        return True

def filter_records(records, predicates=(), selections=()):
    ids = [r["row_id"] for r in records]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate row IDs")
    active = [set(s) for s in selections if s is not None]
    return [r for r in records if all(p.matches(r) for p in predicates)
            and all(r["row_id"] in s for s in active)]

def categories(records, field):
    return sorted({category_token(value_of(r, field)) for r in records})

def distribution(records, field, kind="bar", bins=10):
    if kind not in ("bar","histogram") or not 2 <= bins <= 50:
        raise ValueError("Invalid chart configuration")
    if kind == "bar":
        groups = {}
        for r in records:
            groups.setdefault(category_token(value_of(r, field)), []).append(r["row_id"])
        return [(key,len(groups[key]),tuple(groups[key])) for key in sorted(groups)]
    vals = [(numeric(value_of(r,field)),r["row_id"]) for r in records]
    vals = [(v,i) for v,i in vals if v is not None]
    if not vals:
        return []
    lo,hi = min(v for v,_ in vals),max(v for v,_ in vals)
    if lo==hi:
        return [(str(lo),len(vals),tuple(i for _,i in vals))]
    step=(hi-lo)/bins
    groups=[[] for _ in range(bins)]
    for v,i in vals:
        groups[min(bins-1,int((v-lo)/step))].append(i)
    return [(f"{lo+j*step:.6g} – {lo+(j+1)*step:.6g}",len(g),tuple(g)) for j,g in enumerate(groups)]

def chart_selection(event, groups):
    points=event.get("selection",{}).get("points",[])
    indices=set()
    for point in points:
        custom=point.get("customdata")
        if isinstance(custom,(list,tuple)) and len(custom)==1 and isinstance(custom[0],int) and 0<=custom[0]<len(groups):
            indices.add(custom[0])
    return tuple(dict.fromkeys(i for j in sorted(indices) for i in groups[j][2]))
