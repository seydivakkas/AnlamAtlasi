"""Stable row identity and interactive Plotly atlas construction."""
import json
import numpy as np
import plotly.graph_objects as go

def build_atlas(records, coordinates, row_ids, category=None, mode="lasso", revision="atlas"):
    ids = tuple(row_ids)
    a = np.asarray(coordinates)
    lookup = {r["row_id"]: r for r in records}
    if len(lookup) != len(records) or len(set(ids)) != len(ids) or set(ids) != set(lookup):
        raise ValueError("ATLAS_ROW_ID_MISMATCH")
    if a.shape != (len(ids), 2) or not np.isfinite(a).all():
        raise ValueError("ATLAS_COORDINATES_INVALID")
    if mode not in ("pan", "zoom", "select", "lasso"):
        raise ValueError("ATLAS_MODE_INVALID")
    groups = {}
    for i, key in enumerate(ids):
        r = lookup[key]
        value = r["metadata"].get(category) if category is not None else None
        label = "Tüm kayıtlar" if category is None else ("Eksik" if value is None else json.dumps(value, ensure_ascii=False, sort_keys=True))
        groups.setdefault(label, []).append(i)
    fig = go.Figure()
    for label, indices in groups.items():
        fig.add_trace(go.Scattergl(x=a[indices,0], y=a[indices,1], mode="markers",
            name=label, customdata=[[ids[i]] for i in indices],
            text=[lookup[ids[i]]["text"] for i in indices],
            hovertemplate="%{text}<br>ID: %{customdata[0]}<extra></extra>",
            marker={"size":8,"opacity":0.8}))
    fig.update_layout(dragmode=mode, clickmode="event+select", uirevision=revision,
        xaxis_title="Bileşen 1", yaxis_title="Bileşen 2", legend_title="Kategori")
    return fig

def selected_ids(event, allowed_ids):
    allowed = set(allowed_ids)
    selection = event.get("selection", {})
    points = selection.get("points", [])
    result = []
    seen = set()
    for point in points:
        data = point.get("customdata")
        if isinstance(data, (list, tuple)) and len(data) == 1 and isinstance(data[0], str):
            key = data[0]
            if key in allowed and key not in seen:
                result.append(key)
                seen.add(key)
    return tuple(result)

def selected_records(records, ids):
    lookup = {r["row_id"]: r for r in records}
    return [lookup[i] for i in ids if i in lookup]
