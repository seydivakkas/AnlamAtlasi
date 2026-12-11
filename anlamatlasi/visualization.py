"""Presentation-only controls; never mutate projection or embedding data."""
from dataclasses import dataclass
import numpy as np
import plotly.graph_objects as go

@dataclass(frozen=True)
class VisualConfig:
    size: int = 5
    opacity: float = .8
    points: bool = True
    contours: bool = True
    labels: bool = True
    outliers: bool = True

    def __post_init__(self):
        if not 1 <= self.size <= 30 or not np.isfinite(self.opacity) or not .05 <= self.opacity <= 1:
            raise ValueError("Invalid visualization parameters")

def style_points(fig, config):
    for trace in fig.data:
        if trace.type == "scattergl" and trace.mode == "markers":
            trace.marker.size = config.size
            trace.marker.opacity = config.opacity
            trace.visible = config.points
    return fig

def cluster_label_trace(records, coordinates, row_ids, field):
    lookup = {r["row_id"]: r for r in records}
    ids = tuple(row_ids)
    a = np.asarray(coordinates)
    if a.shape != (len(ids),2) or not np.isfinite(a).all() or len(set(ids)) != len(ids) or set(ids) != set(lookup):
        raise ValueError("Invalid label alignment")
    groups = {}
    if field is not None:
        for i,key in enumerate(ids):
            label = lookup[key]["metadata"].get(field)
            if isinstance(label,str) and label.startswith("Küme "):
                groups.setdefault(label,[]).append(i)
    centers = [a[ix].mean(axis=0) for ix in groups.values()]
    return go.Scatter(x=[p[0] for p in centers],y=[p[1] for p in centers],text=list(groups),
        mode="text",name="Küme etiketleri",hoverinfo="skip",showlegend=False,
        textfont={"size":12})
