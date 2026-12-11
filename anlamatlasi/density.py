"""Visual KDE and original-space LOF are intentionally separate."""
from dataclasses import dataclass
import numpy as np
from sklearn.neighbors import KernelDensity, LocalOutlierFactor
from .projection import matrix
from .performance import timed

@dataclass(frozen=True)
class DensityConfig:
    bandwidth: float = 0.3
    resolution: int = 64

    def __post_init__(self):
        if not np.isfinite(self.bandwidth) or self.bandwidth <= 0:
            raise ValueError("Invalid bandwidth")
        if not 16 <= self.resolution <= 128:
            raise ValueError("Invalid resolution")

@timed("KDE")
def density_grid(coordinates, config=DensityConfig()):
    a = np.asarray(coordinates, dtype=np.float64)
    if a.ndim != 2 or a.shape[1] != 2 or len(a)<2 or not np.isfinite(a).all():
        raise ValueError("Expected finite N x 2 coordinates")
    lo, hi = a.min(axis=0), a.max(axis=0)
    # Isotropic bandwidth in projection units, not embedding units.
    padding = 3 * config.bandwidth
    x = np.linspace(lo[0]-padding, hi[0]+padding, config.resolution)
    y = np.linspace(lo[1]-padding, hi[1]+padding, config.resolution)
    xx, yy = np.meshgrid(x,y)
    estimator = KernelDensity(kernel="gaussian", bandwidth=config.bandwidth).fit(a)
    z = np.exp(estimator.score_samples(np.column_stack((xx.ravel(),yy.ravel())))).reshape(xx.shape)
    if not np.isfinite(z).all():
        raise ValueError("Invalid density output")
    return x,y,z

def contour_trace(grid):
    import plotly.graph_objects as go
    x,y,z = grid
    return go.Contour(x=x,y=y,z=z,colorscale="Blues",opacity=.5,
                      contours={"coloring":"lines"},showscale=True,
                      colorbar={"title":"2B KDE"},hoverinfo="skip",name="Yoğunluk")

@timed("LOF")
def outliers(vectors,row_ids,neighbors=20,contamination=.05):
    a=matrix(vectors,3)
    ids=tuple(row_ids)
    if len(ids)!=len(a) or len(set(ids))!=len(ids):
        raise ValueError("Invalid row identity")
    if not isinstance(neighbors,int) or not 2<=neighbors<len(a):
        raise ValueError("Invalid LOF neighbors")
    if not np.isfinite(contamination) or not 0<contamination<=.5:
        raise ValueError("Invalid contamination")
    estimator=LocalOutlierFactor(n_neighbors=neighbors,contamination=contamination,
                                 metric="euclidean",n_jobs=1)
    flags=estimator.fit_predict(a)
    scores=-estimator.negative_outlier_factor_
    if not np.isfinite(scores).all():
        raise ValueError("Invalid LOF score")
    rows=[{"row_id":key,"score":float(score),"outlier":bool(flag==-1)}
          for key,score,flag in zip(ids,scores,flags)]
    return sorted(rows,key=lambda r:(-r["score"],r["row_id"]))
