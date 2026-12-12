"""PCA and UMAP projections; never use coordinates as semantic scores."""
from dataclasses import dataclass
import numpy as np
from sklearn.decomposition import PCA
from .performance import record
import time

@dataclass(frozen=True)
class ProjectionConfig:
    method: str = "PCA"
    neighbors: int = 15
    min_dist: float = 0.1
    metric: str = "cosine"
    seed: int = 42
    dimensions: int = 2

    def __post_init__(self):
        if self.method not in ("PCA", "UMAP"):
            raise ValueError("Invalid method")
        if not isinstance(self.dimensions, int) or self.dimensions not in (2, 3):
            raise ValueError("Invalid projection dimensions")
        if not 2 <= self.neighbors <= 100 or not 0 <= self.min_dist <= 1:
            raise ValueError("Invalid UMAP parameters")
        if self.metric not in ("cosine", "euclidean", "manhattan"):
            raise ValueError("Invalid metric")
        if not 0 <= self.seed < 2**32:
            raise ValueError("Invalid seed")


def matrix(vectors, minimum=1):
    a = np.asarray(vectors, dtype=np.float32)
    if a.ndim != 2 or a.shape[1] != 2048 or len(a) < minimum or not np.isfinite(a).all():
        raise ValueError("Expected finite N x 2048 matrix")
    if not np.allclose(np.linalg.norm(a, axis=1), 1, atol=1e-4):
        raise ValueError("Expected normalized embeddings")
    return a


class Projection:
    def __init__(self, config: ProjectionConfig):
        self.config = config
        self.reducer = None
        self.row_ids = ()
        self.coordinates = None

    def fit(self, vectors, row_ids):
        c = self.config
        a = matrix(vectors, c.dimensions)
        ids = tuple(row_ids)
        if len(ids) != len(a) or len(set(ids)) != len(ids):
            raise ValueError("Invalid row identity")
        if np.all(a == a[0]):
            raise ValueError("Identical vectors cannot define a meaningful projection")
        if c.method == "PCA":
            reducer = PCA(n_components=c.dimensions, random_state=c.seed)
        else:
            if len(a) < 4:
                raise ValueError("UMAP requires at least four rows")
            from umap import UMAP
            reducer = UMAP(n_components=c.dimensions, n_neighbors=min(c.neighbors, len(a)-1),
                           min_dist=c.min_dist, metric=c.metric, random_state=c.seed,
                           transform_seed=c.seed, n_jobs=1, init="random")
        start = time.perf_counter()
        coords = reducer.fit_transform(a)
        record(c.method,time.perf_counter()-start,len(a),status="ok")
        if coords.shape != (len(a), c.dimensions) or not np.isfinite(coords).all():
            raise ValueError("Invalid projection output")
        self.reducer, self.row_ids, self.coordinates = reducer, ids, coords
        return coords.copy()

    def transform(self, vectors):
        if self.reducer is None:
            raise RuntimeError("Projection is not fitted")
        a = matrix(vectors)
        coords = self.reducer.transform(a)
        if coords.shape != (len(a), self.config.dimensions) or not np.isfinite(coords).all():
            raise ValueError("Invalid transformed coordinates")
        return coords

    @property
    def explained_variance(self):
        if self.reducer is None or self.config.method != "PCA":
            return None
        return self.reducer.explained_variance_ratio_.copy()


def compare(vectors, row_ids, config):
    ids = tuple(row_ids)
    pca = Projection(ProjectionConfig(method="PCA", seed=config.seed, dimensions=config.dimensions))
    umap = Projection(ProjectionConfig(method="UMAP", neighbors=config.neighbors,
        min_dist=config.min_dist, metric=config.metric, seed=config.seed, dimensions=config.dimensions))
    pca.fit(vectors, ids)
    umap.fit(vectors, ids)
    return pca, umap
