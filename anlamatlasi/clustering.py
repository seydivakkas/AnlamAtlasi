"""Cluster original normalized embeddings; projection is visualization only."""
from dataclasses import dataclass
import re
import unicodedata
import numpy as np
from sklearn.cluster import KMeans, HDBSCAN
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import silhouette_score
from .projection import matrix
from .performance import timed

@dataclass(frozen=True)
class ClusterConfig:
    method: str = "kmeans"
    k: int = 3
    min_cluster_size: int = 5
    min_samples: int = 3
    seed: int = 42

    def __post_init__(self):
        if self.method not in ("kmeans", "hdbscan"):
            raise ValueError("Invalid method")
        if self.k < 2 or self.min_cluster_size < 2 or self.min_samples < 1:
            raise ValueError("Invalid cluster parameters")
        if not 0 <= self.seed < 2**32:
            raise ValueError("Invalid seed")

@timed("clustering")
def cluster(vectors, config):
    a = matrix(vectors, 2)
    if config.method == "kmeans":
        if config.k > len(a):
            raise ValueError("k exceeds sample count")
        model = KMeans(n_clusters=config.k, random_state=config.seed, n_init=10)
    else:
        if max(config.min_samples, config.min_cluster_size) > len(a):
            raise ValueError("HDBSCAN parameters exceed sample count")
        model = HDBSCAN(min_cluster_size=config.min_cluster_size,
                        min_samples=config.min_samples, metric="euclidean",
                        n_jobs=1, allow_single_cluster=False)
    return model.fit_predict(a)

@timed("silhouette")
def quality(vectors, labels, seed=42, max_samples=3000):
    a = matrix(vectors)
    y = np.asarray(labels)
    if y.shape != (len(a),):
        raise ValueError("Invalid labels")
    keep = y >= 0
    a, y = a[keep], y[keep]
    n = len(y)
    if not 2 <= len(np.unique(y)) < n:
        return {"score": None, "evaluated": n, "sampled": False}
    if n > max_samples:
        ix = np.random.default_rng(seed).choice(n, max_samples, replace=False)
        a, y = a[ix], y[ix]
    if not 2 <= len(np.unique(y)) < len(y):
        return {"score": None, "evaluated": len(y), "sampled": n > len(y)}
    return {"score": float(silhouette_score(a, y, metric="euclidean")),
            "evaluated": len(y), "sampled": n > len(y)}

STOP = frozenset("bir bu şu o ve veya ile için de da çok daha gibi ama ancak olan olarak ben sen biz siz onlar mı mi mu mü".split())

def tokens(text):
    text = unicodedata.normalize("NFC", text).translate(str.maketrans({"I":"ı","İ":"i"})).casefold()
    return [t for t in re.findall(r"[^\W\d_]+", text) if len(t)>1 and t not in STOP]

def label_clusters(texts, labels, top=4):
    y = np.asarray(labels)
    if y.shape != (len(texts),) or top < 1:
        raise ValueError("Invalid label inputs")
    groups = sorted(int(i) for i in np.unique(y) if i >= 0)
    if not groups:
        return {}
    docs = [" ".join(t for t,i in zip(texts,y) if i==g) for g in groups]
    vectorizer = TfidfVectorizer(analyzer=tokens, lowercase=False)
    try:
        scores = vectorizer.fit_transform(docs)
    except ValueError:
        return {g: [] for g in groups}
    names = vectorizer.get_feature_names_out()
    result = {}
    for j,g in enumerate(groups):
        row = scores.getrow(j)
        ranked = sorted(zip(row.indices,row.data), key=lambda p:(-p[1],names[p[0]]))
        result[g] = [str(names[i]) for i,_ in ranked[:top]]
    return result

def annotate(records, row_ids, labels, names):
    ids = tuple(row_ids)
    if len(ids)!=len(labels) or len(set(ids))!=len(ids) or len(records)!=len(ids) or {r["row_id"] for r in records}!=set(ids):
        raise ValueError("Invalid cluster row identity")
    mapping = dict(zip(ids,labels))
    key = "AnlamAtlası kümesi"
    while any(key in r["metadata"] for r in records):
        key += " (otomatik)"
    out = []
    for r in records:
        label = int(mapping[r["row_id"]])
        title = "Gürültü / küme dışı" if label == -1 else f"Küme {label}: "+(", ".join(names.get(label,[])) or "Etiketsiz")
        out.append({**r,"metadata":{**r["metadata"],key:title}})
    return out,key
