"""Exact cosine search in original normalized 2048-D embedding space."""
import unicodedata
import numpy as np
from .performance import timed
from .projection import matrix

def turkish_fold(text):
    return unicodedata.normalize("NFC", text).translate(str.maketrans({"I":"ı","İ":"i"})).casefold()

def literal_search(records, query):
    needle = turkish_fold(query.strip())
    if not needle:
        return []
    return [r for r in records if needle in turkish_fold(r["text"])]

class SearchIndex:
    def __init__(self, vectors, row_ids, role="sts"):
        self.vectors = matrix(vectors).copy()
        self.ids = tuple(row_ids)
        if len(self.ids) != len(self.vectors) or len(set(self.ids)) != len(self.ids):
            raise ValueError("Invalid row identity")
        if role not in ("sts", "document"):
            raise ValueError("Invalid index role")
        self.role = role
        self.positions = {r:i for i,r in enumerate(self.ids)}

    @timed("semantic_rank")
    def rank(self, query, k=10, farthest=False, exclude=None, role="sts"):
        if (self.role, role) not in (("sts","sts"),("document","query")):
            raise ValueError("Incompatible embedding roles")
        if not isinstance(k,int) or k < 1:
            raise ValueError("Invalid k")
        q = matrix(np.asarray(query).reshape(1,-1))[0]
        scores = np.clip(self.vectors @ q, -1, 1)
        candidates = [i for i,r in enumerate(self.ids) if r != exclude]
        candidates.sort(key=lambda i: (float(scores[i]) if farthest else -float(scores[i]), self.ids[i]))
        return [{"row_id":self.ids[i],"similarity":float(scores[i]),"distance":float(1-scores[i])} for i in candidates[:k]]

    def neighbors(self, row_id, k=10, farthest=False):
        if self.role != "sts":
            raise ValueError("Neighbors require symmetric STS embeddings")
        if row_id not in self.positions:
            raise ValueError("Unknown row ID")
        return self.rank(self.vectors[self.positions[row_id]], k, farthest, exclude=row_id)
