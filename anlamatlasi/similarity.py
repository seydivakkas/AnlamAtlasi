import numpy as np
from .projection import matrix

MAX_ROWS = 200

def pairwise(vectors):
    a = matrix(vectors, 2)
    if len(a)>MAX_ROWS:
        raise ValueError("MATRIX_ROW_LIMIT")
    return np.clip(a @ a.T,-1,1)

def pair_score(vectors):
    a = matrix(vectors,2)
    if len(a)!=2:
        raise ValueError("Expected two vectors")
    return float(np.clip(a[0] @ a[1],-1,1))

def threshold_pairs(scores, threshold):
    a=np.asarray(scores)
    if a.ndim!=2 or a.shape[0]!=a.shape[1] or not np.isfinite(a).all():
        raise ValueError("Invalid matrix")
    if not np.isfinite(threshold) or not -1<=threshold<=1:
        raise ValueError("Invalid threshold")
    i,j=np.triu_indices(len(a),1)
    return sorted([(int(x),int(y),float(a[x,y])) for x,y in zip(i,j) if a[x,y]>=threshold],key=lambda r:(-r[2],r[0],r[1]))

def vector_statistics(vector):
    v=matrix(np.asarray(vector).reshape(1,-1))[0]
    return {"dimension":len(v),"norm":float(np.linalg.norm(v)),"mean":float(v.mean()),"std":float(v.std()),"min":float(v.min()),"max":float(v.max()),"positive":int((v>0).sum()),"negative":int((v<0).sum()),"zero":int((v==0).sum())}
