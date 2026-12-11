"""Cluster controls and quality panel."""
import pandas as pd
import streamlit as st
from .clustering import ClusterConfig, cluster, quality, label_clusters, annotate

def render_clusters(records,vectors,signature,identity):
    st.subheader("Kümeleme Laboratuvarı")
    st.caption("Kümeler 2048 boyutlu STS vektörlerinden hesaplanır; 2B harita yalnızca gösterimdir.")
    n = len(records)
    method = st.radio("Kümeleme algoritması",["kmeans","hdbscan"],format_func=lambda x:{"kmeans":"K-Means","hdbscan":"HDBSCAN"}[x],horizontal=True)
    k = int(st.number_input("Küme sayısı",2,min(n,100),min(n,3))) if method=="kmeans" else 3
    size = int(st.number_input("En küçük küme",2,n,min(n,5))) if method=="hdbscan" else 5
    samples = int(st.number_input("Min samples",1,n,min(n,3))) if method=="hdbscan" else 3
    seed = int(st.number_input("Kümeleme seed",0,2**32-1,42))
    config = ClusterConfig(method,k,size,samples,seed)
    key = (signature,identity,config)
    if st.button("Kümeleri hesapla"):
        st.session_state.pop("cluster_result",None)
        try:
            with st.spinner("Kümeler hesaplanıyor"):
                labels = cluster(vectors,config)
                names = label_clusters([r["text"] for r in records],labels)
                q = quality(vectors,labels,seed)
                st.session_state["cluster_result"] = (key,labels,names,q)
        except Exception as exc:
            st.error(f"Kümeleme başarısız: {type(exc).__name__}: {exc}")
    result = st.session_state.get("cluster_result")
    if not result or result[0]!=key:
        return records,None
    _,labels,names,q = result
    counts = pd.Series(labels).value_counts().sort_index()
    st.metric("Küme sayısı",len(names))
    st.metric("Küme dışı kayıt",int(counts.get(-1,0)))
    st.metric("Silhouette (Öklid)", "Hesaplanamaz" if q["score"] is None else f'{q["score"]:.4f}')
    st.caption(f'Evaluated: {q["evaluated"]}; örnekleme: {"evet" if q["sampled"] else "hayır"}. Gürültü hariç; skor konu doğruluğu değildir.')
    st.dataframe(pd.DataFrame([{"Küme":int(i),"Kayıt":int(count),"Etiket":", ".join(names.get(int(i),[])) if i>=0 else "Gürültü"} for i,count in counts.items()]),hide_index=True)
    return annotate(records,[r["row_id"] for r in records],labels,names)
