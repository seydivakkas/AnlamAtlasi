from pathlib import Path
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from .embedding import Engine, Settings
from .similarity import pairwise,pair_score,threshold_pairs,vector_statistics,MAX_ROWS

def render_results(texts,vectors):
    scores=pairwise(vectors)
    if len(texts)==2:
        st.metric("Kosinüs benzerliği",f"{pair_score(vectors):.6f}")
        st.metric("Kosinüs uzaklığı",f"{1-pair_score(vectors):.6f}")
    labels=[f"C{i+1}" for i in range(len(texts))]
    st.dataframe(pd.DataFrame({"Kimlik":labels,"Metin":texts}),hide_index=True)
    threshold=st.slider("Benzerlik eşiği",-1.,1.,.7,.01,key="sim:threshold")
    fig=go.Figure(go.Heatmap(z=np.where(scores>=threshold,scores,np.nan),x=labels,y=labels,zmin=-1,zmax=1,colorscale="RdBu"))
    st.plotly_chart(fig,use_container_width=True,key="sim:heatmap")
    pairs=threshold_pairs(scores,threshold)
    st.metric("Eşiği geçen çift",len(pairs))
    st.dataframe(pd.DataFrame([(labels[i],labels[j],s) for i,j,s in pairs],columns=["A","B","Benzerlik"]),hide_index=True)
    i=st.selectbox("İncelenecek vektör",list(range(len(texts))),format_func=lambda i:labels[i]+" — "+texts[i][:100],key="sim:vector")
    v=vectors[i]
    st.dataframe(pd.DataFrame([vector_statistics(v)]),hide_index=True)
    st.plotly_chart(go.Figure(go.Scattergl(x=list(range(2048)),y=v,mode="lines")).update_layout(title="2048 embedding bileşeni"),key="sim:components",use_container_width=True)
    st.caption("Benzerlik doğruluk olasılığı değildir. Tekil bileşenler belirli dil özellikleri olarak yorumlanamaz.")

def render_similarity(records=()):
    st.header("Benzerlik Laboratuvarı")
    path=st.text_input("Yerel Bilge model dizini","models/Bilge-embedding-1B",key="sim:path")
    reviewed=st.checkbox("Yerel model kodunu inceledim",key="sim:reviewed")
    device=st.selectbox("İşlem birimi",["auto","cpu","cuda"],key="sim:device")
    mode=st.radio("Deney türü",["İki cümle","Çoklu cümle","Veri kayıtları"],key="sim:mode")
    if mode=="İki cümle":
        texts=[st.text_area("Cümle A",key="sim:a"),st.text_area("Cümle B",key="sim:b")]
    elif mode=="Çoklu cümle":
        texts=[s.strip() for s in st.text_area("Her satıra bir cümle",key="sim:multi").splitlines() if s.strip()]
    else:
        lookup={r["row_id"]:r["text"] for r in records}
        chosen=st.multiselect("Kayıtlar",list(lookup),format_func=lambda k:lookup[k][:100],max_selections=MAX_ROWS,key="sim:rows")
        texts=[lookup[k] for k in chosen]
    valid=2<=len(texts)<=MAX_ROWS and all(t.strip() for t in texts)
    sig=(path,reviewed,device,mode,tuple(texts))
    if not valid:
        st.info("2–200 boş olmayan cümle girin.")
    if st.button("Gerçek embedding ile karşılaştır",disabled=not(valid and reviewed)):
        st.session_state.pop("sim:result",None)
        engine=Engine(Settings(Path(path),device=device,allow_custom_code=reviewed))
        try:
            vectors=engine.encode(texts,prompt="sts")
            st.session_state["sim:result"]=(sig,vectors,engine.identity)
        except Exception as exc:
            st.error(f"Hesaplama başarısız: {exc}")
        finally:
            engine.close()
    result=st.session_state.get("sim:result")
    if valid and result and result[0]==sig:
        st.caption(f"Model SHA-256: {result[2]}")
        render_results(texts,result[1])
