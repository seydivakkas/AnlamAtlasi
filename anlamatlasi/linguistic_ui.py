from pathlib import Path
import pandas as pd
import streamlit as st
import plotly.express as px
from .embedding import Engine, Settings
from .linguistic import EXPERIMENTS, Experiment, evaluate, projection_quality

def render_quality(vectors,pca,umap,signature,identity):
    st.subheader("İzdüşüm kalitesi — Trustworthiness")
    n=len(vectors)
    if n>2000:
        st.info("Kalite ölçümü en fazla 2000 kayıtla çalışır; daha küçük veri yükleyin.")
        return
    k=int(st.number_input("Komşuluk sayısı (k)",1,(n-1)//2,min(5,(n-1)//2),key="quality:k"))
    key=(signature,identity,k)
    if st.button("PCA ve UMAP kalitesini ölç",key="quality:run"):
        st.session_state.pop("quality:result",None)
        try:
            st.session_state["quality:result"]=(key,projection_quality(vectors,pca.coordinates,umap.coordinates,k))
        except Exception as exc:
            st.error(str(exc))
    result=st.session_state.get("quality:result")
    if result and result[0]==key:
        values=result[1]
        cols=st.columns(2)
        for col,(name,score) in zip(cols,values.items()):
            col.metric(name,f"{score:.4f}")
        st.plotly_chart(px.bar(x=list(values),y=list(values.values()),labels={"x":"İzdüşüm","y":"Trustworthiness"}).update_yaxes(range=[0,1]),key="quality:chart")
    st.caption("Öklid komşulukları; yüksek değer yerel komşuluk korumasını gösterir, model doğruluğunu değil.")

def render_linguistic():
    st.header("Türkçe Dil Laboratuvarı")
    st.caption("Kontrollü keşif deneyleri; doğrulanmış benchmark değildir.")
    path=st.text_input("Yerel Bilge model dizini","models/Bilge-embedding-1B",key="ling:path")
    reviewed=st.checkbox("Yerel model kodunu inceledim",key="ling:review")
    device=st.selectbox("İşlem birimi",["auto","cpu","cuda"],key="ling:device")
    mode=st.radio("Deney modu",["Tek deney","Tüm kategoriler","Özel deney"],key="ling:mode")
    if mode=="Tek deney":
        e=st.selectbox("Deney kategorisi",EXPERIMENTS,format_func=lambda e:e.id+" — "+e.category,key="ling:category")
        experiments=[e]
    elif mode=="Tüm kategoriler":
        experiments=list(EXPERIMENTS)
    else:
        a=st.text_area("Referans cümle",key="ling:a")
        b=st.text_area("Beklenen yakın cümle",key="ling:b")
        c=st.text_area("Karşılaştırma cümlesi",key="ling:c")
        experiments=[Experiment("CUSTOM","Özel deney",a,b,c,"Kullanıcı hipotezi")]
    st.dataframe(pd.DataFrame([{"ID":e.id,"Kategori":e.category,"Referans":e.anchor,"Yakın aday":e.related,"Karşıt aday":e.contrast,"Hipotez":e.hypothesis} for e in experiments]),hide_index=True)
    valid=all(t.strip() for e in experiments for t in (e.anchor,e.related,e.contrast))
    signature=(path,reviewed,device,tuple(experiments))
    if st.button("Gerçek Bilge ile deney çalıştır",disabled=not(valid and reviewed),key="ling:run"):
        st.session_state.pop("ling:result",None)
        engine=Engine(Settings(Path(path),device=device,allow_custom_code=reviewed))
        try:
            texts=[t for e in experiments for t in (e.anchor,e.related,e.contrast)]
            v=engine.encode(texts,prompt="sts")
            rows=[evaluate(e,v[3*i:3*i+3]) for i,e in enumerate(experiments)]
            st.session_state["ling:result"]=(signature,rows,engine.identity)
        except Exception as exc:
            st.error(f"Deney başarısız: {exc}")
        finally:
            engine.close()
    result=st.session_state.get("ling:result")
    if result and result[0]==signature:
        frame=pd.DataFrame(result[1])
        st.caption(f"Model SHA-256: {result[2]}")
        st.dataframe(frame,hide_index=True)
        st.plotly_chart(px.bar(frame,x="id",y=["related","contrast"],barmode="group",title="Referans cümleye kosinüs benzerliği"),key="ling:chart")
        st.caption("Marj = yakın aday skoru − karşıt aday skoru. Pozitif marj yalnız bu hipotezin gözlenen sıralamasıdır; doğruluk oranı değildir.")
