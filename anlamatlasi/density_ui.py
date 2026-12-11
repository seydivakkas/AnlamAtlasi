"""Explicit computation with session-local results."""
import pandas as pd
import streamlit as st
from .density import DensityConfig,density_grid,outliers

def render_density(records,vectors,projection,signature,identity):
    st.subheader("Yoğunluk ve Aykırılık Laboratuvarı")
    st.caption("KDE: 2B izdüşüm. LOF: orijinal 2048 boyutlu STS vektörleri.")
    bandwidth=float(st.number_input("KDE bant genişliği (harita birimi)",min_value=.01,max_value=100.0,value=.3,step=.05))
    resolution=int(st.selectbox("Yoğunluk ızgarası",[32,64,128],index=1))
    config=DensityConfig(bandwidth,resolution)
    density_key=(signature,identity,projection.config.method,config)
    if st.button("Yoğunluğu hesapla"):
        st.session_state.pop("density_result",None)
        try:
            with st.spinner("KDE hesaplanıyor"):
                st.session_state["density_result"]=(density_key,density_grid(projection.coordinates,config))
        except Exception as exc:
            st.error(f"KDE başarısız: {exc}")
    density=st.session_state.get("density_result")
    grid=density[1] if density and density[0]==density_key and st.checkbox("Yoğunluk konturlarını göster",value=True) else None
    n=len(records)
    neighbors=int(st.number_input("LOF komşu sayısı",2,n-1,min(20,n-1)))
    contamination=float(st.slider("LOF aykırı kayıt oranı",.01,.5,.05,.01))
    outlier_key=(signature,identity,neighbors,contamination)
    if st.button("Aykırı kayıtları hesapla"):
        st.session_state.pop("outlier_result",None)
        try:
            with st.spinner("2048B LOF hesaplanıyor"):
                st.session_state["outlier_result"]=(outlier_key,outliers(vectors,[r["row_id"] for r in records],neighbors,contamination))
        except Exception as exc:
            st.error(f"LOF başarısız: {exc}")
    result=st.session_state.get("outlier_result")
    flagged=()
    if result and result[0]==outlier_key:
        rows=result[1]
        lookup={r["row_id"]:r["text"] for r in records}
        flagged=tuple(r["row_id"] for r in rows if r["outlier"])
        st.metric("Aykırı kayıt adayı",len(flagged))
        st.caption("LOF skoru olasılık değildir. Yüksek skor yerel yoğunluk farkı gösterir; veri hatası kanıtı değildir.")
        only=st.checkbox("Yalnız aykırı adayları göster",value=True)
        shown=[r for r in rows if r["outlier"] or not only]
        st.dataframe(pd.DataFrame([{"Kimlik":r["row_id"],"Metin":lookup[r["row_id"]],"LOF":r["score"],"Aykırı aday":r["outlier"]} for r in shown]),hide_index=True)
        if not st.checkbox("Aykırı adayları haritada işaretle",value=True):
            flagged=()
    return grid,flagged
