import streamlit as st
import pandas as pd
from anlamatlasi.dataset import parse_dataset, DatasetError
from anlamatlasi.search import turkish_fold

st.set_page_config(page_title="AnlamAtlası", layout="wide")
st.title("AnlamAtlası")
from anlamatlasi.similarity_ui import render_similarity
from anlamatlasi.linguistic_ui import render_linguistic
from anlamatlasi.advanced_ui import render_advanced
workspace=st.sidebar.radio("Çalışma alanı",["Veri Stüdyosu","Benzerlik Laboratuvarı","Türkçe Dil Laboratuvarı","Gelişmiş Entegrasyon","Sistem ve Performans"])
if workspace=="Sistem ve Performans":
    from anlamatlasi.performance_ui import render_performance
    render_performance()
    st.stop()
if workspace=="Gelişmiş Entegrasyon":
    render_advanced(st.session_state.get("dataset_records",()))
    st.stop()
if workspace=="Türkçe Dil Laboratuvarı":
    render_linguistic()
    st.stop()
if workspace=="Benzerlik Laboratuvarı":
    render_similarity(st.session_state.get("dataset_records",()))
    st.stop()
from anlamatlasi.persistence_ui import render_session
with st.expander("Oturum yönetimi",expanded=False):
    render_session()
st.caption("Veri Stüdyosu · M02")
file = st.file_uploader("Yerel veri dosyası", type=["csv", "txt", "json"])
if file is None and "restored_records" not in st.session_state:
    st.session_state.pop("dataset_records",None)
    st.info("CSV, TXT veya JSON dosyası yükleyin.")
    st.stop()
try:
    if "restored_records" in st.session_state:
        records=st.session_state["restored_records"]
        st.caption("Geri yüklenen oturum verisi kullanılıyor. Yeni dosya için oturumu kapatın.")
    else:
        dataset = parse_dataset(file.getvalue(), file.name)
        column = st.selectbox("Metin sütunu", dataset.columns)
        records = dataset.select_text(column)
except DatasetError as exc:
    st.session_state.pop("dataset_records",None)
    st.error(f"Veri doğrulama hatası: {exc}")
    st.stop()
st.metric("Geçerli metin", len(records))
if "restored_records" not in st.session_state:
    st.caption(f"Atlanan kayıt: {len(dataset.rows)-len(records)}")
query = st.text_input("Tabloda ara")
frame = pd.DataFrame([{"Satır kimliği": r["row_id"], "Metin": r["text"],
                       **{"Metadata: "+k: str(v) for k,v in r["metadata"].items()}}
                      for r in records])
if query:
    frame = frame[frame["Metin"].map(turkish_fold).str.contains(turkish_fold(query), regex=False)]
st.dataframe(frame, use_container_width=True, hide_index=True)
st.session_state["dataset_records"] = records

from anlamatlasi.search_ui import render_literal
with st.expander("Tam Metin Arama", expanded=False):
    render_literal(records)

from anlamatlasi.projection_ui import render
with st.expander("İzdüşüm Laboratuvarı", expanded=False):
    render(records)
