import streamlit as st
import pandas as pd
from anlamatlasi.dataset import parse_dataset, DatasetError
from anlamatlasi.search import turkish_fold
from anlamatlasi.workspace import WORKSPACES,set_records,revision
st.set_page_config(page_title="AnlamAtlası",layout="wide")
st.title("AnlamAtlası")
workspace=st.sidebar.radio("Çalışma alanı",WORKSPACES,index=1,key="workspace")
records=st.session_state.get("dataset_records",[])
st.sidebar.caption(f"Etkin veri: {len(records)} kayıt")
if workspace=="Sistem ve Performans":
    from anlamatlasi.performance_ui import render_performance
    from anlamatlasi.advanced_ui import render_advanced
    render_performance()
    with st.expander("Yerel medya ve MCP bağlantısı"):
        render_advanced(records)
    st.stop()
if workspace=="Türkçe Dil Laboratuvarı":
    from anlamatlasi.linguistic_ui import render_linguistic
    render_linguistic()
    st.stop()
if workspace=="Benzerlik Laboratuvarı":
    from anlamatlasi.similarity_ui import render_similarity
    render_similarity(records)
    if records:
        from anlamatlasi.projection_ui import render
        with st.expander("Anlamsal arama ve komşular"):
            render(records,section="search")
    st.stop()
if workspace in ("Anlam Atlası","İzdüşüm Laboratuvarı"):
    from anlamatlasi.projection_ui import render
    if not records:
        st.info("Önce Veri Stüdyosu'nda veri yükleyin.")
    else:
        render(records,section="atlas" if workspace=="Anlam Atlası" else "projection")
    st.stop()
from anlamatlasi.persistence_ui import render_session
with st.expander("Oturum yönetimi"):
    render_session()
records=st.session_state.get("dataset_records",[])
st.header("Veri Stüdyosu")
file=st.file_uploader("Yerel veri dosyası",type=["csv","txt","json"])
if "restored_records" in st.session_state:
    records=st.session_state["restored_records"]
    st.caption("Geri yüklenen oturum etkin. Yeni veri için önce oturumu kapatın.")
elif file is not None:
    try:
        dataset=parse_dataset(file.getvalue(),file.name)
        column=st.selectbox("Metin sütunu",dataset.columns)
        records=dataset.select_text(column)
        set_records(st.session_state,records)
    except DatasetError as exc:
        st.error(f"Veri doğrulama hatası: {exc}")
        st.stop()
elif not records:
    st.info("CSV, TXT veya JSON dosyası yükleyin.")
    st.stop()
if st.button("Etkin veriyi kaldır",key="dataset:clear"):
    st.session_state.pop("restored_records",None)
    set_records(st.session_state,[])
    st.info("Veri kaldırıldı. Dosya seçimini de temizleyin.")
    st.stop()
st.metric("Geçerli metin",len(records))
query=st.text_input("Tabloda ara")
frame=pd.DataFrame([{"Satır kimliği":r["row_id"],"Metin":r["text"],**{"Metadata: "+k:str(v) for k,v in r["metadata"].items()}} for r in records])
if query and not frame.empty:
    frame=frame[frame["Metin"].map(turkish_fold).str.contains(turkish_fold(query),regex=False)]
st.dataframe(frame,use_container_width=True,hide_index=True)
from anlamatlasi.search_ui import render_literal
render_literal(records)
