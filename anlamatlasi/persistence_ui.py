from dataclasses import asdict
import streamlit as st
from .persistence import encode_session,decode_session,selected_rows,csv_bytes,json_bytes,chart_html
from .visualization import VisualConfig
from .workspace import set_records

def render_exports(records,selected,fig):
    with st.expander("Dışa aktarma"):
        rows=selected_rows(records,selected)
        st.caption(f"Seçili kayıt: {len(rows)}")
        if rows:
            st.download_button("Seçili kayıtları CSV indir",csv_bytes(rows),"selected.csv","text/csv",key="export:csv")
            st.download_button("Seçili kayıtları JSON indir",json_bytes(rows),"selected.json","application/json",key="export:json")
        else:
            st.info("Dışa aktarmak için atlas üzerinde kayıt seçin.")
        st.download_button("Atlas grafiğini HTML indir",chart_html(fig),"atlas.html","text/html",key="export:html")

def render_session_save(*, show_disabled=False):
    records=st.session_state.get("dataset_records",[])
    if records:
        visual={k:st.session_state.get("visual:"+k,v) for k,v in asdict(VisualConfig()).items()}
        projection={k:st.session_state.get("saved_projection",{}).get(k,v) for k,v in {"neighbors":15,"distance":.1,"metric":"cosine","seed":42}.items()}
        allowed={r["row_id"] for r in records}
        selected=[i for i in st.session_state.get("atlas_selected_ids",()) if i in allowed]
        try:
            st.download_button("Oturumu kaydet",encode_session(records,selected,visual,projection,st.session_state.get("dataset:source")),"anlamatlasi.session.json","application/json",key="session:save",icon=":material/save:",width="stretch")
        except ValueError as exc:
            st.error(str(exc))
    elif show_disabled:
        st.button("Oturumu kaydet", disabled=True, key="session:save-disabled", width="stretch")


def render_session_restore():
    upload=st.file_uploader("Oturum dosyası aç",type=["json"],key="session:upload")
    if st.button("Oturumu geri yükle",disabled=upload is None,key="session:restore"):
        try:
            data=decode_session(upload.getvalue())
        except (ValueError,TypeError,UnicodeError,RecursionError) as exc:
            st.error(f"Oturum açılamadı: {exc}")
            return
        for key in list(st.session_state.keys()):
            if key.endswith("_result") or key.startswith(("document_index:","atlas_selection:","atlas_generation:","visual:","projection:")) or key in ("quality:result","sim:result","ling:result","atlas_selection_scope","restored_active_selection","new_projection_point"):
                del st.session_state[key]
        set_records(st.session_state,data["records"])
        st.session_state.pop("dataset:pending-import", None)
        st.session_state.pop("dataset:source", None)
        st.session_state.pop("dataset:source-name", None)
        if data.get("source"):
            st.session_state["dataset:source"] = data["source"]
        st.session_state["restored_records"]=data["records"]
        st.session_state["atlas_selected_ids"]=tuple(data["selected"])
        st.session_state["restored_selection"]=tuple(data["selected"])
        st.session_state["saved_projection"]=data["projection"]
        for k,v in data["visual"].items():
            st.session_state["visual:"+k]=v
        st.success("Oturum verileri ve ayarları yüklendi. İzdüşümü gerçek modelle yeniden hesaplayın.")
        return True
    return False


def render_session_close():
    if st.button("Geri yüklenen veriyi kapat",key="session:close"):
        for key in ("restored_records","dataset_records","restored_selection","atlas_selected_ids","projection_result","restored_active_selection","atlas_selection_scope","new_projection_point"):
            st.session_state.pop(key,None)


def render_session():
    st.subheader("Oturum yönetimi")
    render_session_save()
    render_session_restore()
    render_session_close()
