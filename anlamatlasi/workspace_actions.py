"""Native Streamlit actions shared by the workspace headers."""
import json

import pandas as pd
import streamlit as st

from .persistence import csv_bytes, json_bytes, selected_rows
from .persistence_ui import render_session_restore, render_session_save
from .workspace import set_records


def clear_active_data():
    st.session_state.pop("restored_records", None)
    st.session_state.pop("dataset:source-name", None)
    st.session_state.pop("dataset:source", None)
    st.session_state.pop("dataset:pending-import", None)
    st.session_state["dataset:upload_generation"] = st.session_state.get("dataset:upload_generation", 0) + 1
    set_records(st.session_state, [])


def _render_reset(label, *, experiment=False, enabled=True, destructive=False):
    style = "toolbar-remove" if destructive else "toolbar-reset"
    with st.container(key=style), st.popover(label, disabled=not enabled, width="stretch"):
        if experiment:
            st.caption("Geçerli deney girdileri ve sonuçları temizlenecek.")
            if st.button("Deneyi sıfırla", type="primary"):
                for key in list(st.session_state):
                    if key.startswith("ling:"):
                        del st.session_state[key]
                st.rerun()
        else:
            st.caption("Etkin veri ve bu veriye bağlı analizler temizlenecek.")
            st.button("Onayla", type="primary", on_click=clear_active_data)


def _render_system_actions():
    from .performance import history

    refresh, report, export, reset = st.columns(4, gap="small")
    refresh.button("İzlemeyi yenile", icon=":material/refresh:", width="stretch")
    rows = history()
    report.download_button(
        "Rapor oluştur", json.dumps({"işlemler": rows}, ensure_ascii=False, indent=2),
        "performans-raporu.json", "application/json", icon=":material/assessment:",
        disabled=not rows, width="stretch",
    )
    export.download_button(
        "CSV dışa aktar", pd.DataFrame(rows).to_csv(index=False).encode("utf-8-sig"),
        "performans.csv", "text/csv", icon=":material/download:",
        disabled=not rows, width="stretch",
    )
    with reset:
        _render_reset("＋ Yeni çalışma")


def render_workspace_actions(workspace, records):
    if workspace == "Sistem ve Performans":
        _render_system_actions()
        return

    open_col, save_col, options_col, reset_col = st.columns(4, gap="small")
    with open_col.popover(
        "Oturumu yükle",
        icon=":material/folder_open:", width="stretch",
    ):
        if st.session_state.pop("toolbar:restored", False):
            st.success("Oturum verileri ve ayarları yüklendi.")
        if render_session_restore():
            st.session_state["toolbar:restored"] = True
            st.rerun()
    with save_col:
        render_session_save(show_disabled=True)
    with options_col.popover("Dışa aktar", icon=":material/download:", width="stretch", disabled=not records):
        selected = st.session_state.get("atlas_selected_ids", ()) if workspace == "Anlam Atlası" else ()
        rows = selected_rows(records, selected) or records
        st.download_button("Kayıtları CSV indir", csv_bytes(rows), "kayitlar.csv", "text/csv", key="toolbar:csv")
        st.download_button("Kayıtları JSON indir", json_bytes(rows), "kayitlar.json", "application/json", key="toolbar:json")
    if workspace == "Veri Stüdyosu":
        with reset_col:
            _render_reset("Etkin veriyi kaldır", enabled=bool(records), destructive=True)
    else:
        with reset_col:
            experiment = workspace == "Türkçe Dil Laboratuvarı"
            _render_reset("＋ Yeni deney" if experiment else "＋ Yeni çalışma", experiment=experiment)
