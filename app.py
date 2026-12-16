from pathlib import Path

import pandas as pd
import streamlit as st
from anlamatlasi.dataset import DatasetError, parse_dataset
from anlamatlasi.search import turkish_fold
from anlamatlasi.theme import (
    apply_theme,
    render_empty_state,
    render_application_bar,
    render_sidebar_status,
    render_workspace_header,
)
from anlamatlasi.workspace import ALL_WORKSPACES, WORKSPACES, set_records
from anlamatlasi.workspace_actions import render_workspace_actions

st.set_page_config(
    page_title="AnlamAtlası",
    layout="wide",
    initial_sidebar_state="expanded",
)
apply_theme()

render_application_bar()
workspace = st.sidebar.radio(
    "Çalışma alanı",
    ALL_WORKSPACES,
    index=1,
    key="workspace",
    label_visibility="collapsed",
)
records = st.session_state.get("dataset_records", [])
projection_ready = bool(st.session_state.get("projection_result"))
render_sidebar_status(len(records), projection_ready)

WORKSPACE_META = {
    "Anlam Atlası": (
        "Anlam Atlası",
        "2B embedding haritası, katman yönetimi, kümeleme, yoğunluk ve bağlantılı dashboard analizi.",
    ),
    "Veri Stüdyosu": (
        "Veri Stüdyosu",
        "Yerel CSV, TXT ve JSON veri yükleme, Türkçe arama, metadata inceleme ve oturum yönetimi.",
    ),
    "Benzerlik Laboratuvarı": (
        "Benzerlik Laboratuvarı",
        "2048 boyutlu orijinal vektörler üzerinde kosinüs benzerliği, eşik matrisi ve anlamsal arama.",
    ),
    "İzdüşüm Laboratuvarı": (
        "İzdüşüm Laboratuvarı",
        "PCA ve UMAP izdüşüm karşılaştırması, yeni cümle yerleştirme ve Trustworthiness ölçümü.",
    ),
    "Türkçe Dil Laboratuvarı": (
        "Türkçe Dil Laboratuvarı",
        "Bilge-embedding-1B modelinin Türkçe morfoloji, eş anlam ve bağlam davranışları için keşif deneyleri.",
    ),
    "Sistem ve Performans": (
        "Sistem ve Performans",
        "Gerçek zamanlı CPU, RAM, GPU/VRAM telemetrisi, işlem süreleri, yerel medya ve stdio MCP bağlantısı.",
    ),
    "Yükselen Konular": (
        "Yükselen Konular",
        "İki dönemin birleşik konu kümelemesi, toplam talepler içindeki pay (%) ve yüzde puan (pp) değişimi analizi.",
    ),
    "Bilgi Bankası Eksik Analizi": (
        "Bilgi Bankası Eksik Analizi",
        "Destek talepleri ile yardım makaleleri arasındaki kapsama boşlukları ve editör aksiyon kararları.",
    ),
    "Arama Davranışı Testi": (
        "Arama Davranışı Testi",
        "Türkçe yazım/ifade değişmezliği (invariance) ve yönlü anlam değişimi (directional) arama sıralama testleri.",
    ),
    "Belge Paragraf Arama": (
        "Belge Paragraf Arama",
        "Bölüm başlığı korumalı paragraf parçalama, bağlamsal kaynak paragraf bulma ve Hit@3 değerlendirmesi.",
    ),
}

title, subtitle = WORKSPACE_META[workspace]
extra_badges = (("İzdüşüm Hazır", "aa-badge-ok"),) if projection_ready else ()
with st.container(key="workspace-header"):
    heading_col, action_col = st.columns([1.18, 1.0], gap="small", vertical_alignment="center")
    with heading_col:
        render_workspace_header(title, subtitle, len(records), extra_badges)
    with action_col:
        render_workspace_actions(workspace, records)

if workspace == "Yükselen Konular":
    from anlamatlasi.emerging_topics_ui import render_emerging_topics

    render_emerging_topics(records)
    st.stop()

if workspace == "Bilgi Bankası Eksik Analizi":
    from anlamatlasi.kb_gap_ui import render_kb_gap

    render_kb_gap(records)
    st.stop()

if workspace == "Arama Davranışı Testi":
    from anlamatlasi.search_behavior_ui import render_search_behavior

    render_search_behavior(records)
    st.stop()

if workspace == "Belge Paragraf Arama":
    from anlamatlasi.doc_passage_ui import render_doc_passage

    render_doc_passage()
    st.stop()

if workspace == "Sistem ve Performans":
    from anlamatlasi.advanced_ui import render_advanced
    from anlamatlasi.performance_ui import render_performance

    performance_col, tools_col = st.columns([2.65, 1.15], gap="small")
    with performance_col:
        render_performance(header_actions=True)
    with tools_col:
        render_advanced(records, stacked=True)
    st.stop()

if workspace == "Türkçe Dil Laboratuvarı":
    from anlamatlasi.linguistic_ui import render_linguistic

    render_linguistic()
    st.stop()

if workspace == "Benzerlik Laboratuvarı":
    from anlamatlasi.similarity_ui import render_similarity

    if records:
        from anlamatlasi.projection_ui import render

        def render_search():
            st.subheader("Anlamsal Arama")
            render(records, section="search")

        render_similarity(records, search=render_search)
    else:
        render_similarity(records)
    st.stop()

if workspace in ("Anlam Atlası", "İzdüşüm Laboratuvarı"):
    from anlamatlasi.projection_ui import render

    if not records:
        render_empty_state(
            "Etkin veri seti yüklenmedi",
            "Bu çalışma alanını kullanmak için önce sol menüden Veri Stüdyosu'na geçerek yerel bir CSV, TXT veya JSON dosyası yükleyin.",
        )
    else:
        render(records, section="atlas" if workspace == "Anlam Atlası" else "projection")
    st.stop()

# Veri Stüdyosu
from anlamatlasi.search_ui import render_literal
from anlamatlasi.dataset_import_ui import render_import

ctrl_col, main_col, summary_col = st.columns([1.05, 3.25, 1.2], gap="small")

with ctrl_col:
    with st.container(border=True):
        st.subheader("Veri Kümesi")
        if not records and st.button("Örnek veriyi aç", key="dataset:example", type="primary", width="stretch"):
            sample = Path(__file__).resolve().parent / "examples" / "turkce-kategoriler.csv"
            try:
                set_records(st.session_state, parse_dataset(sample.read_bytes(), sample.name).select_text("Metin"))
                st.session_state["dataset:source-name"] = sample.name
                st.session_state.pop("dataset:source", None)
                st.session_state.pop("dataset:pending-import", None)
                st.rerun()
            except (OSError, DatasetError) as exc:
                st.error(f"Örnek veri açılamadı: {exc}")
with main_col:
    render_import()
records = st.session_state.get("dataset_records", records)
meta_keys = sorted({key for row in records for key in row["metadata"]})

def open_projection():
    st.session_state["workspace"] = "İzdüşüm Laboratuvarı"


if records:
    with ctrl_col:
        st.button("İzdüşümü hesapla", key="dataset:open-projection", type="primary", width="stretch",
                  on_click=open_projection)

selected_record = None

with main_col:
    if not records:
        render_empty_state(
            "Bir veri kümesiyle başlayın",
            "Örnek Türkçe metinleri açın veya kendi CSV, TXT, JSON, JSONL veya Parquet dosyanızı yükleyin.",
        )
    else:
        source_name = "Oturum verisi" if "restored_records" in st.session_state else st.session_state.get("dataset:source-name", "Etkin veri")
        st.subheader(f"Veri Kümesi · {source_name}")
        source = st.session_state.get("dataset:source")
        if source:
            for field, label in (("filename", "Dosya"), ("name", "Veri kümesi"), ("url", "Kaynak"),
                                 ("revision", "Sürüm"), ("license", "Lisans")):
                if source.get(field):
                    st.text(f"{label} · {source[field]}")
        tab_table, tab_search = st.tabs(["Etkileşimli Veri Tablosu", "Tam Metin Arama"])
        with tab_table:
            query = st.text_input(
                "Tabloda hızlı filtrele",
                placeholder="Türkçe kelime veya ifade yazın…",
            )
            frame = pd.DataFrame(
                [
                    {
                        "Satır kimliği": r["row_id"],
                        "Metin": r["text"],
                        **{"Metadata: " + k: str(v) for k, v in r["metadata"].items()},
                    }
                    for r in records
                ]
            )
            if query and not frame.empty:
                frame = frame[
                    frame["Metin"].map(turkish_fold).str.contains(turkish_fold(query), regex=False)
                ]
                st.caption(f"Filtre sonucu: {len(frame)} / {len(records)} kayıt")
            table = st.dataframe(
                frame,
                width="stretch",
                hide_index=True,
                height=400,
                on_select="rerun",
                selection_mode="single-row",
                column_config={
                    "Satır kimliği": st.column_config.TextColumn(width=112),
                    "Metin": st.column_config.TextColumn(width=280),
                    **{f"Metadata: {key}": st.column_config.TextColumn(key, width=88) for key in meta_keys},
                },
            )
            selected_rows = table.selection.rows
            if selected_rows and selected_rows[0] < len(frame):
                record_id = frame.iloc[selected_rows[0]]["Satır kimliği"]
                selected_record = next(row for row in records if row["row_id"] == record_id)
        with tab_search:
            render_literal(records)


with summary_col:
    with st.container(border=True):
        st.subheader("Veri Kümesi Özeti")
        if records:
            avg_words = sum(len(row["text"].split()) for row in records) / len(records)
            st.metric("Geçerli metin", len(records))
            st.metric("Metadata alanı", len(meta_keys))
            st.metric("Ortalama kelime sayısı", f"{avg_words:.1f}".replace(".", ","))
        else:
            st.caption("Veri yüklendiğinde kayıt ve metin istatistikleri burada görünür.")

    if records:
        with st.container(border=True):
            st.subheader("Seçili Kayıt Önizlemesi")
            if selected_record is None:
                st.caption("Metni ve metadata bilgilerini görmek için tablodan bir satır seçin.")
            else:
                st.caption(f'Satır kimliği · {selected_record["row_id"]}')
                for key, value in selected_record["metadata"].items():
                    st.text(f"{key} · {value}")
                st.text(selected_record["text"])


if records and meta_keys:
    preferred = ["kategori", "kaynak", "yıl"]
    ordered_fields = sorted(meta_keys, key=lambda key: (
        preferred.index(turkish_fold(key)) if turkish_fold(key) in preferred else len(preferred), key,
    ))
    with main_col, st.container(border=True):
        st.subheader("Veri Kümesi İstatistikleri")
        charts = st.columns(min(3, len(ordered_fields)), gap="small")
        for index, chart in enumerate(charts):
            with chart:
                field = st.selectbox("Dağılım alanı", ordered_fields, index=index, key=f"dataset:distribution:{index}")
                labels = pd.Series([str(row["metadata"].get(field, "Eksik")) for row in records], name=field)
                counts = labels.value_counts().head(10).rename("Kayıt sayısı")
                if turkish_fold(field) == "kaynak" and labels.nunique() <= 10:
                    import plotly.express as px

                    figure = px.pie(
                        counts.reset_index(), names=field, values="Kayıt sayısı", hole=0.6,
                        color_discrete_sequence=["#6234df", "#6ba1f2", "#66ce8a", "#c2a9fb"],
                    )
                    figure.update_layout(
                        template="plotly_white", margin=dict(t=6, b=4, l=8, r=8), height=190,
                        legend=dict(orientation="h", y=-0.1),
                    )
                    st.plotly_chart(figure, key=f"dataset:source-distribution:{index}", width="stretch")
                else:
                    st.bar_chart(counts, horizontal=turkish_fold(field) != "yıl", color="#6234df", height=190)
