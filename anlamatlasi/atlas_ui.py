"""Streamlit atlas view; selection payloads resolve by stable record ID."""
import pandas as pd
import streamlit as st
from .atlas import build_atlas, selected_ids, selected_records
from .search import turkish_fold


_CATEGORY_COLORS = ("#6b32ef", "#0e79ea", "#11a855", "#e9a900", "#e75771", "#00aaa9", "#bf65e9")


def render_mismatch_panel(records, projection, vectors, selected_ids_list, scope_key):
    """Side-by-side projection vs 2048-D top-5 comparison, decision logging, and privacy-safe export."""
    if vectors is None or not selected_ids_list:
        return
    from .mismatch import (
        DECISIONS,
        compare_neighborhoods,
        export_decisions_csv,
        export_decisions_json,
        normalize_decision,
    )

    lookup = {r["row_id"]: r["text"] for r in records}
    valid_selected = [rid for rid in selected_ids_list if rid in projection.row_ids]
    if not valid_selected:
        return
    with st.container(border=True):
        st.subheader("Yanlış Eşleşme İncelemesi (Harita vs. 2048B Uzay)")
        active_id = (
            valid_selected[0]
            if len(valid_selected) == 1
            else st.selectbox(
                "İncelenecek seçili kayıt",
                valid_selected,
                format_func=lambda rid: f"{rid} — {lookup.get(rid, '')[:80]}",
                key=f"mismatch:source:{scope_key}",
            )
        )
        comp = compare_neighborhoods(records, projection, vectors, active_id, k=5)
        st.caption(
            f"Referans: `{active_id}` — Örtüşme: **{comp['overlap_count']}/{comp['k']}** "
            f"({comp['overlap_rate']:.0%}) · Harita-özel: {len(comp['only_in_projection'])} · 2048B-özel: {len(comp['only_in_embedding'])}"
        )
        col_proj, col_emb = st.columns(2, gap="small")
        with col_proj:
            st.markdown("**Haritada (Projeksiyon) En Yakın 5 Kayıt**")
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "Kimlik": row["row_id"],
                            "Uzaklık": round(row["projection_distance"], 4),
                            "Durum": "Ortak" if row["in_both"] else "Yalnız haritada",
                            "Metin": row["text"],
                        }
                        for row in comp["projection_neighbors"]
                    ]
                ),
                hide_index=True,
                width="stretch",
            )
        with col_emb:
            st.markdown("**Orijinal 2048B Uzayda En Yakın 5 Kayıt**")
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "Kimlik": row["row_id"],
                            "Kosinüs": round(row["similarity"], 4),
                            "Durum": "Ortak" if row["in_both"] else "Yalnız 2048B",
                            "Metin": row["text"],
                        }
                        for row in comp["embedding_neighbors"]
                    ]
                ),
                hide_index=True,
                width="stretch",
            )

        candidate_ids = list(
            dict.fromkeys(
                [r["row_id"] for r in comp["projection_neighbors"]]
                + [r["row_id"] for r in comp["embedding_neighbors"]]
            )
        )
        if candidate_ids:
            c1, c2, c3, c4 = st.columns([1.8, 1.1, 1.8, 0.9], vertical_alignment="bottom")
            target_id = c1.selectbox(
                "Aday eşleşme",
                candidate_ids,
                format_func=lambda rid: f"{rid} — {lookup.get(rid, '')[:60]}",
                key=f"mismatch:target:{scope_key}:{active_id}",
            )
            decision = c2.selectbox(
                "Uzman kararı",
                list(DECISIONS),
                key=f"mismatch:decision:{scope_key}:{active_id}",
            )
            rationale = c3.text_input(
                "Kısa gerekçe",
                placeholder="Örn. olumsuzluk nedeniyle farklı işlem gerekir…",
                key=f"mismatch:rationale:{scope_key}:{active_id}",
            )
            if c4.button("Kararı kaydet", type="primary", key=f"mismatch:save:{scope_key}:{active_id}", width="stretch"):
                entry = normalize_decision(active_id, target_id, decision, rationale)
                saved = list(st.session_state.get("mismatch_decisions", []))
                saved = [d for d in saved if not (d["kayit_id"] == active_id and d["hedef_id"] == target_id)]
                saved.append(entry)
                st.session_state["mismatch_decisions"] = saved
                st.success(f"Karar kaydedildi: {decision}")

        saved_decisions = st.session_state.get("mismatch_decisions", [])
        if saved_decisions:
            st.markdown(f"**Kaydedilen Kararlar ({len(saved_decisions)})**")
            st.dataframe(pd.DataFrame(saved_decisions), hide_index=True, width="stretch")
            omit_text = st.checkbox(
                "Metinleri hariç tut (yalnızca kayit_id, karar, gerekce dışa aktar — veri gizliliği)",
                value=True,
                key=f"mismatch:privacy:{scope_key}",
            )
            d1, d2, d3 = st.columns([1.2, 1.2, 1.0])
            d1.download_button(
                "Kararları JSON indir",
                export_decisions_json(saved_decisions, records=records, include_text=not omit_text),
                "anlamatlasi-kararlar.json",
                "application/json",
                key=f"mismatch:export-json:{scope_key}",
                width="stretch",
            )
            d2.download_button(
                "Kararları CSV indir",
                export_decisions_csv(saved_decisions, records=records, include_text=not omit_text),
                "anlamatlasi-kararlar.csv",
                "text/csv",
                key=f"mismatch:export-csv:{scope_key}",
                width="stretch",
            )
            if d3.button("Kararları temizle", key=f"mismatch:clear:{scope_key}", width="stretch"):
                st.session_state["mismatch_decisions"] = []
                st.rerun()


def render_atlas_3d(records, projection, signature, preferred_category, vectors=None):
    from .persistence_ui import render_exports

    canvas, controls = st.columns([2.6, 1], gap="small")
    lookup = {row["row_id"]: row for row in records}
    indices = [index for index, row_id in enumerate(projection.row_ids) if row_id in lookup]
    row_ids = [projection.row_ids[index] for index in indices]
    fields = sorted({key for row in records for key in row["metadata"]})
    default = preferred_category or next((key for key in fields if turkish_fold(key) == "kategori"), None)
    method = projection.config.method
    key = f"atlas:3d:{signature}:{method}"
    with controls, st.container(border=True):
        st.subheader("3B Görünüm")
        field = st.selectbox("Kategori sütunu", [None, *fields],
                             index=fields.index(default) + 1 if default in fields else 0,
                             format_func=lambda item: item or "Renklendirme yok")
        selected = st.multiselect("Kayıt seç", row_ids, format_func=lambda row_id: lookup[row_id]["text"],
                                  key=key + ":selection")
        st.caption("Kutu ve serbest seçim ile yoğunluk konturları 2B görünümde kullanılabilir.")
    fig = build_atlas(records, projection.coordinates[indices], row_ids, field, revision=key)
    fig.update_layout(template="plotly_white", height=475, margin=dict(l=0, r=0, t=8, b=0),
                      colorway=_CATEGORY_COLORS, scene=dict(xaxis_title=f"{method}-1",
                      yaxis_title=f"{method}-2", zaxis_title=f"{method}-3"))
    with canvas:
        st.subheader(f"3B Anlam Haritası ({method})")
        st.caption("Sürükleyerek döndürün, tekerlekle yakınlaştırın. Koordinatlar anlamsal benzerlik skoru değildir.")
        st.plotly_chart(fig, key=key, width="stretch")
    with controls:
        render_exports(records, selected, fig)
    if selected and vectors is not None:
        render_mismatch_panel(records, projection, vectors, selected, key)
    st.session_state["atlas_selected_ids"] = tuple(selected)
    return tuple(selected)


def render_atlas(records, projection, revision, preferred_category=None, density=None, outlier_ids=(), visible_ids=None, vectors=None):
    from .visualization import cluster_label_trace, style_points
    from .visualization_ui import render_visual_controls

    canvas_col, ctrl_col = st.columns([2.6, 1.0], gap="small")
    tools = ctrl_col.container(height=535, border=True)
    scope = revision + ":" + projection.config.method
    state_key = "atlas_selection:" + scope
    generation_key = "atlas_generation:" + scope

    with tools:
        st.subheader("Katmanlar ve görünüm")
        keys = sorted({k for r in records for k in r["metadata"]})
        default_category = preferred_category or next(
            (key for key in keys if turkish_fold(key) in {"kategori", "category"}), None
        )
        category = st.selectbox(
            "Kategori sütunu",
            [None, *keys],
            index=keys.index(default_category) + 1 if default_category in keys else 0,
            format_func=lambda x: "Renklendirme yok" if x is None else x,
        )
        with st.popover("Harita Araçları", width="stretch"):
            mode = st.radio(
                "Harita aracı",
                ["pan", "zoom", "select", "lasso"],
                horizontal=True,
                format_func=lambda x: {"pan": "Kaydır", "zoom": "Yakınlaştır", "select": "Dikdörtgen", "lasso": "Serbest"}[x],
            )
            renderer = st.radio("Çizim motoru", ["Plotly / WebGL", "WebGPU / WGSL"], horizontal=True, key="atlas:renderer")
            if st.button("Seçimi temizle", key="clear:" + scope, width="stretch"):
                st.session_state[state_key] = ()
                st.session_state.pop("restored_active_selection", None)
                st.session_state.pop("restored_selection", None)
                st.session_state[generation_key] = st.session_state.get(generation_key, 0) + 1
        visual = render_visual_controls()

    visible = set(projection.row_ids if visible_ids is None else visible_ids)
    indices = [i for i, key in enumerate(projection.row_ids) if key in visible]
    visible_rows = [r for r in records if r["row_id"] in visible]
    visible_order = [projection.row_ids[i] for i in indices]
    fig = build_atlas(visible_rows, projection.coordinates[indices], visible_order, category, mode, scope)
    method = projection.config.method
    fig.update_layout(
        template="plotly_white", margin=dict(l=16, r=16, t=16, b=16), height=475,
        colorway=_CATEGORY_COLORS, xaxis_title=f"{method}-1", yaxis_title=f"{method}-2",
        legend=dict(orientation="h", x=0, y=-0.13),
    )
    style_points(fig, visual)

    with canvas_col:
        st.subheader(f"2B Anlam Haritası ({projection.config.method})")
        st.caption("Görsel yakınlık, orijinal 2048B embedding benzerliği değildir.")
        if renderer == "WebGPU / WGSL":
            from .advanced_ui import render_gpu

            mapping = {}
            for j, trace in enumerate(fig.data):
                c = _CATEGORY_COLORS[j % len(_CATEGORY_COLORS)]
                rgb = [int(c[i : i + 2], 16) / 255 for i in (1, 3, 5)]
                for data in trace.customdata:
                    mapping[data[0]] = rgb
            render_gpu(projection.coordinates[indices], visible_order, visual, [mapping[i] for i in visible_order])
            st.caption("Aşağıdaki Plotly atlası seçim ve analiz katmanları için kullanılabilir.")
        if visual.contours and density is not None and len(visible) == len(projection.row_ids):
            from .density import contour_trace

            fig.add_trace(contour_trace(density))
        if visual.outliers and outlier_ids:
            import plotly.graph_objects as go

            lookup = {r["row_id"]: r["text"] for r in records}
            flagged = set(outlier_ids)
            out_indices = [i for i, key in enumerate(projection.row_ids) if key in flagged and key in visible]
            fig.add_trace(
                go.Scattergl(
                    x=projection.coordinates[out_indices, 0],
                    y=projection.coordinates[out_indices, 1],
                    mode="markers",
                    name="LOF adayları",
                    marker={"symbol": "diamond-open", "size": 13, "color": "#C65B43"},
                    customdata=[[projection.row_ids[i]] for i in out_indices],
                    text=[lookup[projection.row_ids[i]] for i in out_indices],
                    hovertemplate="%{text}<extra>LOF adayı</extra>",
                )
            )
        if visual.labels and preferred_category is not None:
            label_trace = cluster_label_trace(
                visible_rows,
                projection.coordinates[[i for i, key in enumerate(projection.row_ids) if key in visible]],
                visible_order,
                preferred_category,
            )
            if len(label_trace.text):
                fig.add_trace(label_trace)
        if visual.contours and density is None:
            st.caption("Yoğunluk katmanı için önce Kümeleme ve Yoğunluk sekmesinde KDE hesaplayın.")
        if visual.labels and preferred_category is None:
            st.caption("Küme etiketleri için önce Kümeleme ve Yoğunluk sekmesinde kümeleme hesaplayın.")
        if not visual.points:
            st.caption("Embedding noktaları gizli; görünür aykırı işaretçiler seçilebilir.")
        restored_ids = set(
            st.session_state.get("restored_selection", ()) or st.session_state.get("restored_active_selection", ())
        )
        if restored_ids:
            for trace in fig.data:
                if trace.type == "scattergl" and trace.customdata is not None:
                    trace.selectedpoints = [j for j, row in enumerate(trace.customdata) if row[0] in restored_ids]
        event = st.plotly_chart(
            fig,
            key="atlas:" + scope + ":" + str(category) + ":" + str(st.session_state.get(generation_key, 0)),
            on_select="rerun",
            selection_mode=("points", "box", "lasso"),
            width="stretch",
            config={"scrollZoom": True, "displayModeBar": True, "displaylogo": False},
        )

    ids = selected_ids(event, visible_order)
    restored = st.session_state.pop("restored_selection", ())
    if restored and not ids:
        ids = tuple(i for i in restored if i in visible_order)
        st.session_state["restored_active_selection"] = ids
    elif ids:
        st.session_state.pop("restored_active_selection", None)
    elif st.session_state.get("restored_active_selection"):
        ids = tuple(i for i in st.session_state["restored_active_selection"] if i in visible_order)
    st.session_state[state_key] = ids
    st.session_state["atlas_selected_ids"] = ids
    st.session_state["atlas_selection_scope"] = revision

    with tools:
        st.metric("Seçili kayıt", len(ids))
        from .persistence_ui import render_exports

        render_exports(records, ids, fig)

    rows = selected_records(records, ids)
    if rows:
        with canvas_col:
            st.dataframe(
                pd.DataFrame([{"Satır kimliği": r["row_id"], "Metin": r["text"]} for r in rows]),
                hide_index=True,
                width="stretch",
            )
    if ids and vectors is not None:
        render_mismatch_panel(records, projection, vectors, ids, scope)
    return ids
