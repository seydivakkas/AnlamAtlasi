"""Streamlit atlas view; selection payloads resolve by stable record ID."""
import pandas as pd
import streamlit as st
from .atlas import build_atlas, selected_ids, selected_records

def render_atlas(records, projection, revision, preferred_category=None, density=None, outlier_ids=(), visible_ids=None):
    st.subheader("Etkileşimli Anlam Atlası")
    from .visualization_ui import render_visual_controls
    from .visualization import style_points, cluster_label_trace
    visual = render_visual_controls()
    st.caption("Görsel yakınlık, orijinal embedding benzerliği değildir.")
    keys = sorted({k for r in records for k in r["metadata"]})
    category = st.selectbox("Kategori sütunu", [None, *keys], index=keys.index(preferred_category)+1 if preferred_category in keys else 0, format_func=lambda x: "Renklendirme yok" if x is None else x)
    mode = st.radio("Harita aracı", ["pan","zoom","select","lasso"], horizontal=True,
        format_func=lambda x: {"pan":"Kaydır","zoom":"Yakınlaştır","select":"Dikdörtgen","lasso":"Serbest seçim"}[x])
    scope = revision + ":" + projection.config.method
    state_key = "atlas_selection:" + scope
    generation_key = "atlas_generation:" + scope
    if st.button("Seçimi temizle", key="clear:"+scope):
        st.session_state[state_key] = ()
        st.session_state.pop("restored_active_selection",None)
        st.session_state.pop("restored_selection",None)
        st.session_state[generation_key] = st.session_state.get(generation_key,0)+1
    visible = set(projection.row_ids if visible_ids is None else visible_ids)
    indices = [i for i,key in enumerate(projection.row_ids) if key in visible]
    visible_rows = [r for r in records if r["row_id"] in visible]
    visible_order = [projection.row_ids[i] for i in indices]
    fig = build_atlas(visible_rows, projection.coordinates[indices], visible_order, category, mode, scope)
    style_points(fig, visual)
    renderer=st.radio("Çizim motoru",["Plotly / WebGL","WebGPU / WGSL"],horizontal=True,key="atlas:renderer")
    if renderer=="WebGPU / WGSL":
        from .advanced_ui import render_gpu
        palette=["#4285F4","#159F91","#D99130","#9474D0","#C65B43"]
        mapping={}
        for j,trace in enumerate(fig.data):
            c=palette[j%len(palette)]
            rgb=[int(c[i:i+2],16)/255 for i in (1,3,5)]
            for data in trace.customdata:
                mapping[data[0]]=rgb
        render_gpu(projection.coordinates[indices],visible_order,visual,[mapping[i] for i in visible_order])
        st.caption("Aşağıdaki Plotly atlası seçim ve analiz katmanları için kullanılabilir.")
    if visual.contours and density is not None and len(visible)==len(projection.row_ids):
        from .density import contour_trace
        fig.add_trace(contour_trace(density))
    if visual.outliers and outlier_ids:
        import plotly.graph_objects as go
        lookup = {r["row_id"]:r["text"] for r in records}
        flagged = set(outlier_ids)
        indices = [i for i,key in enumerate(projection.row_ids) if key in flagged and key in visible]
        fig.add_trace(go.Scattergl(x=projection.coordinates[indices,0],y=projection.coordinates[indices,1],
            mode="markers",name="LOF adayları",marker={"symbol":"diamond-open","size":13,"color":"#C65B43"},
            customdata=[[projection.row_ids[i]] for i in indices],text=[lookup[projection.row_ids[i]] for i in indices],
            hovertemplate="%{text}<extra>LOF adayı</extra>"))
    if visual.labels and preferred_category is not None:
        label_trace = cluster_label_trace(visible_rows, projection.coordinates[[i for i,key in enumerate(projection.row_ids) if key in visible]], visible_order, preferred_category)
        if len(label_trace.text):
            fig.add_trace(label_trace)
    if visual.contours and density is None:
        st.caption("Yoğunluk katmanı için önce KDE hesaplayın.")
    if visual.labels and preferred_category is None:
        st.caption("Küme etiketleri için önce kümeleme hesaplayın.")
    if not visual.points:
        st.caption("Embedding noktaları gizli; görünür aykırı işaretçiler seçilebilir.")
    restored_ids=set(st.session_state.get("restored_selection",()) or st.session_state.get("restored_active_selection",()))
    if restored_ids:
        for trace in fig.data:
            if trace.type=="scattergl" and trace.customdata is not None:
                trace.selectedpoints=[j for j,row in enumerate(trace.customdata) if row[0] in restored_ids]
    event = st.plotly_chart(fig, key="atlas:"+scope+":"+str(category)+":"+str(st.session_state.get(generation_key,0)),
        on_select="rerun", selection_mode=("points","box","lasso"), use_container_width=True,
        config={"scrollZoom":True,"displayModeBar":True,"displaylogo":False})
    ids = selected_ids(event, visible_order)
    restored=st.session_state.pop("restored_selection",())
    if restored and not ids:
        ids=tuple(i for i in restored if i in visible_order)
        st.session_state["restored_active_selection"]=ids
    elif ids:
        st.session_state.pop("restored_active_selection",None)
    elif st.session_state.get("restored_active_selection"):
        ids=tuple(i for i in st.session_state["restored_active_selection"] if i in visible_order)
    st.session_state[state_key] = ids
    st.session_state["atlas_selected_ids"] = ids
    st.session_state["atlas_selection_scope"] = revision
    st.metric("Seçili kayıt", len(ids))
    from .persistence_ui import render_exports
    render_exports(records,ids,fig)
    rows = selected_records(records, ids)
    if rows:
        st.dataframe(pd.DataFrame([{"Satır kimliği":r["row_id"],"Metin":r["text"]} for r in rows]), hide_index=True)
