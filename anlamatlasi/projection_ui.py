"""Projection workspace using only real local model output."""
import hashlib
import json
from pathlib import Path
import pandas as pd
import plotly.express as px
import streamlit as st
from .embedding import Engine, Settings
from .projection import ProjectionConfig, compare

def render(records,section="all"):
    from .workspace import revision
    from .performance import timed
    st.header({"atlas":"Anlam Atlası","search":"Arama altyapısı"}.get(section,"İzdüşüm Laboratuvarı"))
    st.caption("2B koordinatlar anlamsal benzerlik skoru değildir.")
    if len(records) < 4:
        st.warning("PCA ve UMAP karşılaştırması için en az dört kayıt gerekli.")
        return
    for key,default in (("projection:path","models/Bilge-embedding-1B"),("projection:device","auto"),("projection:reviewed",False)):
        if key not in st.session_state:
            st.session_state[key]=st.session_state.get("shared:"+key,default)
    path = st.text_input("Yerel Bilge model dizini",key="projection:path")
    reviewed = st.checkbox("Yerel modelin özel Python kodlarını inceledim",key="projection:reviewed")
    device = st.selectbox("İşlem birimi", ["auto", "cpu", "cuda"],key="projection:device")
    for key in ("projection:path","projection:device","projection:reviewed"):
        st.session_state["shared:"+key]=st.session_state[key]
    saved=st.session_state.get("saved_projection",{})
    neighbors = st.slider("UMAP n_neighbors", 2, min(100, len(records)-1), min(saved.get("neighbors",15),100,len(records)-1),key="projection:neighbors")
    distance = st.slider("UMAP min_dist", 0.0, 1.0, float(saved.get("distance",.1)), 0.05,key="projection:distance")
    metric = st.selectbox("UMAP metriği", ["cosine", "euclidean", "manhattan"],index=["cosine","euclidean","manhattan"].index(saved.get("metric","cosine")),key="projection:metric")
    seed = int(st.number_input("Random seed", 0, 2**32-1, saved.get("seed",42),key="projection:seed"))
    st.session_state["saved_projection"]={"neighbors":neighbors,"distance":distance,"metric":metric,"seed":seed}
    ids = [r["row_id"] for r in records]
    texts = [r["text"] for r in records]
    signature = hashlib.sha256(json.dumps([revision(records), ids, texts, path, device, neighbors, distance, metric, seed, reviewed], ensure_ascii=False).encode()).hexdigest()
    if st.button("Gerçek embedding ve izdüşüm hesapla", disabled=not reviewed):
        st.session_state.pop("new_projection_point",None)
        st.session_state.pop("quality:result", None)
        st.session_state.pop("semantic_result", None)
        st.session_state.pop("cluster_result", None)
        st.session_state.pop("density_result", None)
        st.session_state.pop("outlier_result", None)
        for key in list(st.session_state.keys()):
            if key.startswith("document_index:"):
                del st.session_state[key]
        st.session_state.pop("projection_result", None)
        engine = Engine(Settings(Path(path), device=device, allow_custom_code=reviewed))
        try:
            with st.spinner("Bilge ve izdüşüm hesaplanıyor"):
                vectors = engine.encode(texts, prompt="sts")
                pca, umap = compare(vectors, ids, ProjectionConfig("UMAP", neighbors, distance, metric, seed))
                st.session_state["projection_result"] = (signature, pca, umap, engine.identity, vectors)
        except Exception as exc:
            st.error(f"Hesaplama başarısız: {type(exc).__name__}: {exc}")
        finally:
            engine.close()
    result = st.session_state.get("projection_result")
    if not result or result[0] != signature:
        st.info("Güncel ayarlarla gerçek model çıktısı henüz hesaplanmadı.")
        return
    _, pca, umap, identity, vectors = result
    if section=="search":
        from .search_ui import render_semantic
        render_semantic(records,vectors,signature,Settings(Path(path),device=device,allow_custom_code=reviewed),identity,st.session_state.get("atlas_selected_ids",()))
        return
    if section=="atlas":
        render_atlas_section(records,vectors,signature,identity,pca,umap,path,device,reviewed)
        return
    mode = st.radio("Görünüm", ["PCA", "UMAP", "Karşılaştırma"], horizontal=True)
    st.caption(f"Model SHA-256: {identity}")
    new_text = st.text_input("Mevcut haritaya yerleştirilecek yeni cümle")
    stored=st.session_state.get("new_projection_point")
    new_points=stored[2] if stored and stored[:2]==(signature,new_text) else {}
    if st.button("Yeni cümleyi yerleştir", disabled=not new_text.strip()):
        st.session_state.pop("new_projection_point",None)
        new_points={}
        engine = Engine(Settings(Path(path), device=device, allow_custom_code=reviewed))
        try:
            v = engine.encode([new_text], prompt="sts")
            if engine.identity != identity:
                raise ValueError("Model değişti; haritayı yeniden hesaplayın")
            new_points = {"PCA": pca.transform(v)[0], "UMAP": umap.transform(v)[0]}
            st.session_state["new_projection_point"]=(signature,new_text,new_points)
        except Exception as exc:
            st.error(str(exc))
        finally:
            engine.close()
    if mode in ("PCA", "Karşılaştırma"):
        st.caption(f"PCA açıklanan varyans: {sum(pca.explained_variance):.2%}")
    models = [pca, umap] if mode == "Karşılaştırma" else [pca if mode == "PCA" else umap]
    columns = st.columns(len(models))
    for col, model in zip(columns, models):
        name = model.config.method
        frame = pd.DataFrame({"x": model.coordinates[:,0], "y": model.coordinates[:,1], "Metin": texts, "ID": ids})
        fig = px.scatter(frame, x="x", y="y", hover_data=["Metin", "ID"], title=name)
        if name in new_points:
            point = new_points[name]
            fig.add_scatter(x=[point[0]], y=[point[1]], mode="markers", name="Yeni cümle", marker={"size":12,"symbol":"diamond"}, text=[new_text])
        col.plotly_chart(fig, use_container_width=True, key="projection_"+name)
        from .persistence import chart_html
        col.download_button(name+" HTML indir",chart_html(fig),name+".html","text/html",key="export:projection:"+name)

    from .linguistic_ui import render_quality
    render_quality(vectors,pca,umap,signature,identity)

    if section=="projection":
        return
    render_atlas_section(records,vectors,signature,identity,pca,umap,path,device,reviewed)

def render_atlas_section(records,vectors,signature,identity,pca,umap,path,device,reviewed):
    from .atlas_ui import render_atlas
    atlas_model = st.radio("Atlas izdüşümü", ["PCA", "UMAP"], horizontal=True)
    from .clustering_ui import render_clusters
    atlas_records, cluster_key = render_clusters(records, vectors, signature, identity)
    active_projection = pca if atlas_model == "PCA" else umap
    from .density_ui import render_density
    grid, flagged = render_density(records, vectors, active_projection, signature, identity)
    from .linked_ui import controls, chart_panel
    filtered = controls(atlas_records, signature)
    from .dashboard_ui import render_dashboard
    with st.expander("Dashboard Stüdyosu"):
        filtered=render_dashboard(filtered,signature)
    prior = st.session_state.get("atlas_selected_ids", ()) if st.session_state.get("atlas_selection_scope")==signature else ()
    linked, summary_config = chart_panel(filtered, signature, prior, defer_summary=True)
    visible = tuple(r["row_id"] for r in linked)
    render_atlas(atlas_records, active_projection, signature, preferred_category=cluster_key, density=grid, outlier_ids=flagged, visible_ids=visible)
    from .linked_ui import render_summary
    render_summary(linked,st.session_state.get("atlas_selected_ids",()),summary_config)
    st.caption("Filtreli görünümde tam veri KDE konturu gizlenir; model ve izdüşüm yeniden hesaplanmaz.")


