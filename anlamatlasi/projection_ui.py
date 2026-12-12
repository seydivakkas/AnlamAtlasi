"""Projection workspace using only real local model output."""
import hashlib
import json
from dataclasses import replace
from pathlib import Path
import pandas as pd
import plotly.express as px
import streamlit as st
from .embedding import Engine, Settings
from .model_ui import model_blocker, model_settings, render_model_settings
from .projection import ProjectionConfig, compare
from .search import turkish_fold

def open_atlas(method, dimension):
    st.session_state["atlas:method"] = method
    st.session_state["atlas:view-dimension"] = dimension
    st.session_state["workspace"] = "Anlam Atlası"


def three_dimensional(vectors, umap, signature, identity):
    key = (signature, identity)
    cached = st.session_state.get("projection_3d_result")
    if cached and cached[0] == key:
        return cached[1]
    try:
        with st.spinner("Bilge vektörlerinden 3B PCA ve UMAP hesaplanıyor…"):
            models = compare(vectors, umap.row_ids, replace(umap.config, dimensions=3))
    except Exception as exc:
        st.error(f"3B izdüşüm hesaplanamadı: {exc}")
        return None
    st.session_state["projection_3d_result"] = (key, models)
    return models


def render(records, section="all"):
    from .workspace import revision

    if len(records) < 4:
        st.warning("PCA ve UMAP karşılaştırması için en az dört kayıt gerekli.")
        return

    if section == "projection":
        settings_col, charts_col, legend_col = st.columns([1.05, 3.65, 0.95], gap="small")
    else:
        settings_col = st.expander("Yerel model ve izdüşüm ayarları", expanded=not bool(st.session_state.get("projection_result")))
        charts_col = legend_col = None

    saved = st.session_state.get("saved_projection", {})
    with settings_col, st.container(border=True):
        if section == "projection":
            st.subheader("İzdüşüm Ayarları")
        path, device, reviewed = model_settings() if section == "search" else render_model_settings()
        blocker = model_blocker(path, reviewed)

        with st.expander("UMAP ve rastgelelik (seed) parametreleri", expanded=False):
            p1, p2, p3, p4 = [st] * 4 if section in {"projection", "search"} else st.columns(4)
            neighbors = p1.slider(
                "UMAP n_neighbors",
                2,
                min(100, len(records) - 1),
                min(saved.get("neighbors", 15), 100, len(records) - 1),
                key="projection:neighbors",
            )
            distance = p2.slider(
                "UMAP min_dist",
                0.0,
                1.0,
                float(saved.get("distance", 0.1)),
                0.05,
                key="projection:distance",
            )
            metric = p3.selectbox(
                "UMAP metriği",
                ["cosine", "euclidean", "manhattan"],
                index=["cosine", "euclidean", "manhattan"].index(saved.get("metric", "cosine")),
                key="projection:metric",
            )
            seed = int(
                p4.number_input("Random seed", 0, 2**32 - 1, saved.get("seed", 42), key="projection:seed")
            )
        st.session_state["saved_projection"] = {
            "neighbors": neighbors,
            "distance": distance,
            "metric": metric,
            "seed": seed,
        }

        ids = [r["row_id"] for r in records]
        texts = [r["text"] for r in records]
        signature = hashlib.sha256(
            json.dumps(
                [revision(records), ids, texts, path, device, neighbors, distance, metric, seed, reviewed],
                ensure_ascii=False,
            ).encode()
        ).hexdigest()

        if blocker:
            st.caption(blocker)
        run_clicked = st.button(
            "İzdüşümü hesapla",
            key="projection:run",
            type="primary" if section == "projection" else "secondary",
            disabled=bool(blocker),
            width="stretch",
        )

    if run_clicked:
        for k in (
            "new_projection_point",
            "quality:result",
            "semantic_result",
            "cluster_result",
            "density_result",
            "outlier_result",
            "projection_result",
            "projection_3d_result",
        ):
            st.session_state.pop(k, None)
        for key in list(st.session_state.keys()):
            if key.startswith("document_index:"):
                del st.session_state[key]
        engine = Engine(Settings(Path(path), device=device, allow_custom_code=reviewed))
        try:
            with st.spinner("Bilge-embedding-1B ve izdüşüm hesaplanıyor…"):
                vectors = engine.encode(texts, prompt="sts")
                pca, umap = compare(vectors, ids, ProjectionConfig("UMAP", neighbors, distance, metric, seed))
                st.session_state["projection_result"] = (signature, pca, umap, engine.identity, vectors)
        except Exception as exc:
            st.error(f"Hesaplama başarısız: {type(exc).__name__}: {exc}")
        finally:
            engine.close()

    result = st.session_state.get("projection_result")
    if not result or result[0] != signature:
        st.info(
            "Güncel ayarlarla gerçek model çıktısı henüz hesaplanmadı. "
            "Bilge-embedding-1B ile hesaplamayı başlatmak için yukarıdaki düğmeyi kullanın."
        )
        return

    _, pca, umap, identity, vectors = result
    if section == "search":
        from .search_ui import render_semantic

        render_semantic(
            records,
            vectors,
            signature,
            Settings(Path(path), device=device, allow_custom_code=reviewed),
            identity,
            st.session_state.get("atlas_selected_ids", ()),
            compact=True,
        )
        return

    if section == "atlas":
        render_atlas_section(records, vectors, signature, identity, pca, umap, path, device, reviewed)
        return

    if charts_col is None:
        charts_col = st.container()
        legend_col = st.container()
    with charts_col:
        st.subheader("PCA – UMAP Karşılaştırması")
        st.caption(f"İzdüşüm koordinatları anlamsal benzerlik skoru değildir · Model SHA-256: `{identity[:16]}…`")
        method_col, dimension_col, atlas_col = st.columns([2, 1, 1.25], gap="small", vertical_alignment="bottom")
        mode = method_col.radio("Yöntem", ["Karşılaştırma", "PCA", "UMAP"], horizontal=True, key="projection:view-method")
        dimension = dimension_col.radio("Boyut", ["2B", "3B"], horizontal=True, key="projection:view-dimension")
        is_3d = dimension == "3B"
        atlas_method = "UMAP" if mode == "Karşılaştırma" else mode
        atlas_col.button("Atlas’ta aç", key="projection:open-atlas", icon=":material/arrow_forward:",
                         on_click=open_atlas, args=(atlas_method, dimension), width="stretch",
                         help="Karşılaştırma görünümünde Atlas UMAP ile açılır.")
    pca_2d, umap_2d = pca, umap
    view_signature = signature
    if is_3d:
        projections = three_dimensional(vectors, umap, signature, identity)
        if projections is None:
            return
        pca, umap = projections
        view_signature += ":3B"
    with settings_col, st.container(border=True):
        st.subheader("Yeni Cümlenin İzdüşümü")
        nc1 = nc2 = st
        new_text = nc1.text_input("Mevcut haritaya yerleştirilecek yeni cümle", placeholder="Yeni Türkçe cümle…")
        stored = st.session_state.get("new_projection_point")
        new_points = stored[2] if stored and stored[:2] == (view_signature, new_text) else {}
        if nc2.button("Yeni cümleyi yerleştir", disabled=not new_text.strip(), width="stretch"):
            st.session_state.pop("new_projection_point", None)
            new_points = {}
            engine = Engine(Settings(Path(path), device=device, allow_custom_code=reviewed))
            try:
                v = engine.encode([new_text], prompt="sts")
                if engine.identity != identity:
                    raise ValueError("Model değişti; haritayı yeniden hesaplayın")
                new_points = {"PCA": pca.transform(v)[0], "UMAP": umap.transform(v)[0]}
                st.session_state["new_projection_point"] = (view_signature, new_text, new_points)
            except Exception as exc:
                st.error(str(exc))
            finally:
                engine.close()

    fields = sorted({key for row in records for key in row["metadata"]})
    with legend_col, st.container(border=True):
        st.subheader("Gösterim ve Kategoriler")
        category_index = next((i for i, key in enumerate(fields, 1) if turkish_fold(key) in {"kategori", "category"}), 0)
        field = st.selectbox("Kategori alanı", [None, *fields], index=category_index,
                             format_func=lambda item: item or "Kategori yok")
        categories = [str(row["metadata"].get(field, "Eksik")) for row in records] if field else None
        show_new = st.checkbox("Yeni cümleyi göster", value=True)
        opacity = st.slider("Nokta saydamlığı", 0.1, 1.0, 0.8)
        visible_categories = None
        if categories:
            counts = pd.Series(categories).value_counts()
            visible_categories = st.multiselect(
                "Görünür kategoriler", counts.index.tolist(), default=counts.index.tolist(),
                format_func=lambda category: f"{category} ({counts[category]})",
                key=f"projection:visible:{signature}:{field}",
            )
    models = [pca, umap] if mode == "Karşılaştırma" else [pca if mode == "PCA" else umap]
    from .persistence import chart_html

    with charts_col:
        columns = st.columns(len(models), gap="small")
    selected_id = None
    for col, model in zip(columns, models):
        name = model.config.method
        with col, st.container(border=True):
            st.subheader(name)
            if name == "PCA":
                st.caption(f"Açıklanan varyans: {sum(pca.explained_variance):.2%}")
            frame = pd.DataFrame({"x": model.coordinates[:, 0], "y": model.coordinates[:, 1], "Metin": texts, "ID": ids})
            if categories is not None:
                frame["Kategori"] = categories
            plot = px.scatter
            dimensions = {}
            if is_3d:
                frame["z"] = model.coordinates[:, 2]
                plot = px.scatter_3d
                dimensions = {"z": "z"}
            fig = plot(
                frame, x="x", y="y", hover_data=["Metin", "ID"], custom_data=["ID"],
                color="Kategori" if categories is not None else None,
                color_discrete_sequence=["#6530eb", "#14a0dd", "#19ab5c", "#d98900", "#dd559d", "#dd5948"],
                labels={"x": name + "-1", "y": name + "-2", "z": name + "-3"},
                opacity=opacity, **dimensions,
            )
            if visible_categories is not None:
                for trace in fig.data:
                    trace.visible = trace.name in visible_categories
            fig.update_layout(template="plotly_white", margin=dict(l=20, r=12, t=12, b=20), height=340, showlegend=False)
            if show_new and name in new_points:
                point = new_points[name]
                add_marker = fig.add_scatter3d if is_3d else fig.add_scatter
                add_marker(
                    x=[point[0]], y=[point[1]], mode="markers", name="Yeni cümle",
                    marker={"size": 8, "symbol": "diamond", "color": "#321087"}, text=[new_text],
                    **({"z": [point[2]]} if is_3d else {}),
                )
            chart_key = "projection_" + name + ":" + view_signature
            if is_3d:
                fig.update_layout(uirevision=view_signature, scene=dict(aspectmode="data", dragmode="orbit"))
                st.plotly_chart(fig, width="stretch", key=chart_key)
                points = []
            else:
                event = st.plotly_chart(fig, width="stretch", key=chart_key,
                                        on_select="rerun", selection_mode="points")
                points = event.selection.points
            if points and points[0].get("customdata"):
                selected_id = points[0]["customdata"][0]
            st.download_button(name + " HTML indir", chart_html(fig),
                               f"{name}-{'3B' if is_3d else '2B'}.html", "text/html",
                               key="export:projection:" + name)

    with legend_col, st.container(border=True):
        st.subheader("Seçili Nokta Detayları")
        if is_3d:
            shown = [i for i in range(len(ids)) if visible_categories is None or categories[i] in visible_categories]
            chosen = st.selectbox("Kayıt", shown, index=None, format_func=lambda i: texts[i],
                                  key="projection:3d-point:" + signature)
            selected_id = ids[chosen] if chosen is not None else None
        if selected_id in ids:
            index = ids.index(selected_id)
            st.caption(f"Kayıt · {selected_id}")
            st.write(texts[index])
            for model in (pca, umap):
                coordinates = ", ".join(f"{value:.3f}" for value in model.coordinates[index])
                st.caption(f"{model.config.method} · ({coordinates})")
        else:
            st.caption("Ayrıntıları görmek için bir kayıt seçin." if is_3d else "Ayrıntıları görmek için grafikten bir nokta seçin.")

    from .linguistic_ui import render_quality

    with charts_col, st.container(border=True):
        st.subheader("2B İzdüşüm Kalitesi")
        render_quality(vectors, pca_2d, umap_2d, signature, identity)

    if section == "projection":
        return
    render_atlas_section(records, vectors, signature, identity, pca_2d, umap_2d, path, device, reviewed)


def render_atlas_section(records, vectors, signature, identity, pca, umap, path, device, reviewed):
    from .atlas_ui import render_atlas, render_atlas_3d
    from .clustering_ui import render_clusters
    from .dashboard_ui import render_dashboard
    from .density_ui import render_density
    from .linked_ui import chart_panel, controls, render_summary
    from .search_ui import render_semantic

    t_atlas, t_cluster, t_linked = st.tabs(
        ["Harita ve Katmanlar", "Kümeleme ve Yoğunluk", "Bağlantılı Grafikler"]
    )
    with t_atlas:
        search_col, map_col = st.columns([1.05, 4.35], gap="small")
        dashboard = st.container(border=True)
    with search_col:
        atlas_model = st.radio("Atlas izdüşümü", ["UMAP", "PCA"], horizontal=True, key="atlas:method")
        is_3d = st.radio("Boyut", ["2B", "3B"], horizontal=True, key="atlas:view-dimension") == "3B"
    active_projection = pca if atlas_model == "PCA" else umap
    with search_col:
        semantic = st.expander("Anlamsal Arama", expanded=True)
    with t_cluster:
        c_left, c_right = st.columns(2, gap="small")
        with c_left:
            atlas_records, cluster_key = render_clusters(records, vectors, signature, identity)
        with c_right:
            grid, flagged = render_density(records, vectors, active_projection, signature, identity)
    with search_col, st.container(border=True):
        filtered = controls(atlas_records, signature)
    with t_linked:
        linked, summary_config = chart_panel(
            filtered, signature, st.session_state.get("atlas_selected_ids", ()), defer_summary=True
        )
    with dashboard:
        linked = render_dashboard(linked, signature, active_projection)
    with map_col:
        if is_3d:
            views = three_dimensional(vectors, umap, signature, identity)
            atlas_ids = render_atlas_3d(linked, views[0 if atlas_model == "PCA" else 1],
                                        signature, cluster_key, vectors=vectors) if views else ()
        else:
            atlas_ids = render_atlas(
                atlas_records, active_projection, signature, cluster_key, grid, flagged,
                [r["row_id"] for r in linked], vectors=vectors,
            )
    with semantic:
        render_semantic(
            atlas_records,
            vectors,
            signature,
            Settings(Path(path), device=device, allow_custom_code=reviewed),
            identity,
            atlas_ids,
            [r["row_id"] for r in linked],
            compact=True,
        )
    with t_linked:
        render_summary(linked, atlas_ids, summary_config)
