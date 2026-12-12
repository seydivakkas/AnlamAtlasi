from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
from .embedding import Engine, Settings
from .model_ui import model_blocker, render_model_settings
from .similarity import MAX_ROWS, pair_score, pairwise, threshold_pairs, vector_statistics



def render_results(texts, vectors, *, show_pair=True):
    import plotly.graph_objects as go
    scores = pairwise(vectors)
    if show_pair and len(texts) == 2:
        m1, m2 = st.columns(2)
        m1.metric("Kosinüs benzerliği", f"{pair_score(vectors):.6f}")
        m2.metric("Kosinüs uzaklığı", f"{1 - pair_score(vectors):.6f}")
    labels = [f"C{i + 1}" for i in range(len(texts))]
    matrix_col, vector_col = st.columns([1.45, 1], gap="small")
    with matrix_col, st.container(border=True):
        st.subheader("Benzerlik Matrisi")
        threshold = st.slider("Benzerlik eşiği", -1.0, 1.0, 0.7, 0.01, key="sim:threshold")
        fig = go.Figure(
            go.Heatmap(
                z=np.where(scores >= threshold, scores, np.nan),
                x=labels,
                y=labels,
                zmin=-1,
                zmax=1,
                colorscale=["#f3efff", "#b69cf9", "#481bc8"],
            )
        )
        fig.update_layout(template="plotly_white", margin=dict(l=20, r=20, t=18, b=20), height=240)
        st.plotly_chart(fig, width="stretch", key="sim:heatmap")
        pairs = threshold_pairs(scores, threshold)
        st.metric("Eşiği geçen çift", len(pairs))
        st.dataframe(
            pd.DataFrame([(labels[i], labels[j], s) for i, j, s in pairs], columns=["A", "B", "Benzerlik"]),
            hide_index=True,
            width="stretch",
        )
    with vector_col, st.container(border=True):
        st.subheader("2048 Boyutlu Embedding Vektörü")
        i = st.selectbox(
            "İncelenecek vektör",
            list(range(len(texts))),
            format_func=lambda idx: labels[idx] + " — " + texts[idx][:100],
            key="sim:vector",
        )
        v = vectors[i]
        vfig = go.Figure(go.Scattergl(x=list(range(2048)), y=v, mode="lines", line={"color": "#6234df", "width": 1})).update_layout(
            title="2048 embedding bileşeni",
            template="plotly_white",
            margin=dict(l=20, r=20, t=40, b=20),
            height=235,
        )
        st.plotly_chart(vfig, key="sim:components", width="stretch")
        stats = pd.DataFrame([vector_statistics(v)]).rename(columns={
            "dimension": "Boyut", "norm": "L2 normu", "mean": "Ortalama", "std": "Std. sapma",
            "min": "Min.", "max": "Maks.", "positive": "Pozitif", "negative": "Negatif", "zero": "Sıfır",
        })
        st.dataframe(stats, hide_index=True, width="stretch")
        st.caption("Benzerlik doğruluk olasılığı değildir. Tekil bileşenler belirli dil özellikleri olarak yorumlanamaz.")
    ranked = sorted(range(1, len(texts)), key=lambda index: scores[0, index], reverse=True)
    result_columns = st.columns(3, gap="small")
    for column, heading, indices in zip(
        result_columns,
        ("En Yakın Komşular", "En Uzak Cümleler", "Sıralı Sonuçlar"),
        (ranked[:5], ranked[::-1][:5], ranked),
    ):
        with column, st.container(border=True):
            st.subheader(heading)
            st.dataframe(pd.DataFrame([
                {"Kimlik": labels[index], "Metin": texts[index], "Benzerlik": scores[0, index]}
                for index in indices
            ]), hide_index=True, width="stretch", height=180)


def render_similarity(records=(), search=None):
    left, score, search_col = st.columns([2.35, 1, 1.4], gap="small")
    with left:
        with st.container(border=True):
            with st.expander("Model ve Deney Ayarları", expanded=not bool(st.session_state.get("sim:result"))):
                path, device, reviewed = render_model_settings()
                blocker = model_blocker(path, reviewed)
                mode = st.radio("Deney türü", ["İki cümle", "Çoklu cümle", "Veri kayıtları"], horizontal=True, key="sim:mode")
            if mode == "İki cümle":
                text_a, text_b = st.columns(2, gap="small")
                texts = [
                    text_a.text_area("Metin A", key="sim:a", height=135),
                    text_b.text_area("Metin B", key="sim:b", height=135),
                ]
            elif mode == "Çoklu cümle":
                texts = [
                    s.strip()
                    for s in st.text_area("Her satıra bir cümle", key="sim:multi", height=180).splitlines()
                    if s.strip()
                ]
            else:
                lookup = {r["row_id"]: r["text"] for r in records}
                chosen = st.multiselect(
                    "Kayıtlar",
                    list(lookup),
                    format_func=lambda k: lookup[k][:100],
                    max_selections=MAX_ROWS,
                    key="sim:rows",
                )
                texts = [lookup[k] for k in chosen]
            valid = 2 <= len(texts) <= MAX_ROWS and all(t.strip() for t in texts)
            sig = (path, reviewed, device, mode, tuple(texts))
            if not valid:
                st.caption("2–200 boş olmayan cümle girin.")
            if blocker:
                st.caption(blocker)
            run_btn = st.button(
                "Gerçek embedding ile karşılaştır",
                type="primary",
                disabled=not valid or bool(blocker),
                width="stretch",
            )
            if run_btn:
                st.session_state.pop("sim:result", None)
                engine = Engine(Settings(Path(path), device=device, allow_custom_code=reviewed))
                try:
                    vectors = engine.encode(texts, prompt="sts")
                    st.session_state["sim:result"] = (sig, vectors, engine.identity)
                except Exception as exc:
                    st.error(f"Hesaplama başarısız: {exc}")
                finally:
                    engine.close()

    result = st.session_state.get("sim:result")
    current = valid and result and result[0] == sig
    with score, st.container(border=True):
        st.subheader("Benzerlik Sonucu")
        if current and len(texts) == 2:
            value = pair_score(result[1])
            st.metric("Kosinüs benzerliği", f"{value:.4f}")
            st.caption(f"Kosinüs uzaklığı · {1 - value:.4f}")
        elif current:
            st.metric("Karşılaştırılan metin", len(texts))
        else:
            st.caption("Yerel model çalıştırıldığında sonuç burada görünür.")
    with search_col, st.container(border=True):
        if search is not None:
            search()
        else:
            st.subheader("Anlamsal Arama")
            st.caption("Arama için önce Veri Stüdyosu’nda yerel veri yükleyin.")
    if current:
        st.caption(f"Model SHA-256: `{result[2][:16]}…`")
        render_results(texts, result[1], show_pair=False)
