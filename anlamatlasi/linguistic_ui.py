from pathlib import Path
import pandas as pd
import plotly.express as px
import streamlit as st
from .embedding import Engine, Settings
from .model_ui import model_blocker, render_model_settings
from .linguistic import EXPERIMENTS, Experiment, evaluate, projection_quality



def render_quality(vectors, pca, umap, signature, identity):
    n = len(vectors)
    if n > 2000:
        st.info("Kalite ölçümü en fazla 2000 kayıtla çalışır; daha küçük veri yükleyin.")
        return
    c1, c2 = st.columns([1.2, 1.0], vertical_alignment="bottom")
    k = int(c1.number_input("Komşuluk sayısı (k)", 1, (n - 1) // 2, min(5, (n - 1) // 2), key="quality:k"))
    key = (signature, identity, k)
    if c2.button("PCA ve UMAP kalitesini ölç", key="quality:run", width="stretch"):
        st.session_state.pop("quality:result", None)
        try:
            st.session_state["quality:result"] = (key, projection_quality(vectors, pca.coordinates, umap.coordinates, k))
        except Exception as exc:
            st.error(str(exc))
    result = st.session_state.get("quality:result")
    if result and result[0] == key:
        values = result[1]
        cols = st.columns(2)
        for col, (name, score) in zip(cols, values.items()):
            col.metric(name, f"{score:.4f}")
        fig = px.bar(
            x=list(values),
            y=list(values.values()),
            labels={"x": "İzdüşüm", "y": "Trustworthiness"},
        ).update_yaxes(range=[0, 1])
        fig.update_layout(template="plotly_white", margin=dict(l=20, r=20, t=20, b=20), height=260)
        st.plotly_chart(fig, key="quality:chart", width="stretch")
    st.caption("Öklid komşulukları; yüksek değer yerel komşuluk korumasını gösterir, model doğruluğunu değil.")


def render_linguistic():
    left, center, right = st.columns([1.0, 3.85, 1.1], gap="small")
    by_id = {item.id: item for item in EXPERIMENTS}
    with left:
        with st.container(border=True):
            st.subheader("Deney Laboratuvarı")
            st.caption("Kontrollü keşif deneyleri; doğrulanmış benchmark değildir.")
            path, device, reviewed = render_model_settings()
            blocker = model_blocker(path, reviewed)
            mode = st.radio("Deney modu", ["Tek deney", "Tüm kategoriler", "Özel deney"], horizontal=True, key="ling:mode")
            if mode != "Özel deney":
                experiment_id = center.pills(
                    "Deney kategorisi",
                    list(by_id),
                    default=EXPERIMENTS[0].id,
                    format_func=lambda item: by_id[item].category,
                    key="ling:category",
                )
            if mode == "Tek deney":
                experiments = [by_id[experiment_id]] if experiment_id else []
            elif mode == "Tüm kategoriler":
                with right, st.container(border=True):
                    st.subheader("Çalıştırma Kapsamı")
                    experiments = [
                        item for item in EXPERIMENTS
                        if st.checkbox(item.category, value=True, key=f"ling:scope:{item.id}")
                    ]
            else:
                a = st.text_area("Referans cümle", key="ling:a", height=75)
                b = st.text_area("Beklenen yakın cümle", key="ling:b", height=75)
                c = st.text_area("Karşılaştırma cümlesi", key="ling:c", height=75)
                experiments = [Experiment("CUSTOM", "Özel deney", a, b, c, "Kullanıcı hipotezi")]
            valid = bool(experiments) and all(t.strip() for e in experiments for t in (e.anchor, e.related, e.contrast))
            signature = (path, reviewed, device, tuple(experiments))
            if blocker:
                st.caption(blocker)
            if st.button(
                "Gerçek Bilge ile deney çalıştır",
                type="primary",
                disabled=not valid or bool(blocker),
                key="ling:run",
                width="stretch",
            ):
                st.session_state.pop("ling:result", None)
                engine = Engine(Settings(Path(path), device=device, allow_custom_code=reviewed))
                try:
                    texts = [t for e in experiments for t in (e.anchor, e.related, e.contrast)]
                    v = engine.encode(texts, prompt="sts")
                    rows = [evaluate(e, v[3 * i : 3 * i + 3]) for i, e in enumerate(experiments)]
                    st.session_state["ling:result"] = (signature, rows, engine.identity)
                except Exception as exc:
                    st.error(f"Deney başarısız: {exc}")
                finally:
                    engine.close()

    with center, st.container(border=True):
        st.subheader("Seçili Deney")
        experiment = (
            by_id.get(experiment_id) if mode == "Tüm kategoriler"
            else experiments[0] if experiments else None
        )
        if experiment:
            samples, contrast = st.columns([1.7, 1.0], gap="small")
            samples.markdown(f"**{experiment.category}**")
            samples.write(experiment.anchor)
            samples.write(experiment.related)
            contrast.caption("Karşıt aday")
            contrast.write(experiment.contrast)
            st.caption(experiment.hypothesis)
        if len(experiments) > 1:
            with st.expander("Deney Cümleleri ve Hipotezleri"):
                st.dataframe(pd.DataFrame([
                    {"Deney": e.id, "Kategori": e.category, "Referans": e.anchor,
                     "Yakın aday": e.related, "Karşıt aday": e.contrast, "Hipotez": e.hypothesis}
                    for e in experiments
                ]), hide_index=True, width="stretch")
        result = st.session_state.get("ling:result")
        if result and result[0] == signature:
            frame = pd.DataFrame(result[1])
            st.caption(f"Model SHA-256: `{result[2][:16]}…`")
            st.subheader("Deney Sonuçları")
            summary = frame.assign(ordering=frame["ordering"].map({
                "related": "Yakın aday önde", "contrast": "Karşıt aday önde", "tie": "Eşit",
            }))
            st.dataframe(summary.rename(columns={
                "id": "Deney", "category": "Kategori", "related": "Yakın aday",
                "contrast": "Karşıt aday", "margin": "Marj", "ordering": "Gözlenen sıra",
            }), hide_index=True, width="stretch", height=215)
            chart_col, profile_col = st.columns([1.7, 1.0], gap="small")
            chart_data = frame.rename(columns={"related": "Yakın aday", "contrast": "Karşıt aday"})
            fig = px.bar(
                chart_data,
                x="category",
                y=["Yakın aday", "Karşıt aday"],
                barmode="group",
                title="Referans cümleye kosinüs benzerliği",
                color_discrete_sequence=["#6035dd", "#b49cf9"],
                labels={"category": "Deney", "value": "Kosinüs benzerliği", "variable": "Aday"},
            )
            fig.update_layout(template="plotly_white", margin=dict(l=20, r=20, t=40, b=20), height=280)
            chart_col.plotly_chart(fig, key="ling:chart", width="stretch")
            with profile_col:
                if len(frame) >= 3:
                    import plotly.graph_objects as go

                    profile = go.Figure()
                    categories = frame["category"].tolist()
                    for field, label, color in (("related", "Yakın aday", "#6035dd"), ("contrast", "Karşıt aday", "#a488ea")):
                        values = frame[field].tolist()
                        profile.add_scatterpolar(
                            r=[*values, values[0]], theta=[*categories, categories[0]],
                            name=label, line={"color": color}, fill="toself",
                        )
                    profile.update_layout(
                        title="Deney Profili", template="plotly_white", height=280,
                        polar={"radialaxis": {"range": [-1, 1]}},
                        margin=dict(l=38, r=38, t=40, b=25), showlegend=False,
                    )
                    st.plotly_chart(profile, key="ling:profile", width="stretch")
                elif len(frame) == 1:
                    observation = frame.iloc[0]
                    st.metric("Yakın aday benzerliği", f'{observation["related"]:.4f}')
                    st.metric("Karşıt aday benzerliği", f'{observation["contrast"]:.4f}')
            st.caption(
                "Marj = yakın aday skoru − karşıt aday skoru. Pozitif marj yalnız bu hipotezin gözlenen sıralamasıdır; doğruluk oranı değildir."
            )
        else:
            st.info("Deney sonuçlarını görmek için soldaki panelden deneyi çalıştırın.")

    with right, st.container(border=True):
        st.subheader("Deney Notları")
        st.text_input("Notlar", key="ling:notes", label_visibility="collapsed", max_chars=500)
        st.caption(f"{len(experiments)} deney · {3 * len(experiments)} cümle")
        if st.button(
            "Arama Davranışı Testi (CheckList) →",
            key="ling:open-search-behavior",
            width="stretch",
        ):
            st.session_state["workspace"] = "Arama Davranışı Testi"
            st.rerun()
