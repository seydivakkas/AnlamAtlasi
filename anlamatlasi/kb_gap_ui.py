"""Streamlit UI for Aşama 2: Knowledge Base Coverage Gap Analysis & Editorial Decisions."""
from __future__ import annotations

import datetime as dt
from pathlib import Path
import pandas as pd
import streamlit as st

from .clustering import ClusterConfig
from .dataset import DatasetError, parse_dataset
from .embedding import Engine, Settings
from .kb_gap import (
    DECISION_ACTIONS,
    EditorialDecision,
    analyze_kb_gaps,
    article_title,
    export_decisions_csv,
    export_decisions_json,
)
from .model_ui import model_blocker, render_model_settings
from .theme import render_empty_state
from .workspace import set_records

SAMPLE_KB_CSV = Path(__file__).resolve().parents[1] / "examples" / "yardim-makaleleri.csv"
SAMPLE_TICKETS_CSV = Path(__file__).resolve().parents[1] / "examples" / "destek-talepleri-donemsel.csv"


def _load_sample_kb() -> None:
    ds = parse_dataset(SAMPLE_KB_CSV.read_bytes(), SAMPLE_KB_CSV.name)
    st.session_state["kb_gap:articles"] = ds.select_text("metin")
    st.session_state["kb_gap:articles_source"] = SAMPLE_KB_CSV.name


def _load_sample_tickets() -> None:
    ds = parse_dataset(SAMPLE_TICKETS_CSV.read_bytes(), SAMPLE_TICKETS_CSV.name)
    set_records(st.session_state, ds.select_text("metin"))
    st.session_state["dataset:source-name"] = SAMPLE_TICKETS_CSV.name


def _gap_badge(weak_count: int, weak_ratio_pct: float) -> str:
    if weak_count == 0:
        return "● İyi kapsanıyor"
    if weak_ratio_pct >= 50.0:
        return "▲ Yüksek boşluk"
    return "◆ Kısmi boşluk"


def render_kb_gap(records: list[dict]) -> None:
    seed = st.session_state.get("kb_gap:seed_topic")
    decisions: dict[str, EditorialDecision] = st.session_state.setdefault("kb_gap:decisions", {})

    use_seed_only = False
    if seed and seed.get("records"):
        with st.container(border=True):
            b_col1, b_col2, b_col3 = st.columns([2.4, 1.3, 0.8], gap="small", vertical_alignment="center")
            with b_col1:
                st.markdown(f"**Yükselen Konulardan Aktarıldı · {seed['title']}**")
                st.caption(
                    f"Dönem B: {seed['count_b']} talep (%{seed['share_b_pct']:.1f}) · "
                    f"Pay değişimi: {seed['delta_pp']:+.1f} pp"
                )
            with b_col2:
                scope_choice = st.radio(
                    "İnceleme kapsamı",
                    ["Aktarılan yükselen konu", "Tüm etkin talepler"] if records else ["Aktarılan yükselen konu"],
                    horizontal=True,
                    key="kbgap:scope-mode",
                )
                use_seed_only = scope_choice == "Aktarılan yükselen konu"
            with b_col3:
                if st.button("Aktarımı temizle", key="kbgap:clear-seed", width="stretch"):
                    st.session_state.pop("kb_gap:seed_topic", None)
                    st.rerun()

    active_tickets = list(seed["records"]) if (use_seed_only and seed) else list(records)
    articles: list[dict] = st.session_state.get("kb_gap:articles", [])

    # Top Control Area: Datasets + Similarity Threshold + Model Run
    with st.container(border=True):
        c_tickets, c_kb, c_params, c_run = st.columns([1.25, 1.45, 1.35, 1.15], gap="small")

        with c_tickets:
            st.markdown("**1. Destek Talepleri**")
            if active_tickets:
                src_label = (
                    f"Aktarılan konu ({len(active_tickets)} talep)"
                    if use_seed_only
                    else f"{st.session_state.get('dataset:source-name', 'Etkin veri')} ({len(active_tickets)} talep)"
                )
                st.caption(src_label)
            else:
                st.caption("Etkin destek talebi yüklü değil.")
            if st.button("Örnek talepleri yükle (38)", key="kbgap:load-sample-tickets", width="stretch"):
                try:
                    _load_sample_tickets()
                    st.rerun()
                except (OSError, DatasetError) as exc:
                    st.error(f"Örnek talepler yüklenemedi: {exc}")

        with c_kb:
            st.markdown("**2. Yardım Makaleleri (KB)**")
            if articles:
                st.caption(f"{st.session_state.get('kb_gap:articles_source', 'Bilgi bankası')} ({len(articles)} makale)")
            else:
                st.caption("Yardım makalesi yüklü değil.")
            b1, b2 = st.columns([1.15, 1.0], gap="small")
            if b1.button("Örnek KB yükle (7)", key="kbgap:load-sample-kb", width="stretch"):
                try:
                    _load_sample_kb()
                    st.rerun()
                except (OSError, DatasetError) as exc:
                    st.error(f"Örnek bilgi bankası yüklenemedi: {exc}")
            with b2.popover("KB dosyası seç", width="stretch"):
                kb_file = st.file_uploader(
                    "CSV, TXT veya JSON",
                    type=["csv", "txt", "json"],
                    key="kbgap:kb-uploader",
                )
                if kb_file is not None:
                    try:
                        kb_ds = parse_dataset(kb_file.getvalue(), kb_file.name)
                        default_col_idx = next(
                            (idx for idx, c in enumerate(kb_ds.columns) if c.lower() in {"metin", "icerik", "text", "body"}),
                            0,
                        )
                        kb_col = st.selectbox("Makale metin sütunu", kb_ds.columns, index=default_col_idx, key="kbgap:kb-col")
                        if st.button("Makaleleri uygula", key="kbgap:apply-kb", type="primary", width="stretch"):
                            st.session_state["kb_gap:articles"] = kb_ds.select_text(kb_col)
                            st.session_state["kb_gap:articles_source"] = kb_file.name
                            st.rerun()
                    except DatasetError as exc:
                        st.error(f"Makale dosyası hatası: {exc}")

        with c_params:
            threshold = float(
                st.slider(
                    "Kapsama benzerlik eşiği",
                    min_value=0.20,
                    max_value=0.95,
                    value=0.65,
                    step=0.01,
                    key="kbgap:threshold",
                )
            )
            if not use_seed_only and len(active_tickets) >= 2:
                k_topics = int(
                    st.number_input(
                        "Konu küme sayısı",
                        min_value=2,
                        max_value=min(15, len(active_tickets)),
                        value=min(4, len(active_tickets)),
                        key="kbgap:k",
                    )
                )
            else:
                k_topics = 1

        with c_run:
            path, device, reviewed = render_model_settings()
            blocker = model_blocker(path, reviewed)
            can_run = bool(active_tickets and articles and not blocker)
            run_clicked = st.button(
                "Eksik analizini çalıştır",
                key="kbgap:run",
                type="primary",
                disabled=not can_run,
                width="stretch",
            )
        if blocker:
            st.caption(blocker)

    if not active_tickets or not articles:
        missing_parts = []
        if not active_tickets:
            missing_parts.append("destek taleplerini")
        if not articles:
            missing_parts.append("yardım makalelerini")
        render_empty_state(
            "Bilgi bankası eksik analizi için veri kaynaklarını hazırlayın",
            f"Üst panelden {' ve '.join(missing_parts)} yükleyin (hızlı deneme için örnek veri düğmelerini kullanabilirsiniz), ardından **Eksik analizini çalıştır** düğmesine tıklayın.",
        )
        return

    ticket_ids = tuple(r["row_id"] for r in active_tickets)
    article_ids = tuple(a["row_id"] for a in articles)
    cache_key = (path, device, ticket_ids, article_ids)

    if run_clicked:
        engine = Engine(Settings(Path(path), device=device, allow_custom_code=reviewed))
        try:
            with st.spinner("Talepler (query) ve yardım makaleleri (document) Bilge-embedding-1B ile eşleştiriliyor…"):
                t_vecs = engine.encode([r["text"] for r in active_tickets], prompt="query")
                a_vecs = engine.encode([a["text"] for a in articles], prompt="document")
                identity = engine.identity
            st.session_state["kb_gap:vector_cache"] = (cache_key, t_vecs, a_vecs, identity)
        except Exception as exc:
            st.error(f"Bilgi bankası eşleştirmesi başarısız: {exc}")
            return
        finally:
            engine.close()

    cached = st.session_state.get("kb_gap:vector_cache")
    if not cached or cached[0] != cache_key:
        st.info(
            f"{len(active_tickets)} destek talebi ve {len(articles)} yardım makalesi hazır. "
            "Kapsama boşluklarını hesaplamak için **Eksik analizini çalıştır** düğmesine tıklayın."
        )
        return

    _, t_vecs, a_vecs, identity = cached
    fixed_meta = (
        {"topic_id": seed["topic_id"], "title": seed["title"], "keywords": seed.get("keywords", ())}
        if (use_seed_only and seed)
        else None
    )
    report = analyze_kb_gaps(
        tickets=active_tickets,
        articles=articles,
        ticket_vectors=t_vecs,
        article_vectors=a_vecs,
        threshold=threshold,
        cluster_config=ClusterConfig(method="kmeans", k=max(2, min(k_topics, len(active_tickets))), seed=42)
        if len(active_tickets) >= 2 and fixed_meta is None
        else None,
        fixed_topic=fixed_meta,
    )

    # KPI Row
    weak_pct_all = (100.0 * report.total_weak_tickets / report.total_tickets) if report.total_tickets else 0.0
    m1, m2, m3, m4 = st.columns(4, gap="small")
    m1.metric("İncelenen talep", report.total_tickets)
    m2.metric("Yardım makalesi", report.total_articles)
    m3.metric("Eşik altı (zayıf) talep", f"{report.total_weak_tickets} (%{weak_pct_all:.0f})")
    m4.metric("Editör kararı", len(decisions))

    list_col, editor_col = st.columns([2.2, 1.3], gap="small")

    with list_col, st.container(border=True):
        hdr_l, hdr_r = st.columns([1.8, 1.1], vertical_alignment="center")
        hdr_l.subheader("Kapsama Boşluğu İnceleme Listesi")
        only_weak = hdr_r.checkbox("Yalnızca boşluk içerenler", value=False, key="kbgap:only-weak")

        visible_topics = [t for t in report.topics if (t.weak_count > 0 or not only_weak)]
        if not visible_topics:
            st.success(f"{threshold:.2f} eşiğinin altında zayıf karşılanan konu bulunmadı.")
            visible_topics = list(report.topics)

        st.caption(
            f"Öncelik = zayıf talep sayısı × kapsama boşluğu (1 − ort. skor) · Model SHA-256: `{str(identity)[:16]}…`"
        )
        rows_df = pd.DataFrame(
            [
                {
                    "Durum": _gap_badge(t.weak_count, t.weak_ratio_pct),
                    "Konu / Özet": t.title,
                    "Zayıf / Toplam": f"{t.weak_count} / {t.ticket_count} (%{t.weak_ratio_pct:.0f})",
                    "En Yakın Skor": round(t.mean_best_similarity, 3),
                    "En Yakın Mevcut Makale": t.nearest_article_title,
                    "Karar": decisions[f"topic:{t.topic_id}:{t.title}"].action
                    if f"topic:{t.topic_id}:{t.title}" in decisions
                    else "—",
                }
                for t in visible_topics
            ]
        )
        sel_event = st.dataframe(
            rows_df,
            width="stretch",
            hide_index=True,
            height=340,
            on_select="rerun",
            selection_mode="single-row",
            column_config={
                "Durum": st.column_config.TextColumn(width=125),
                "Konu / Özet": st.column_config.TextColumn(width=205),
                "Zayıf / Toplam": st.column_config.TextColumn(width=115),
                "En Yakın Skor": st.column_config.NumberColumn("Ort. Skor", format="%.3f", width=85),
                "En Yakın Mevcut Makale": st.column_config.TextColumn(width=210),
                "Karar": st.column_config.TextColumn(width=155),
            },
        )

        if decisions:
            with st.expander(f"Kaydedilen Editör Kararları ({len(decisions)})", expanded=False):
                st.dataframe(
                    pd.DataFrame(
                        [
                            {
                                "Tür": d.target_type,
                                "Başlık": d.title,
                                "Karar": d.action,
                                "En Yakın Makale": d.nearest_article_title,
                                "Skor": round(d.nearest_similarity, 3),
                                "Not": d.note,
                            }
                            for d in decisions.values()
                        ]
                    ),
                    hide_index=True,
                    width="stretch",
                )

    sel_idx = 0
    if sel_event and sel_event.selection and sel_event.selection.rows:
        cand = sel_event.selection.rows[0]
        if 0 <= cand < len(visible_topics):
            sel_idx = cand

    with editor_col, st.container(border=True):
        st.subheader("Editör Karar ve İnceleme Paneli")
        picked_idx = st.selectbox(
            "İncelenen konu",
            range(len(visible_topics)),
            index=sel_idx,
            format_func=lambda idx: visible_topics[idx].title,
            key=f"kbgap:topic-pick:{len(visible_topics)}:{sel_idx}",
        )
        chosen = visible_topics[picked_idx]

        target_options = [("Konu", f"topic:{chosen.topic_id}:{chosen.title}", chosen.title, chosen.nearest_article_title, chosen.mean_best_similarity, chosen.ticket_count)]
        for tm in chosen.sample_tickets:
            short_txt = tm.text[:52] + ("…" if len(tm.text) > 52 else "")
            target_options.append(("Talep", f"ticket:{tm.row_id}", short_txt, tm.nearest_article_title, tm.similarity, 1))

        target_idx = st.selectbox(
            "Karar düzeyi (Konu veya tekil talep)",
            range(len(target_options)),
            format_func=lambda idx: (
                f"[Konu Geneli] {target_options[idx][2]}"
                if target_options[idx][0] == "Konu"
                else f"[Talep · Skor {target_options[idx][4]:.2f}] {target_options[idx][2]}"
            ),
            key=f"kbgap:target:{chosen.topic_id}:{chosen.title}",
        )
        t_type, t_key, t_title, t_art_title, t_sim, t_count = target_options[target_idx]
        existing = decisions.get(t_key)

        default_action_idx = DECISION_ACTIONS.index(existing.action) if existing else (
            0 if t_sim < threshold else 1
        )
        action_val = st.radio(
            "Editör aksiyonu",
            list(DECISION_ACTIONS),
            index=default_action_idx,
            horizontal=True,
            key=f"kbgap:action:{t_key}",
        )
        note_val = st.text_area(
            "Editör notu",
            value=existing.note if existing else "",
            height=76,
            placeholder="Yazılacak/güncellenecek başlık, kapsam veya politika notu…",
            key=f"kbgap:note:{t_key}",
        )
        act_c1, act_c2 = st.columns([1.3, 1.0], gap="small")
        if act_c1.button("Kararı kaydet", key="kbgap:save-decision", type="primary", width="stretch"):
            decisions[t_key] = EditorialDecision(
                target_key=t_key,
                target_type=t_type,
                title=t_title,
                action=action_val,
                nearest_article_title=t_art_title,
                nearest_similarity=float(t_sim),
                ticket_count=int(t_count),
                note=note_val.strip(),
                updated_at=dt.datetime.now().isoformat(timespec="seconds"),
            )
            st.rerun()
        if existing and act_c2.button("Kararı sil", key="kbgap:delete-decision", width="stretch"):
            decisions.pop(t_key, None)
            st.rerun()

        exp_c1, exp_c2 = st.columns(2, gap="small")
        exp_c1.download_button(
            "Kararları CSV indir",
            export_decisions_csv(decisions),
            "bilgi-bankasi-kararlari.csv",
            "text/csv",
            key="kbgap:export-csv",
            disabled=not decisions,
            width="stretch",
        )
        exp_c2.download_button(
            "Kararları JSON indir",
            export_decisions_json(decisions),
            "bilgi-bankasi-kararlari.json",
            "application/json",
            key="kbgap:export-json",
            disabled=not decisions,
            width="stretch",
        )

        tab_tickets, tab_article = st.tabs(
            [f"Örnek Talepler ({len(chosen.sample_tickets)})", "En Yakın Mevcut Makale"]
        )
        with tab_tickets:
            for tm in chosen.sample_tickets:
                status_tag = "Eşik altı" if tm.below_threshold else "Kapsanıyor"
                with st.container(border=True):
                    st.caption(f"Skor: **{tm.similarity:.3f}** ({status_tag}) · En yakın: {tm.nearest_article_title}")
                    st.write(tm.text)
        with tab_article:
            with st.container(border=True):
                st.markdown(f"**{chosen.nearest_article_title}**")
                st.caption(f"Konu ort. benzerlik skoru: **{chosen.mean_best_similarity:.3f}**")
                st.write(chosen.nearest_article_text)
