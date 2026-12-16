"""Streamlit UI for Aşama 1: Emerging Topics & Two-Period Comparison."""
from __future__ import annotations

import datetime as dt
import hashlib
import json
from pathlib import Path
import pandas as pd
import streamlit as st

from .clustering import ClusterConfig
from .dataset import DatasetError, parse_dataset
from .embedding import Engine, Settings
from .emerging_topics import (
    EmergingTopicsError,
    compare_periods,
    date_bounds,
    detect_date_columns,
    split_periods,
)
from .model_ui import model_blocker, render_model_settings
from .theme import render_empty_state
from .workspace import revision, set_records

SAMPLE_SUPPORT_CSV = Path(__file__).resolve().parents[1] / "examples" / "destek-talepleri-donemsel.csv"

_STATUS_LABELS = {
    "emerging": "▲ Yükselen",
    "stable": "▬ Dengeli",
    "declining": "▼ Gerileyen",
    "noise": "• Küme dışı",
}


def _load_sample_support_dataset() -> None:
    dataset = parse_dataset(SAMPLE_SUPPORT_CSV.read_bytes(), SAMPLE_SUPPORT_CSV.name)
    set_records(st.session_state, dataset.select_text("metin"))
    st.session_state["dataset:source-name"] = SAMPLE_SUPPORT_CSV.name
    st.session_state.pop("dataset:source", None)
    st.session_state.pop("dataset:pending-import", None)


def _default_two_periods(min_d: dt.date, max_d: dt.date) -> tuple[tuple[dt.date, dt.date], tuple[dt.date, dt.date]]:
    span_days = (max_d - min_d).days
    if span_days <= 0:
        return (min_d, max_d), (min_d, max_d)
    mid_offset = span_days // 2
    end_a = min_d + dt.timedelta(days=mid_offset)
    start_b = min(max_d, end_a + dt.timedelta(days=1))
    return (min_d, end_a), (start_b, max_d)


def _normalize_range(val, fallback: tuple[dt.date, dt.date]) -> tuple[dt.date, dt.date] | None:
    if isinstance(val, (tuple, list)):
        if len(val) == 2 and val[0] and val[1]:
            return (val[0], val[1])
        return None
    if isinstance(val, dt.date):
        return (val, val)
    return fallback


def _render_ticket_cards(samples: tuple[dict, ...], date_col: str, empty_msg: str) -> None:
    if not samples:
        st.caption(empty_msg)
        return
    for rec in samples:
        meta = rec.get("metadata", {})
        date_str = str(meta.get(date_col, "—"))
        ticket_no = meta.get("talep_no") or rec["row_id"][:12]
        channel = meta.get("kanal")
        header_parts = [str(ticket_no), date_str]
        if channel:
            header_parts.append(str(channel))
        with st.container(border=True):
            st.caption(" · ".join(header_parts))
            st.write(rec["text"])


def render_emerging_topics(records: list[dict]) -> None:
    date_cols = detect_date_columns(records) if records else []

    if not records or not date_cols:
        with st.container(border=True):
            if not records:
                render_empty_state(
                    "Dönem karşılaştırması için tarihli destek verisi yükleyin",
                    "Veri Stüdyosu'ndan tarih sütunu içeren bir CSV/JSON/Parquet veri kümesi açabilir veya aşağıdaki örnek dönemsel destek taleplerini tek tıkla yükleyebilirsiniz.",
                )
            else:
                render_empty_state(
                    "Etkin veri kümesinde tarih sütunu algılanamadı",
                    "Dönem karşılaştırması için kayıtların metadata alanlarında YYYY-MM-DD veya GG.AA.YYYY biçiminde bir tarih sütunu bulunmalıdır.",
                )
            if st.button(
                "Örnek dönemsel destek taleplerini aç (38 kayıt)",
                key="emerging:load-sample",
                type="primary",
            ):
                try:
                    _load_sample_support_dataset()
                    st.rerun()
                except (OSError, DatasetError) as exc:
                    st.error(f"Örnek destek verisi yüklenemedi: {exc}")
        return

    with st.container(border=True):
        top_c1, top_c2, top_c3, top_c4, top_c5 = st.columns([1.05, 1.35, 1.35, 1.25, 1.15], gap="small")
        with top_c1:
            date_col = st.selectbox("Tarih sütunu", date_cols, key="emerging:date-col")
            if st.button("Örnek destek verisi", key="emerging:load-sample", width="stretch"):
                _load_sample_support_dataset()
                st.rerun()

        min_d, max_d = date_bounds(records, date_col)
        def_a, def_b = _default_two_periods(min_d, max_d)

        with top_c2:
            raw_a = st.date_input(
                "Dönem A (Baz dönem)",
                value=def_a,
                min_value=min_d,
                max_value=max_d,
                key=f"emerging:period-a:{revision(records)[:8]}:{date_col}",
            )
        with top_c3:
            raw_b = st.date_input(
                "Dönem B (Karşılaştırılan dönem)",
                value=def_b,
                min_value=min_d,
                max_value=max_d,
                key=f"emerging:period-b:{revision(records)[:8]}:{date_col}",
            )
        with top_c4:
            p_k, p_pp = st.columns(2, gap="small")
            k_topics = int(
                p_k.number_input("Konu sayısı", min_value=2, max_value=min(15, max(2, len(records))), value=4, key="emerging:k")
            )
            threshold_pp = float(
                p_pp.number_input("Uyarı (+pp)", min_value=1.0, max_value=50.0, value=5.0, step=1.0, key="emerging:pp")
            )
        with top_c5:
            path, device, reviewed = render_model_settings()
            blocker = model_blocker(path, reviewed)
            range_a = _normalize_range(raw_a, def_a)
            range_b = _normalize_range(raw_b, def_b)
            run_clicked = st.button(
                "Dönemleri karşılaştır",
                key="emerging:run",
                type="primary",
                disabled=bool(blocker or range_a is None or range_b is None),
                width="stretch",
            )
        if blocker:
            st.caption(blocker)
        elif range_a is None or range_b is None:
            st.caption("Lütfen hem Dönem A hem Dönem B için başlangıç ve bitiş tarihini seçin.")

    if range_a is None or range_b is None:
        return

    sig = hashlib.sha256(
        json.dumps(
            [
                revision(records),
                date_col,
                range_a[0].isoformat(),
                range_a[1].isoformat(),
                range_b[0].isoformat(),
                range_b[1].isoformat(),
                k_topics,
                threshold_pp,
                path,
                device,
            ],
            ensure_ascii=False,
        ).encode("utf-8")
    ).hexdigest()

    if run_clicked:
        try:
            rec_a, rec_b, union_recs, has_overlap = split_periods(records, date_col, range_a, range_b)
            cache = st.session_state.get("emerging:vector_cache")
            union_ids = tuple(r["row_id"] for r in union_recs)
            if cache and cache[0] == (path, device, union_ids):
                vectors, identity = cache[1], cache[2]
            else:
                engine = Engine(Settings(Path(path), device=device, allow_custom_code=reviewed))
                try:
                    with st.spinner("Birleşik dönem kayıtları Bilge-embedding-1B ile kodlanıyor…"):
                        vectors = engine.encode([r["text"] for r in union_recs], prompt="sts")
                        identity = engine.identity
                finally:
                    engine.close()
                st.session_state["emerging:vector_cache"] = ((path, device, union_ids), vectors, identity)

            report = compare_periods(
                records_a=rec_a,
                records_b=rec_b,
                union_records=union_recs,
                union_vectors=vectors,
                cluster_config=ClusterConfig(method="kmeans", k=min(k_topics, len(union_recs)), seed=42),
                threshold_pp=threshold_pp,
                min_count_b=2,
                has_overlap=has_overlap,
            )
            st.session_state["emerging:report"] = (sig, report, identity, range_a, range_b, date_col)
        except Exception as exc:
            st.error(f"Dönem karşılaştırması başarısız: {exc}")
            return

    stored = st.session_state.get("emerging:report")
    if not stored or stored[0] != sig:
        st.info(
            f"Dönem A ({range_a[0]} – {range_a[1]}) ve Dönem B ({range_b[0]} – {range_b[1]}) "
            "birleşik konu kümelemesini başlatmak için **Dönemleri karşılaştır** düğmesine tıklayın."
        )
        return

    _, report, identity, active_a, active_b, active_date_col = stored
    if report.has_overlap:
        st.warning("Seçilen Dönem A ve Dönem B tarih aralıkları kesişiyor. Ortak kayıtlar birleşik kümelemede tekil tutulmuştur.")

    k1, k2, k3, k4 = st.columns(4, gap="small")
    k1.metric("Dönem A talep", report.total_a)
    vol_delta = f"{report.total_b - report.total_a:+d} kayıt"
    k2.metric("Dönem B talep", report.total_b, delta=vol_delta, delta_color="off")
    k3.metric("Yükselen konu", len(report.emerging_topics))
    top_topic = report.topics[0]
    k4.metric("En yüksek pay farkı", f"{top_topic.delta_pp:+.1f} pp".replace(".", ","))

    if not report.has_growth_alert:
        st.info(
            f"Belirlenen +{report.threshold_pp:.1f} pp eşiğinin üzerinde pay artışı gösteren konu bulunmadı "
            "(toplam talep sayısı artsa dahi konu dağılım oranları dengeli kaldığında yükseliş uyarısı üretilmez)."
        )

    table_col, drawer_col = st.columns([2.25, 1.25], gap="small")

    table_rows = []
    for t in report.topics:
        examples_preview = " | ".join(
            txt[:68] + ("…" if len(txt) > 68 else "") for txt in t.representative_texts
        )
        table_rows.append(
            {
                "Durum": _STATUS_LABELS.get(t.status, t.status),
                "Konu Adı / Özeti": t.title,
                "Kayıt (A → B)": f"{t.count_a} → {t.count_b}",
                "Pay (%A → %B)": f"%{t.share_a_pct:.1f} → %{t.share_b_pct:.1f}".replace(".", ","),
                "Değişim (pp)": round(t.delta_pp, 2),
                "3 Temsilî Örnek Metin": examples_preview,
            }
        )
    df = pd.DataFrame(table_rows)

    with table_col, st.container(border=True):
        st.subheader("Birleşik Konu ve Dönem Karşılaştırma Tablosu")
        st.caption(
            f"İki dönemin birleşik verisi tek seferde kümelendi · Model SHA-256: `{str(identity)[:16]}…` · "
            "Temsilî kayıtları okumak için tablodan bir konuya tıklayın."
        )
        selection_event = st.dataframe(
            df,
            width="stretch",
            hide_index=True,
            height=380,
            on_select="rerun",
            selection_mode="single-row",
            column_config={
                "Durum": st.column_config.TextColumn(width=105),
                "Konu Adı / Özeti": st.column_config.TextColumn(width=215),
                "Kayıt (A → B)": st.column_config.TextColumn(width=95),
                "Pay (%A → %B)": st.column_config.TextColumn(width=115),
                "Değişim (pp)": st.column_config.NumberColumn("Değişim (pp)", format="%+.1f pp", width=100),
                "3 Temsilî Örnek Metin": st.column_config.TextColumn(width=340),
            },
        )

    selected_idx = 0
    if selection_event and selection_event.selection and selection_event.selection.rows:
        candidate = selection_event.selection.rows[0]
        if 0 <= candidate < len(report.topics):
            selected_idx = candidate

    chosen = report.topics[selected_idx]

    with drawer_col, st.container(border=True):
        st.subheader("Konu İnceleme Paneli")
        topic_titles = [t.title for t in report.topics]
        picked_idx = st.selectbox(
            "İncelenen konu",
            range(len(report.topics)),
            index=selected_idx,
            format_func=lambda idx: f"{_STATUS_LABELS.get(report.topics[idx].status, '')} · {topic_titles[idx]}",
            key=f"emerging:drawer-select:{sig[:10]}:{selected_idx}",
        )
        chosen = report.topics[picked_idx]

        st.caption(
            f"Dönem A: **{chosen.count_a}** kayıt (%{chosen.share_a_pct:.1f}) → "
            f"Dönem B: **{chosen.count_b}** kayıt (%{chosen.share_b_pct:.1f}) · "
            f"Fark: **{chosen.delta_pp:+.1f} pp**"
        )

        def _handoff_to_kb_gap() -> None:
            id_set = set(chosen.period_b_record_ids)
            st.session_state["kb_gap:seed_topic"] = {
                "topic_id": chosen.topic_id,
                "title": chosen.title,
                "keywords": chosen.keywords,
                "count_a": chosen.count_a,
                "count_b": chosen.count_b,
                "share_b_pct": chosen.share_b_pct,
                "delta_pp": chosen.delta_pp,
                "period_b": (active_b[0].isoformat(), active_b[1].isoformat()),
                "record_ids": chosen.period_b_record_ids,
                "records": [r for r in records if r["row_id"] in id_set],
            }
            st.session_state["workspace"] = "Bilgi Bankası Eksik Analizi"

        st.button(
            "Bilgi Bankası Eksik Analizinde İncele →",
            key="emerging:handoff-kb",
            type="primary",
            disabled=chosen.count_b == 0,
            width="stretch",
            on_click=_handoff_to_kb_gap,
        )

        tab_b, tab_a = st.tabs(
            [
                f"Dönem B Kayıtları ({len(chosen.samples_b)})",
                f"Dönem A Kayıtları ({len(chosen.samples_a)})",
            ]
        )
        with tab_b:
            _render_ticket_cards(chosen.samples_b, active_date_col, "Bu konuda Dönem B kaydı bulunmuyor.")
        with tab_a:
            _render_ticket_cards(chosen.samples_a, active_date_col, "Bu konuda Dönem A kaydı bulunmuyor.")
