"""Streamlit UI for Aşama 3: Turkish Phrasing & CheckList Search Behavior Testing."""
from __future__ import annotations

from pathlib import Path
import pandas as pd
import streamlit as st

from .dataset import parse_dataset
from .embedding import Engine, Settings
from .kb_gap import article_title
from .model_ui import model_blocker, render_model_settings
from .search_behavior import (
    PRESET_SCENARIOS,
    evaluate_search_behavior,
    strip_turkish_diacritics,
)

SAMPLE_SOLUTIONS_CSV = Path(__file__).resolve().parents[1] / "examples" / "cozum-katalogu.csv"

_VERDICT_BADGES = {
    "PASS": "● GEÇTİ",
    "WARN": "◆ UYARI",
    "FAIL": "▲ BAŞARISIZ",
}


def _load_builtin_catalog() -> list[dict]:
    cached = st.session_state.get("sbehav:builtin_catalog")
    if cached:
        return cached
    ds = parse_dataset(SAMPLE_SOLUTIONS_CSV.read_bytes(), SAMPLE_SOLUTIONS_CSV.name)
    rows = ds.select_text("metin")
    st.session_state["sbehav:builtin_catalog"] = rows
    return rows


def _doc_label(doc: dict) -> str:
    code = doc.get("metadata", {}).get("cozum_kodu") or doc.get("metadata", {}).get("makale_id")
    title = article_title(doc)
    return f"{code} — {title}" if code and str(code) not in title else title


def _format_rank_diff(base_r: int, new_r: int, delta: int) -> str:
    if delta == 0:
        tag = "korundu"
    elif delta > 0:
        tag = f"{delta} sıra düştü"
    else:
        tag = f"{abs(delta)} sıra yükseldi"
    return f"#{base_r} → #{new_r} ({tag})"


def _apply_scenario_to_state(scenario_id: str, catalog: list[dict]) -> None:
    sc = next((s for s in PRESET_SCENARIOS if s.id == scenario_id), PRESET_SCENARIOS[0])
    inv_txt = "\n".join(sc.invariance_queries)
    dir_txt = "\n".join(sc.directional_queries)
    st.session_state["sbehav:saved_scenario"] = sc.id
    st.session_state["sbehav:saved_base"] = sc.base_query
    st.session_state["sbehav:saved_inv"] = inv_txt
    st.session_state["sbehav:saved_dir"] = dir_txt
    st.session_state["sbehav:base-query"] = sc.base_query
    st.session_state["sbehav:inv-input"] = inv_txt
    st.session_state["sbehav:dir-input"] = dir_txt
    for idx, doc in enumerate(catalog):
        if doc.get("metadata", {}).get("cozum_kodu") == sc.target_code:
            st.session_state["sbehav:saved_target"] = idx
            st.session_state["sbehav:target-idx"] = idx
            break


def render_search_behavior(records: list[dict]) -> None:
    builtin_docs = _load_builtin_catalog()
    kb_articles = st.session_state.get("kb_gap:articles", [])

    source_options = ["Örnek Çözüm Kataloğu (10 çözüm)"]
    if kb_articles:
        source_options.append(f"Bilgi Bankası Makaleleri ({len(kb_articles)} makale)")
    if records:
        source_options.append(f"Etkin Veri Kümesi ({len(records)} kayıt)")

    if "sbehav:saved_base" not in st.session_state:
        _apply_scenario_to_state(PRESET_SCENARIOS[0].id, builtin_docs)
    for w_key, s_key in (
        ("sbehav:base-query", "sbehav:saved_base"),
        ("sbehav:inv-input", "sbehav:saved_inv"),
        ("sbehav:dir-input", "sbehav:saved_dir"),
        ("sbehav:target-idx", "sbehav:saved_target"),
        ("sbehav:scenario", "sbehav:saved_scenario"),
    ):
        if w_key not in st.session_state or st.session_state[w_key] == "":
            st.session_state[w_key] = st.session_state[s_key]

    with st.container(border=True):
        top1, top2, top3 = st.columns([1.25, 1.55, 1.4], gap="small")
        with top1:
            corpus_choice = st.selectbox("Arama çözüm havuzu", source_options, key="sbehav:corpus-source")
        if corpus_choice.startswith("Bilgi Bankası"):
            corpus = kb_articles
        elif corpus_choice.startswith("Etkin Veri"):
            corpus = records
        else:
            corpus = builtin_docs

        with top2:
            if corpus is builtin_docs:
                sc_ids = [s.id for s in PRESET_SCENARIOS]

                def _on_scenario_change():
                    _apply_scenario_to_state(st.session_state["sbehav:scenario"], builtin_docs)

                st.selectbox(
                    "Hazır Türkçe CheckList senaryosu",
                    sc_ids,
                    format_func=lambda sid: next(f"{s.id} · {s.name}" for s in PRESET_SCENARIOS if s.id == sid),
                    key="sbehav:scenario",
                    on_change=_on_scenario_change,
                )
            else:
                st.caption("Özel veri kümesi seçili: baz sorguyu ve hedef doğru kaydı aşağıdan belirleyin.")

        max_idx = max(0, len(corpus) - 1)
        if st.session_state.get("sbehav:target-idx", 0) > max_idx:
            st.session_state["sbehav:target-idx"] = 0

        with top3:
            target_idx = int(
                st.selectbox(
                    "Hedef doğru çözüm",
                    range(len(corpus)),
                    format_func=lambda idx: _doc_label(corpus[idx]),
                    key="sbehav:target-idx",
                )
            )
        target_doc = corpus[target_idx]

        q_col, tol_col, drop_col = st.columns([2.4, 0.9, 0.9], gap="small")
        base_query = q_col.text_input(
            "Baz sorgu (referans kullanıcı ifadesi)",
            key="sbehav:base-query",
            placeholder="Örn. Kartımdan iki kez çekildi",
        )
        max_rank_drop = int(
            tol_col.number_input(
                "Değişmezlik sıra toleransı",
                min_value=0,
                max_value=5,
                value=0,
                key="sbehav:max-rank-drop",
            )
        )
        min_score_drop = float(
            drop_col.number_input(
                "Yönlü min. skor düşüşü",
                min_value=0.01,
                max_value=0.50,
                value=0.05,
                step=0.01,
                key="sbehav:min-score-drop",
            )
        )

    inv_col, dir_col = st.columns(2, gap="small")

    def _append_ascii_variant() -> None:
        base = st.session_state.get("sbehav:base-query", "").strip()
        if not base:
            return
        ascii_q = strip_turkish_diacritics(base).lower()
        existing_lines = [
            ln.strip() for ln in st.session_state.get("sbehav:inv-input", "").splitlines() if ln.strip()
        ]
        if ascii_q not in existing_lines:
            existing_lines.append(ascii_q)
            st.session_state["sbehav:inv-input"] = "\n".join(existing_lines)

    with inv_col, st.container(border=True):
        h1, h2 = st.columns([1.5, 1.1], vertical_alignment="center")
        h1.subheader("1. Değişmezlik (Invariance)")
        h2.button(
            "+ Türkçe karaktersiz ekle",
            key="sbehav:add-ascii",
            on_click=_append_ascii_variant,
            width="stretch",
        )
        st.caption("Yazım/karakter hatası veya eş anlamlı ifadelerde hedef çözümün sırası korunmalıdır.")
        inv_raw = st.text_area(
            "Değişmezlik varyasyonları (her satıra bir sorgu)",
            height=108,
            key="sbehav:inv-input",
        )

    with dir_col, st.container(border=True):
        d1, d2 = st.columns([1.45, 1.15], vertical_alignment="center")
        d1.subheader("2. Yönlü Değişim (Directional)")
        with d2:
            path, device, reviewed = render_model_settings()
        st.caption("Olumsuzluk veya niyet değişiminde üst sıradaki çözüm farklılaşmalı / hedef skoru düşmelidir.")
        dir_raw = st.text_area(
            "Yönlü değişim varyasyonları (her satıra bir sorgu)",
            height=108,
            key="sbehav:dir-input",
        )

    inv_queries = [ln.strip() for ln in inv_raw.splitlines() if ln.strip()]
    dir_queries = [ln.strip() for ln in dir_raw.splitlines() if ln.strip()]
    blocker = model_blocker(path, reviewed)
    can_run = bool(base_query.strip() and (inv_queries or dir_queries) and not blocker)

    run_bar_l, run_bar_r = st.columns([2.8, 1.4], vertical_alignment="center")
    run_bar_l.caption(
        f"Hedef çözüm: **{_doc_label(target_doc)}** · "
        f"{len(inv_queries)} değişmezlik + {len(dir_queries)} yönlü varyasyon hazır."
    )
    run_clicked = run_bar_r.button(
        "Arama davranışını test et",
        key="sbehav:run",
        type="primary",
        disabled=not can_run,
        width="stretch",
    )
    if blocker:
        st.caption(blocker)

    corpus_ids = tuple(d["row_id"] for d in corpus)
    run_sig = (
        path,
        device,
        corpus_ids,
        target_doc["row_id"],
        base_query.strip(),
        tuple(inv_queries),
        tuple(dir_queries),
        max_rank_drop,
        round(min_score_drop, 4),
    )

    if run_clicked:
        engine = Engine(Settings(Path(path), device=device, allow_custom_code=reviewed))
        try:
            with st.spinner("Çözüm indeksi (document) ve varyasyon sorguları (query) Bilge-embedding-1B ile test ediliyor…"):
                doc_cache = st.session_state.get("sbehav:doc_cache")
                if doc_cache and doc_cache[0] == (path, device, corpus_ids):
                    doc_vecs, identity = doc_cache[1], doc_cache[2]
                else:
                    doc_vecs = engine.encode([d["text"] for d in corpus], prompt="document")
                    identity = engine.identity
                    st.session_state["sbehav:doc_cache"] = ((path, device, corpus_ids), doc_vecs, identity)

                all_queries = [base_query.strip(), *inv_queries, *dir_queries]
                q_vecs = engine.encode(all_queries, prompt="query")
                base_vec = q_vecs[0]
                inv_vecs = q_vecs[1 : 1 + len(inv_queries)] if inv_queries else None
                dir_vecs = q_vecs[1 + len(inv_queries) :] if dir_queries else None

                report = evaluate_search_behavior(
                    documents=corpus,
                    doc_vectors=doc_vecs,
                    base_query=base_query.strip(),
                    base_vector=base_vec,
                    target_doc_id=target_doc["row_id"],
                    invariance_queries=inv_queries,
                    invariance_vectors=inv_vecs,
                    directional_queries=dir_queries,
                    directional_vectors=dir_vecs,
                    max_invariance_rank_drop=max_rank_drop,
                    min_directional_score_drop=min_score_drop,
                )
                st.session_state["sbehav:report"] = (run_sig, report, identity)
        except Exception as exc:
            st.error(f"Arama davranışı testi başarısız: {exc}")
            return
        finally:
            engine.close()

    stored = st.session_state.get("sbehav:report")
    if not stored or stored[0] != run_sig:
        st.info("Değişmezlik ve yönlü değişim sıralama farklarını hesaplamak için **Arama davranışını test et** düğmesine tıklayın.")
        return

    _, report, identity = stored
    inv_pass = sum(1 for r in report.invariance_rows if r.verdict == "PASS")
    dir_pass = sum(1 for r in report.directional_rows if r.verdict == "PASS")
    total_pass = inv_pass + dir_pass
    total_tests = len(report.all_rows)

    k1, k2, k3, k4 = st.columns(4, gap="small")
    k1.metric("Baz hedef sırası", f"#{report.base_target_rank} ({report.base_target_score:.3f})")
    k2.metric("Değişmezlik (Invariance)", f"{inv_pass} / {len(report.invariance_rows)} geçti")
    k3.metric("Yönlü (Directional)", f"{dir_pass} / {len(report.directional_rows)} geçti")
    k4.metric("Genel davranış uyumu", f"%{100.0 * total_pass / max(1, total_tests):.0f}")

    diff_col, detail_col = st.columns([2.25, 1.25], gap="small")
    all_rows = report.all_rows

    diff_df = pd.DataFrame(
        [
            {
                "Sonuç": _VERDICT_BADGES.get(r.verdict, r.verdict),
                "Test Türü": "Değişmezlik" if r.kind == "invariance" else "Yönlü Değişim",
                "Varyasyon Sorgusu": r.query,
                "Hedef Sıra (Diff)": _format_rank_diff(r.base_target_rank, r.new_target_rank, r.rank_delta),
                "Hedef Skor (Δ)": f"{r.new_target_score:.3f} ({r.score_delta:+.3f})",
                "Yeni 1. Sıra Çözüm": ("⇄ " if r.top1_changed else "= ") + r.new_top1_title,
                "Açıklama": r.explanation,
            }
            for r in all_rows
        ]
    )

    with diff_col, st.container(border=True):
        st.subheader("Sıralama ve Skor Fark (Diff) Tablosu")
        st.caption(
            f"Baz sorgu: **\"{report.base_query}\"** · Hedef: **{report.target_title}** · "
            f"Model SHA-256: `{str(identity)[:16]}…` · Yan yana Top-5 karşılaştırması için satır seçin."
        )
        sel = st.dataframe(
            diff_df,
            width="stretch",
            hide_index=True,
            height=300,
            on_select="rerun",
            selection_mode="single-row",
            column_config={
                "Sonuç": st.column_config.TextColumn(width=110),
                "Test Türü": st.column_config.TextColumn(width=115),
                "Varyasyon Sorgusu": st.column_config.TextColumn(width=215),
                "Hedef Sıra (Diff)": st.column_config.TextColumn(width=150),
                "Hedef Skor (Δ)": st.column_config.TextColumn(width=135),
                "Yeni 1. Sıra Çözüm": st.column_config.TextColumn(width=210),
                "Açıklama": st.column_config.TextColumn(width=250),
            },
        )

    picked = 0
    if sel and sel.selection and sel.selection.rows:
        cand = sel.selection.rows[0]
        if 0 <= cand < len(all_rows):
            picked = cand

    with detail_col, st.container(border=True):
        st.subheader("Yan Yana Top-5 Sıralama")
        var_idx = st.selectbox(
            "İncelenen varyasyon",
            range(len(all_rows)),
            index=picked,
            format_func=lambda idx: f"[{'Değişmezlik' if all_rows[idx].kind == 'invariance' else 'Yönlü'}] {all_rows[idx].query}",
            key=f"sbehav:detail-pick:{len(all_rows)}:{picked}",
        )
        chosen_var = all_rows[var_idx]
        st.caption(f"{_VERDICT_BADGES.get(chosen_var.verdict, '')} · {chosen_var.explanation}")

        b_tab, v_tab = st.tabs(["Varyasyon Top-5", "Baz Sorgu Top-5"])
        with b_tab:
            for hit in chosen_var.top_hits:
                is_target = hit.doc_id == report.target_doc_id
                prefix = "★ HEDEF · " if is_target else ""
                with st.container(border=True):
                    st.caption(f"#{hit.rank} · {prefix}Skor: **{hit.similarity:.3f}**")
                    st.markdown(f"**{hit.title}**")
        with v_tab:
            for hit in report.base_top_hits:
                is_target = hit.doc_id == report.target_doc_id
                prefix = "★ HEDEF · " if is_target else ""
                with st.container(border=True):
                    st.caption(f"#{hit.rank} · {prefix}Skor: **{hit.similarity:.3f}**")
                    st.markdown(f"**{hit.title}**")
