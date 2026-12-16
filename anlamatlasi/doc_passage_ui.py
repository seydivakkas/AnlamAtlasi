"""Streamlit UI for Aşama 4: Long Document Source Paragraph Retrieval & Hit@3 Evaluation."""
from __future__ import annotations

from html import escape
from pathlib import Path
import pandas as pd
import streamlit as st

from .doc_passage import (
    DocPassageError,
    HitEvalCase,
    PassageChunk,
    SAMPLE_EVAL_CASES,
    chunk_document,
    chunk_documents,
    evaluate_hit_at_k,
    highlight_passage_html,
    search_passages,
)
from .embedding import Engine, Settings
from .model_ui import model_blocker, render_model_settings

SAMPLE_MANUAL_MD = Path(__file__).resolve().parents[1] / "examples" / "odeme-iade-proseduru.md"


def _load_sample_manual() -> tuple[PassageChunk, ...]:
    chunks = chunk_document(SAMPLE_MANUAL_MD.read_bytes(), SAMPLE_MANUAL_MD.name)
    st.session_state["docp:chunks"] = chunks
    st.session_state["docp:is_sample"] = True
    st.session_state["docp:custom_eval_cases"] = []
    return chunks


def _ensure_chunk_vectors(chunks: tuple[PassageChunk, ...], path: str, device: str, reviewed: bool):
    chunk_ids = tuple(c.chunk_id for c in chunks)
    cache_key = (path, device, chunk_ids)
    cached = st.session_state.get("docp:chunk_vec_cache")
    if cached and cached[0] == cache_key:
        return cached[1], cached[2], None

    engine = Engine(Settings(Path(path), device=device, allow_custom_code=reviewed))
    try:
        vecs = engine.encode([c.embedding_input for c in chunks], prompt="document")
        identity = engine.identity
        st.session_state["docp:chunk_vec_cache"] = (cache_key, vecs, identity)
        return vecs, identity, engine
    except Exception:
        engine.close()
        raise


def render_doc_passage() -> None:
    if "docp:chunks" not in st.session_state:
        _load_sample_manual()

    chunks: tuple[PassageChunk, ...] = st.session_state["docp:chunks"]
    is_sample: bool = st.session_state.get("docp:is_sample", True)

    with st.container(border=True):
        doc_c1, doc_c2, doc_c3 = st.columns([1.65, 1.55, 1.05], gap="small", vertical_alignment="bottom")
        with doc_c1:
            uploaded_files = st.file_uploader(
                "Uzun belge yükle (PDF, TXT, MD)",
                type=["pdf", "txt", "md", "markdown"],
                accept_multiple_files=True,
                key="docp:uploader",
            )
            if uploaded_files:
                if st.button("Seçilen belgeleri parçala", key="docp:apply-uploads", type="primary", width="stretch"):
                    try:
                        parsed = chunk_documents([(f.getvalue(), f.name) for f in uploaded_files])
                        st.session_state["docp:chunks"] = parsed
                        st.session_state["docp:is_sample"] = False
                        st.session_state["docp:custom_eval_cases"] = []
                        st.session_state.pop("docp:search_result", None)
                        st.session_state.pop("docp:eval_result", None)
                        st.rerun()
                    except DocPassageError as exc:
                        st.error(f"Belge parçalama hatası: {exc}")

        chunks = st.session_state["docp:chunks"]
        is_sample = st.session_state.get("docp:is_sample", True)
        doc_names = sorted({c.doc_name for c in chunks})
        sec_names = sorted({c.section_title for c in chunks})

        with doc_c2:
            st.markdown("**Etkin Belge İndeksi**")
            st.caption(
                f"{', '.join(doc_names)} · **{len(sec_names)}** bölüm başlığı · **{len(chunks)}** paragraf parçası"
            )
            if not is_sample and st.button("Örnek prosedür kılavuzuna dön", key="docp:reset-sample", width="stretch"):
                _load_sample_manual()
                st.session_state.pop("docp:search_result", None)
                st.session_state.pop("docp:eval_result", None)
                st.rerun()

        with doc_c3:
            path, device, reviewed = render_model_settings()
            blocker = model_blocker(path, reviewed)

        s_c1, s_c2, s_c3 = st.columns([2.85, 0.65, 1.05], gap="small", vertical_alignment="bottom")
        query = s_c1.text_input(
            "Kaynak paragraf arama sorgusu",
            value="Kredi kartından çift çekim yapıldığında ikinci provizyon kaç iş gününde iade edilir?",
            placeholder="Prosedür veya kullanım kılavuzunda doğal dille soru arayın…",
            key="docp:query",
        )
        top_k = int(
            s_c2.number_input(
                "Sonuç (Top-K)",
                min_value=1,
                max_value=min(10, len(chunks)),
                value=min(4, len(chunks)),
                key="docp:topk",
            )
        )
        search_clicked = s_c3.button(
            "Kaynak paragraf ara",
            key="docp:search",
            type="primary",
            disabled=bool(not query.strip() or blocker),
            width="stretch",
        )
        if blocker:
            st.caption(blocker)

    chunk_ids = tuple(c.chunk_id for c in chunks)
    search_sig = (path, device, chunk_ids, query.strip(), top_k)

    if search_clicked:
        engine = None
        try:
            with st.spinner("Bölüm başlıklı paragraflar Bilge-embedding-1B ile taranıyor…"):
                c_vecs, identity, engine = _ensure_chunk_vectors(chunks, path, device, reviewed)
                if engine is None:
                    engine = Engine(Settings(Path(path), device=device, allow_custom_code=reviewed))
                q_vec = engine.encode([query.strip()], prompt="query")[0]
                hits = search_passages(chunks, c_vecs, q_vec, top_k=top_k)
                st.session_state["docp:search_result"] = (search_sig, hits, identity, query.strip())
        except Exception as exc:
            st.error(f"Kaynak paragraf araması başarısız: {exc}")
        finally:
            if engine is not None:
                engine.close()

    res_col, eval_col = st.columns([2.15, 1.35], gap="small")

    with res_col:
        stored_search = st.session_state.get("docp:search_result")
        if not stored_search or stored_search[0] != search_sig:
            with st.container(border=True):
                st.subheader("Kaynak Paragraf Sonuçları")
                st.info(
                    "Bölüm başlığı korunmuş paragraf sonuçlarını ve önceki/sonraki bağlamı görmek için "
                    "**Kaynak paragraf ara** düğmesine tıklayın."
                )
        else:
            _, hits, identity, active_query = stored_search
            st.subheader(f"Kaynak Paragraf Sonuçları ({len(hits)} eşleşme)")
            st.caption(f"Sorgu: **\"{active_query}\"** · Model SHA-256: `{str(identity)[:16]}…`")
            for hit in hits:
                ch = hit.chunk
                highlighted_html = highlight_passage_html(ch.text, active_query)
                with st.container(border=True):
                    st.markdown(
                        f'<div class="aa-passage-meta">'
                        f'<span class="aa-badge aa-badge-accent">#{hit.rank} · Skor {hit.similarity:.3f}</span>'
                        f'<span class="aa-badge">Belge: {escape(ch.doc_name)}</span>'
                        f'<span class="aa-badge aa-badge-ok">Bölüm: {escape(ch.section_title)}</span>'
                        f'</div>'
                        f'<div class="aa-passage-body">{highlighted_html}</div>',
                        unsafe_allow_html=True,
                    )
                    with st.expander(
                        f"Çevresindeki metin (Paragraf #{ch.paragraph_index + 1} öncesi / sonrası)",
                        expanded=False,
                    ):
                        if ch.prev_paragraph:
                            st.caption("▲ Önceki paragraf")
                            st.write(ch.prev_paragraph)
                        else:
                            st.caption("▲ Belgenin ilk paragrafı (önceki paragraf yok).")
                        st.caption("● Eşleşen paragraf")
                        st.markdown(f"**{ch.text}**")
                        if ch.next_paragraph:
                            st.caption("▼ Sonraki paragraf")
                            st.write(ch.next_paragraph)
                        else:
                            st.caption("▼ Belgenin son paragrafı (sonraki paragraf yok).")

    with eval_col, st.container(border=True):
        st.subheader("Hit@3 Değerlendirme Kancası")
        st.caption("Doğru kaynak paragrafın ilk 3 sonuçta gelme oranını (Hit@3) ölçer.")

        custom_cases: list[HitEvalCase] = st.session_state.setdefault("docp:custom_eval_cases", [])
        active_cases: list[HitEvalCase] = (
            [*SAMPLE_EVAL_CASES, *custom_cases] if is_sample else list(custom_cases)
        )

        with st.expander("Yeni Hit@3 test sorusu ekle", expanded=not bool(active_cases)):
            new_q = st.text_input("Değerlendirme sorusu", key="docp:eval-new-q", placeholder="Örn. İade kaç günde yansır?")
            new_sec = st.selectbox("Beklenen doğru bölüm", sec_names, key="docp:eval-new-sec")
            if st.button("Test sorusu ekle", key="docp:add-eval-case", disabled=not new_q.strip(), width="stretch"):
                custom_cases.append(HitEvalCase(query=new_q.strip(), expected_section=new_sec))
                st.session_state.pop("docp:eval_result", None)
                st.rerun()

        st.caption(f"Etkin değerlendirme kümesi: **{len(active_cases)}** soru")
        eval_sig = (path, device, chunk_ids, tuple((c.query, c.expected_section, c.expected_chunk_id) for c in active_cases))

        if st.button(
            "Hit@3 değerlendirmesini çalıştır",
            key="docp:run-eval",
            type="primary",
            disabled=bool(not active_cases or blocker),
            width="stretch",
        ):
            engine = None
            try:
                with st.spinner("Hit@3 değerlendirme kümesi çalıştırılıyor…"):
                    c_vecs, identity, engine = _ensure_chunk_vectors(chunks, path, device, reviewed)
                    if engine is None:
                        engine = Engine(Settings(Path(path), device=device, allow_custom_code=reviewed))
                    q_vecs = engine.encode([c.query for c in active_cases], prompt="query")
                    summary = evaluate_hit_at_k(chunks, c_vecs, active_cases, q_vecs, k=3)
                    st.session_state["docp:eval_result"] = (eval_sig, summary)
            except Exception as exc:
                st.error(f"Hit@3 değerlendirmesi başarısız: {exc}")
            finally:
                if engine is not None:
                    engine.close()

        stored_eval = st.session_state.get("docp:eval_result")
        if stored_eval and stored_eval[0] == eval_sig:
            _, summary = stored_eval
            e1, e2, e3 = st.columns(3, gap="small")
            e1.metric("Hit@3", f"%{100.0 * summary.hit_rate:.0f}")
            e2.metric("Hit@1", f"%{100.0 * summary.hit_at_1:.0f}")
            e3.metric("MRR@3", f"{summary.mrr_at_k:.3f}")

            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "Durum": "● İlk 3" if r.is_hit else "▲ Kaçtı",
                            "Sıra": f"#{r.matched_rank}" if r.matched_rank else "—",
                            "Sorgu": r.query,
                            "Beklenen Bölüm": r.expected_label,
                        }
                        for r in summary.rows
                    ]
                ),
                hide_index=True,
                width="stretch",
                height=250,
            )
        elif active_cases:
            st.dataframe(
                pd.DataFrame(
                    [{"Sorgu": c.query, "Beklenen Bölüm": c.expected_section or c.expected_chunk_id} for c in active_cases]
                ),
                hide_index=True,
                width="stretch",
                height=220,
            )
