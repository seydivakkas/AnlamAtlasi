"""Local search UI; independent of 2D projection coordinates."""
from pathlib import Path
import hashlib
import json
import pandas as pd
import streamlit as st
from .embedding import Engine, Settings, clear_cached_engine, get_cached_engine
from .search import SearchIndex, literal_search

def render_literal(records):
    st.subheader("Tam metin arama")
    q = st.text_input("Kelime veya ifade", key="literal_query")
    if q.strip():
        rows = literal_search(records,q)
        st.write(f"{len(rows)} kayıt")
        st.dataframe(pd.DataFrame([{"Kimlik":r["row_id"],"Metin":r["text"]} for r in rows]),hide_index=True)

def show_results(records, results, *, compact=False):
    lookup = {r["row_id"]:r["text"] for r in records}
    frame = pd.DataFrame([{"Kimlik":r["row_id"],"Metin":lookup[r["row_id"]],
        "Kosinüs benzerliği":r["similarity"],"Kosinüs uzaklığı":r["distance"]} for r in results])
    if compact:
        frame = frame.reindex(columns=["Metin", "Kosinüs benzerliği"])
    st.dataframe(frame, hide_index=True, width="stretch", height=180 if compact else "auto",
                 column_config={"Kosinüs benzerliği": st.column_config.NumberColumn("Benzerlik", format="%.4f", width=78)})
    st.caption("Benzerlik doğruluk olasılığı değildir; uzaklık zıt anlamı garanti etmez.")

def render_semantic(records, vectors, signature, settings, identity, selected, visible_ids=None, *, compact=False):
    if not compact:
        st.subheader("Anlamsal arama ve komşular")
    ids = [r["row_id"] for r in records]
    texts = [r["text"] for r in records]
    index = SearchIndex(vectors,ids)
    q = st.text_input("Türkçe anlamsal sorgu",key="semantic_query")
    k = int(st.number_input("Sonuç sayısı",min_value=1,max_value=max(1,len(ids)),value=min(5 if compact else 10,len(ids))))
    allowed = set(ids if visible_ids is None else visible_ids)
    cache_key = "document_index:"+signature+":"+identity
    result_key = "semantic_result"
    keep_in_memory = st.checkbox(
        "Modeli oturum boyunca bellekte tut (hızlı ardışık sorgu)",
        value=True,
        key="semantic:keep-in-memory",
    )
    if st.button("Anlamsal ara",disabled=not q.strip()):
        st.session_state.pop(result_key,None)
        engine = get_cached_engine(settings) if keep_in_memory else Engine(settings)
        try:
            engine.load()
            if engine.identity != identity:
                raise ValueError("Model değişti; izdüşümü yeniden hesaplayın")
            doc_index = st.session_state.get(cache_key)
            if doc_index is None:
                doc_index = SearchIndex(engine.encode(texts,prompt="document"),ids,role="document")
                for key in list(st.session_state.keys()):
                    if key.startswith("document_index:"):
                        del st.session_state[key]
                st.session_state[cache_key] = doc_index
            query_vector = engine.encode([q],prompt="query")[0]
            results = doc_index.rank(query_vector,len(ids),role="query")
            st.session_state[result_key] = (signature,identity,q,k,results)
        except Exception as exc:
            st.error(f"Arama başarısız: {type(exc).__name__}: {exc}")
        finally:
            if not keep_in_memory:
                engine.close()
    result = st.session_state.get(result_key)
    if result and result[:4] == (signature,identity,q,k):
        show_results(records,[r for r in result[4] if r["row_id"] in allowed][:k], compact=compact)

    neighbors = st.expander("En Yakın ve En Uzak Komşular") if compact else st.container()
    with neighbors:
        choices = {r["row_id"]:r["text"] for r in records}
        default = ids.index(selected[0]) if selected and selected[0] in choices else 0
        row = st.selectbox("Referans cümle",ids,index=default,format_func=lambda r: choices[r],key="neighbor:"+signature+":"+str(default))
        direction = st.radio("Komşuluk",["En yakın","En uzak"],horizontal=True)
        ranked = index.neighbors(row,len(ids),direction=="En uzak")
        show_results(records,[r for r in ranked if r["row_id"] in allowed][:k], compact=compact)
