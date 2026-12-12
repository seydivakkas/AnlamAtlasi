"""Review a local source before replacing the active dataset."""
from contextlib import nullcontext
from pathlib import Path

import pandas as pd
import streamlit as st

from .dataset import DatasetError
from .dataset_import import FORMATS, MAX_SAMPLE, inspect_source, prepare_records
from .workspace import set_records

PENDING = "dataset:pending-import"


def _stamp(path):
    stat = path.stat()
    return stat.st_size, stat.st_mtime_ns, stat.st_ino


def render_import():
    with st.expander("Dış veri kümesi aç", expanded=not st.session_state.get("dataset_records")):
        mode = st.radio("Dosya konumu", ["Dosya yükle", "Yerel dosya yolu"], horizontal=True, key="import:mode")
        if mode == "Dosya yükle":
            generation = st.session_state.get("dataset:upload_generation", 0)
            upload = st.file_uploader("CSV, TXT, JSON, JSONL veya Parquet seçin", type=list(FORMATS),
                                      max_upload_size=20, key=f"dataset:upload:{generation}")
            st.caption("20 MB üzerindeki dosyalar için Yerel dosya yolu seçeneğini kullanın.")
            if upload is None:
                st.session_state.pop(PENDING, None)
                return
            name = upload.name
            identity = ("upload", upload.file_id, upload.size)
            context = nullcontext(upload)
            path = None
        else:
            value = st.text_input("Dosyanın tam yolu", placeholder=r"C:\Veriler\yorumlar.parquet",
                                  key="import:path").strip().strip('"')
            if not value:
                st.session_state.pop(PENDING, None)
                return
            try:
                candidate = Path(value).expanduser()
                if not candidate.is_absolute() or str(candidate).startswith("\\\\"):
                    raise DatasetError("Bu bilgisayardaki dosyanın tam yolunu girin.")
                path = candidate.resolve(strict=True)
                if str(path).startswith("\\\\") or not path.is_file():
                    raise DatasetError("Yerel bir normal dosya seçin.")
                identity = (str(path), _stamp(path))
                name = path.name
            except (DatasetError, OSError, RuntimeError, ValueError) as exc:
                st.session_state.pop(PENDING, None)
                st.error(f"Dosya açılamadı: {exc}")
                return

        pending = st.session_state.get(PENDING)
        if pending and pending[0] != identity:
            st.session_state.pop(PENDING, None)
            pending = None
        try:
            if path is not None:
                context = path.open("rb")
            with context as source:
                preview = inspect_source(source, name)
                st.dataframe(pd.DataFrame([{field: str(row.get(field, ""))[:180] for field in preview.columns}
                                           for row in preview.rows]), hide_index=True, height=215)
                st.caption("İlk 12 kayıt gösteriliyor. Sütunlar ilk 100 kayıttan belirlenir.")
                with st.form("dataset:prepare-form"):
                    preferred = next((i for i, field in enumerate(preview.columns)
                                      if field.casefold() in {"metin", "text"}), 0)
                    column = st.selectbox("Metin sütunu", preview.columns, index=preferred)
                    fields = st.multiselect("Metadata sütunları", preview.columns, max_selections=24)
                    size = int(st.number_input("Analize alınacak en fazla kayıt", 1, MAX_SAMPLE, 500))
                    seed = int(st.number_input("Örnekleme tohumu", 0, 2**32 - 1, 42))
                    drop = st.checkbox("Yinelenen metinlerden yalnızca ilkini tut", value=True)
                    provenance = {"filename": name}
                    with st.expander("Kaynak bilgisi (isteğe bağlı)"):
                        for field, label in (("name", "Veri kümesi adı"), ("url", "Kaynak bağlantısı"),
                                             ("revision", "Sürüm"), ("license", "Lisans")):
                            entered = st.text_input(label, max_chars=2048, key="import:source:" + field).strip()
                            if entered:
                                provenance[field] = entered
                    prepare = st.form_submit_button("Örneği hazırla", type="primary")
                if prepare:
                    st.session_state.pop(PENDING, None)
                    with st.spinner("Dosya taranıyor ve analiz örneği seçiliyor…"):
                        prepared = prepare_records(source, name, column, fields, size, seed, drop)
                    if path is not None and _stamp(path) != identity[1]:
                        raise DatasetError("Dosya hazırlanırken değişti. Örneği yeniden hazırlayın.")
                    pending = (identity, prepared, provenance)
                    st.session_state[PENDING] = pending
        except (DatasetError, OSError, ValueError, ImportError) as exc:
            st.session_state.pop(PENDING, None)
            st.error(f"Veri hazırlanamadı: {exc}")
            return

        if pending:
            _, prepared, provenance = pending
            st.write(f"{prepared.total:,} kayıt tarandı · {prepared.blank:,} geçersiz veya boş metin · "
                     f"{prepared.duplicates:,} yinelenen metin · {len(prepared.records):,} kayıt hazır")
            st.caption("Hazırlanan örnek onaylandığında etkin veri kümesi olarak açılır.")
            confirm, cancel = st.columns(2)
            if confirm.button("Etkin veri olarak aç", type="primary", key="dataset:confirm-import"):
                st.session_state.pop(PENDING, None)
                st.session_state.pop("restored_records", None)
                set_records(st.session_state, prepared.records)
                st.session_state["dataset:source-name"] = name
                st.session_state["dataset:source"] = provenance
                st.rerun()
            if cancel.button("Vazgeç", key="dataset:cancel-import"):
                st.session_state.pop(PENDING, None)
                st.rerun()
