import streamlit as st
import streamlit.components.v1 as components
from .advanced import gpu_payload, media_matches, media_type, renderer_html


def render_gpu(coordinates, ids, visual, colors):
    st.caption("WebGPU önizlemesi: GPU nokta çizimi ve OIT. Seçim, tooltip ve dışa aktarma için Plotly atlası korunur.")
    if visual.points:
        components.html(renderer_html(gpu_payload(coordinates, ids, visual.size, visual.opacity, colors)), height=465)
    else:
        st.info("Embedding katmanı gizli.")


def render_advanced(records=(), *, stacked=False):
    if stacked:
        col_mcp, col_media = st.container(), st.container()
    else:
        col_media, col_mcp = st.columns(2, gap="small")
    with col_media:
        with st.container(border=True):
            st.subheader("Yerel medya inceleyici")
            st.caption("Medya yalnız görüntülenir; Bilge modeli görsel veya ses embedding üretmez.")
            formats = {
                "Görsel": ["png", "jpg", "jpeg", "webp", "gif"],
                "Ses": ["wav", "mp3", "m4a", "ogg"],
                "Video": ["mp4", "webm"],
            }
            media_kind = st.pills("Medya türü", list(formats), default="Görsel") if stacked else None
            fields = sorted({k for r in records for k in r["metadata"]})
            field = st.selectbox(
                "Medya dosya adı metadata alanı",
                [None, *fields],
                format_func=lambda x: x or "Bağımsız medya",
            )
            upload = st.file_uploader(
                "Yerel görsel, ses veya video seç",
                type=formats[media_kind] if media_kind else [ext for group in formats.values() for ext in group],
            )
            if upload:
                if upload.size > 50 * 1024 * 1024:
                    st.error("Medya sınırı 50 MiB.")
                else:
                    mime = media_type(upload.name)
                    data = upload.getvalue()
                    st.caption(f"{upload.name} · {mime} · {upload.size / 1024:,.1f} KiB")
                    if mime.startswith("image/"):
                        st.image(data)
                    elif mime.startswith("audio/"):
                        st.audio(data, format=mime)
                    else:
                        st.video(data, format=mime)
                    if field:
                        rows = media_matches(records, field, upload.name)
                        st.write([{"Kimlik": r["row_id"], "Metin": r["text"]} for r in rows])

    with col_mcp:
        with st.container(border=True):
            st.subheader("Yerel MCP bağlantısı")
            st.caption("stdio üzerinden çalışır; ağ portu açmaz. Harici MCP istemcisi süreci başlatır.")
            st.code("python -m pip install -r requirements-mcp.txt", language="bash")
            st.code(
                '{"mcpServers":{"anlamatlasi":{"command":"python","args":["-m","anlamatlasi.mcp_server"]}}}',
                language="json",
            )
            st.write("Salt okunur araçlar: `compare_vectors`, `vector_statistics`. İstemci kendi 2048 boyutlu vektörlerini sağlar.")
            if st.button("MCP araçlarını doğrula", type="primary", width="stretch"):
                try:
                    from .mcp_client import check_connection

                    names = check_connection()
                    st.success("Yerel MCP bağlantısı kuruldu: " + ", ".join(names))
                except Exception as exc:
                    st.error(f"MCP bağlantısı başarısız: {type(exc).__name__}: {exc}")
