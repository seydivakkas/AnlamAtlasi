import pandas as pd
import streamlit as st
from .performance import clear_history, hardware_snapshot, history


def gib(value):
    return "Ölçülemedi" if value is None else f"{value / 2**30:.2f} GiB"


def render_performance(*, header_actions=False):
    if not header_actions:
        top_l, top_r = st.columns([3.0, 1.0], vertical_alignment="center")
        top_l.caption("Ölçümler Streamlit sunucusunun çalıştığı bilgisayara aittir.")
        top_r.button("Donanım ölçümünü yenile", width="stretch")

    s = hardware_snapshot()
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("CPU kullanımı", f'{s["cpu_percent"]:.1f}%')
    m2.metric("Sistem RAM", f'{s["ram_used"] / 2**30:.1f} / {s["ram_total"] / 2**30:.0f} GiB')
    if header_actions:
        gpu = next(iter(s["gpus"]), {})
        utilization = gpu.get("utilization")
        m3.metric("GPU kullanımı", f"{utilization}%" if utilization is not None else "Ölçülemedi")
        m4.metric("VRAM", gib(gpu.get("device_used")))
    else:
        m3.metric("Uygulama RSS", gib(s["process_rss"]))
        m4.metric("Mantıksal işlemci", str(s["logical_cpu"]))

    st.caption(f'Platform: {s["platform"]} · {s["cpu"] or "CPU modeli belirlenemedi"}')

    if header_actions:
        hardware, events = st.columns([1, 2.25], gap="small")
        hw_l = hw_r = hardware
        with hardware, st.container(border=True):
            st.subheader("Sistem Telemetrisi")
            st.progress(int(s["cpu_percent"]), text="CPU kullanımı")
            st.progress(min(100, round(100 * s["ram_used"] / s["ram_total"])), text="RAM kullanımı")
            st.caption(f'Mantıksal işlemci · {s["logical_cpu"]}  |  Uygulama RSS · {gib(s["process_rss"])}')
    else:
        hw_l, hw_r = st.columns(2, gap="small")
        events = st.container()
    with hw_l:
        with st.container(border=True):
            st.subheader("GPU ve VRAM (Ölçülen)")
            status = {
                "CUDA available": "CUDA etkin",
                "CUDA unavailable": "CUDA kullanılamıyor",
                "PyTorch not installed": "PyTorch kurulu değil",
            }.get(s["gpu_status"], s["gpu_status"])
            st.write(status)
            for g in s["gpus"]:
                st.markdown(f'**{g["name"]}**')
                cols = [st] * 3 if header_actions else st.columns(3)
                cols[0].metric("Cihaz VRAM", gib(g["device_used"]) + " / " + gib(g["total"]))
                cols[1].metric("PyTorch ayrılmış", gib(g["allocated"]))
                cols[2].metric("GPU kullanımı", "Ölçülemedi" if g["utilization"] is None else f'{g["utilization"]}%')
                st.caption("PyTorch rezervi: " + gib(g["reserved"]))
    with hw_r:
        with st.container(border=True):
            st.subheader("Hedef donanım (ölçüm değil)")
            st.write("Intel Core i7 14. nesil · 32 GB RAM · RTX 4070 8 GB VRAM")
            st.caption("WebGPU FPS ölçümü henüz mevcut değil; tahmin gösterilmez.")

    with events, st.container(border=True):
        h_l, h_r = st.columns([3.0, 1.0], vertical_alignment="center")
        h_l.subheader("Performans Geçmişi")
        if h_r.button("Geçmişi temizle", width="stretch"):
            clear_history()
        rows = history()
        if rows:
            frame = pd.DataFrame(rows)
            shown = frame.assign(timestamp=pd.to_datetime(frame["timestamp"], unit="s"))
            shown = shown.rename(columns={
                "operation": "İşlem", "elapsed_s": "Süre (sn)", "count": "Öğe",
                "items_per_s": "Öğe/sn", "timestamp": "Ölçüm zamanı", "device": "Cihaz", "status": "Durum",
            })
            st.dataframe(shown, hide_index=True, width="stretch", height=255 if header_actions else "auto")
            if header_actions:
                st.subheader("Gecikme ve İşlem Hızı Trendi")
                timeline = frame.assign(
                    Saat=pd.to_datetime(frame["timestamp"], unit="s"),
                    Gecikme=frame["elapsed_s"] * 1000,
                )
                st.line_chart(timeline, x="Saat", y="Gecikme", color="#6035dd", height=210,
                              y_label="Gecikme (ms)")
                if frame["items_per_s"].notna().any():
                    st.line_chart(timeline, x="Saat", y="items_per_s", color="#198956", height=170,
                                  y_label="Öğe / saniye")
            else:
                st.bar_chart(frame.groupby("operation")["elapsed_s"].mean())
            st.download_button(
                "Performans ölçümlerini CSV indir",
                frame.to_csv(index=False).encode("utf-8-sig"),
                "performance.csv",
                "text/csv",
            )
        else:
            st.info("Henüz işlem ölçümü yok. Bir analiz veya gerçek embedding çalıştırın.")
        st.caption(
            "Süreler duvar saati ölçümüdür. Cache hit çıkarım değildir. "
            "GPU tepe değeri PyTorch allocator kapsamındadır. Geçmiş süreç genelinde son 500 olaydır."
        )
