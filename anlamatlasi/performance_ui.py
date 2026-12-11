import pandas as pd
import streamlit as st
from .performance import hardware_snapshot,history,clear_history

def gib(value):
    return "Ölçülemedi" if value is None else f"{value/2**30:.2f} GiB"

def render_performance():
    st.header("Sistem ve Performans Laboratuvarı")
    st.caption("Ölçümler Streamlit sunucusunun çalıştığı bilgisayara aittir.")
    st.button("Donanım ölçümünü yenile")
    s=hardware_snapshot()
    st.write(s["platform"],s["cpu"] or "CPU modeli belirlenemedi")
    cols=st.columns(3)
    cols[0].metric("CPU kullanımı",f'{s["cpu_percent"]:.1f}%')
    cols[1].metric("Sistem RAM",gib(s["ram_used"])+" / "+gib(s["ram_total"]))
    cols[2].metric("Uygulama RSS",gib(s["process_rss"]))
    st.caption(f'Mantıksal işlemci: {s["logical_cpu"]}')
    st.subheader("GPU ve VRAM")
    st.write(s["gpu_status"])
    for g in s["gpus"]:
        st.write(g["name"])
        cols=st.columns(3)
        cols[0].metric("Cihaz VRAM",gib(g["device_used"])+" / "+gib(g["total"]))
        cols[1].metric("PyTorch ayrılmış VRAM",gib(g["allocated"]))
        cols[2].metric("GPU kullanımı","Ölçülemedi" if g["utilization"] is None else f'{g["utilization"]}%')
        st.caption("PyTorch rezervi: "+gib(g["reserved"]))
    st.subheader("Hedef donanım (ölçüm değil)")
    st.write("Intel Core i7 14. nesil · 32 GB RAM · RTX 4070 8 GB VRAM")
    st.subheader("İşlem performansı")
    if st.button("Ölçüm geçmişini temizle"):
        clear_history()
    rows=history()
    if rows:
        frame=pd.DataFrame(rows)
        st.dataframe(frame,hide_index=True)
        st.bar_chart(frame.groupby("operation")["elapsed_s"].mean())
        st.download_button("Performans ölçümlerini CSV indir",frame.to_csv(index=False).encode("utf-8-sig"),"performance.csv","text/csv")
    else:
        st.info("Henüz işlem ölçümü yok. Bir analiz veya gerçek embedding çalıştırın.")
    st.caption("Süreler duvar saati ölçümüdür. Cache hit çıkarım değildir. GPU tepe değeri PyTorch allocator kapsamındadır. Geçmiş süreç genelinde son 500 olaydır.")
    st.caption("WebGPU FPS ölçümü henüz mevcut değil; tahmin gösterilmez.")
