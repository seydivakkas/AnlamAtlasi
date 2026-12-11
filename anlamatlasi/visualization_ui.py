"""Real Streamlit controls for F26–F28."""
import streamlit as st
from .visualization import VisualConfig

FIELDS = ("size","opacity","points","contours","labels","outliers")

def render_visual_controls():
    defaults = VisualConfig()
    prefix = "visual:"
    def reset():
        for field in FIELDS:
            st.session_state[prefix+field] = getattr(defaults,field)
    with st.expander("Görselleştirme kontrol paneli",expanded=True):
        st.button("Varsayılan ayarlara dön",on_click=reset,key=prefix+"reset")
        size = st.slider("Nokta boyutu (px)",1,30,defaults.size,key=prefix+"size")
        opacity = st.slider("Saydamlık (opaklık)",.05,1.0,defaults.opacity,.05,key=prefix+"opacity")
        st.caption("Düşük opaklık noktaları daha saydam yapar.")
        st.markdown("**Katman yönetimi**")
        points = st.checkbox("Embedding noktaları",value=True,key=prefix+"points")
        contours = st.checkbox("Yoğunluk konturları",value=True,key=prefix+"contours")
        labels = st.checkbox("Küme etiketleri",value=True,key=prefix+"labels")
        outliers = st.checkbox("Aykırı noktalar",value=True,key=prefix+"outliers")
    return VisualConfig(size,opacity,points,contours,labels,outliers)
