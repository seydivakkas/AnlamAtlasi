"""Shared settings for the fixed local Bilge-embedding-1B model."""
from pathlib import Path

import streamlit as st

MODEL_PATH = Path(__file__).resolve().parents[1] / "models/Bilge-embedding-1B"


def model_settings():
    state = st.session_state
    raw = state.get("shared:model:path", "")
    path = raw.strip() if isinstance(raw, str) and raw.strip() else str(MODEL_PATH)
    device = state.get("shared:model:device", state.get("shared:projection:device", "auto"))
    return path, device, True


def model_blocker(path, reviewed=True):
    folder = Path(path).expanduser() if path and path.strip() else None
    if folder is None or not folder.is_dir() or not any(weight.is_file() for weight in folder.glob("*.safetensors")):
        return "Yerel Bilge-embedding-1B ağırlıkları models/Bilge-embedding-1B klasöründe bulunamadı."
    if not reviewed:
        return "Yerel model onayı etkin değil."
    return None


def render_model_settings():
    state = st.session_state
    path, device, _ = model_settings()
    state["shared:model:path"] = path
    state["shared:model:reviewed"] = True

    def save_device():
        state["shared:model:device"] = state["model-ui:device"]

    state.setdefault("model-ui:device", device)
    with st.popover("Yerel modeli ayarla", icon=":material/settings:", width="stretch"):
        st.caption("Bilge-embedding-1B · 2048 boyut · çevrimdışı")
        st.selectbox(
            "İşlem birimi",
            ["auto", "cpu", "cuda"],
            key="model-ui:device",
            on_change=save_device,
            format_func=lambda value: {"auto": "Otomatik", "cpu": "CPU", "cuda": "CUDA"}[value],
        )
    return model_settings()
