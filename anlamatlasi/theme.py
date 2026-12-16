"""Offline scientific workbench theme and layout helpers for AnlamAtlasi."""
from html import escape
from pathlib import Path

import psutil
import streamlit as st

_NAV_ICONS = ("◇", "▤", "⌕", "⠿", "Aa", "▱", "↗", "◫", "⇄", "§")


def apply_theme() -> None:
    """Load the local workbench stylesheet."""
    css = Path(__file__).with_name("workbench.css").read_text(encoding="utf-8")
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def render_application_bar() -> None:
    cpu = round(psutil.cpu_percent(interval=0.05))
    memory = psutil.virtual_memory()
    ram = f"{(memory.total - memory.available) / 2**30:.1f} / {memory.total / 2**30:.0f} GB"
    st.markdown(
        '<div class="aa-appbar">'
        '<div class="aa-brand"><span class="aa-brand-mark" aria-hidden="true">⌁</span>AnlamAtlası</div>'
        '<div class="aa-product"><strong>Çevrimdışı Türkçe Embedding Araştırma Platformu</strong>'
        '<span>Yerel anlamsal temsil, analiz ve görselleştirme</span></div>'
        '<div class="aa-app-status"><span><i></i> Yerel Mod (Çevrimdışı)</span>'
        '<span>Model · Bilge-embedding-1B</span></div>'
        '<div class="aa-app-telemetry">'
        f'<div><span>CPU %{cpu}</span><span>RAM {ram}</span></div>'
        f'<progress value="{cpu}" max="100" aria-label="CPU kullanımı"></progress>'
        '</div></div>',
        unsafe_allow_html=True,
    )


def render_sidebar_status(record_count: int, projection_ready: bool) -> None:
    status = "İzdüşüm hesaplandı" if projection_ready else "İzdüşüm bekleniyor"
    st.sidebar.markdown(
        '<div class="aa-side-card">'
        '<strong>Bilge-embedding-1B</strong>'
        f'<div class="aa-model-state">{status}</div>'
        '<div class="aa-side-row"><span>Vektör boyutu</span><b>2.048</b></div>'
        f'<div class="aa-side-row"><span>Etkin veri</span><b>{record_count:,} kayıt</b></div>'
        '</div>',
        unsafe_allow_html=True,
    )


def render_workspace_header(title: str, subtitle: str, record_count: int, extra_badges: tuple[tuple[str, str], ...] = ()) -> None:
    """Render a consistent top header bar for each workspace."""
    badges = [
        (f"{record_count} kayıt", "aa-badge-accent" if record_count else ""),
        *extra_badges,
    ]
    badge_html = "".join(
        f'<span class="aa-badge {cls}">{escape(label)}</span>'
        for label, cls in badges
    )
    from .workspace import ALL_WORKSPACES

    icon = _NAV_ICONS[ALL_WORKSPACES.index(title)]
    st.markdown(
        f'<div class="aa-header">'
        f'<div class="aa-heading"><span class="aa-heading-icon" aria-hidden="true">{icon}</span>'
        f'<h1 class="aa-header-title">{escape(title)}</h1>'
        f'<p class="aa-header-desc">{escape(subtitle)}</p></div>'
        f'<div class="aa-badges">{badge_html}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )


def render_empty_state(title: str, body: str) -> None:
    """Render a clean, structured empty-state guidance panel."""
    st.markdown(
        f'<div class="aa-empty"><h4>{escape(title)}</h4><p>{escape(body)}</p></div>',
        unsafe_allow_html=True,
    )
