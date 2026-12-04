"""Streamlit entrypoint and sidebar shell for RoadSense AI."""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from pages.about import render_about_page
from pages.analytics import render_analytics_page
from pages.dashboard import render_dashboard_page
from pages.detection import render_detection_page
from pages.history import render_history_page
from utils.database import init_db
from utils.model_loader import ModelLoadStatus, get_cached_model_status, get_default_model_path
from utils.ui import inject_custom_css

LOGO_PATH = Path(__file__).resolve().parent / "assets" / "logo.png"

NAV_ITEMS = [
    ("Dashboard", ":material/dashboard:"),
    ("Pothole Detection", ":material/center_focus_strong:"),
    ("Detection History", ":material/history:"),
    ("Analytics", ":material/analytics:"),
    ("About Project", ":material/info:"),
]


def _init_session_state() -> None:
    st.session_state.setdefault("current_page", "Dashboard")
    st.session_state.setdefault("model_path", get_default_model_path())
    st.session_state.setdefault("recent_session_images", [])


def _render_sidebar() -> ModelLoadStatus:
    with st.sidebar:
        logo_col, brand_col = st.columns([1, 3], vertical_alignment="center")
        with logo_col:
            if LOGO_PATH.exists():
                st.image(str(LOGO_PATH), width=40)
        with brand_col:
            st.html(
                '<div style="line-height:1.25;">'
                '<div style="font-size:0.98rem; font-weight:600; color:#F4F4F5; letter-spacing:-0.01em;">RoadSense AI</div>'
                '<div style="font-size:0.74rem; color:#71717A;">Pothole Assessment</div>'
                "</div>"
            )

        st.html('<div class="rs-nav-heading">Navigation</div>')

        for page_name, icon_name in NAV_ITEMS:
            is_active = st.session_state["current_page"] == page_name
            if st.button(
                page_name,
                key=f"nav_{page_name}",
                icon=icon_name,
                type="primary" if is_active else "secondary",
                width="stretch",
            ):
                st.session_state["current_page"] = page_name
                st.rerun()

        model_status = get_cached_model_status(st.session_state["model_path"])

        st.markdown("<div style='height: 1rem;'></div>", unsafe_allow_html=True)
        if model_status.loaded:
            st.markdown(
                '<div class="rs-status-pill" style="width:100%; justify-content:flex-start;">'
                '<span class="rs-dot" style="background:#10B981;"></span>'
                "Model loaded · YOLOv8n</div>",
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                '<div class="rs-status-pill" style="width:100%; justify-content:flex-start; border-color:rgba(239,68,68,0.35);">'
                '<span class="rs-dot" style="background:#EF4444;"></span>'
                "Model not loaded</div>",
                unsafe_allow_html=True,
            )

    return model_status


def main() -> None:
    st.set_page_config(
        page_title="RoadSense AI · Pothole Detection",
        page_icon=str(LOGO_PATH) if LOGO_PATH.exists() else None,
        layout="wide",
        initial_sidebar_state="expanded",
    )

    _init_session_state()
    init_db()
    inject_custom_css()

    model_status = _render_sidebar()
    page = st.session_state["current_page"]

    if page == "Dashboard":
        render_dashboard_page(model_status)
    elif page == "Pothole Detection":
        render_detection_page(model_status)
    elif page == "Detection History":
        render_history_page(model_status)
    elif page == "Analytics":
        render_analytics_page(model_status)
    elif page == "About Project":
        render_about_page(model_status)


if __name__ == "__main__":
    main()
