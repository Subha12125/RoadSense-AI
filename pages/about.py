"""Project architecture, model diagnostics, and prototype severity documentation."""

from __future__ import annotations

import html

import streamlit as st

from utils.model_loader import ModelLoadStatus, get_default_model_path
from utils.severity import LOW_THRESHOLD_PCT, MEDIUM_THRESHOLD_PCT, SEVERITY_METHOD_NOTE
from utils.ui import (
    render_card_header,
    render_kpi_card,
    render_page_header,
    render_severity_notice,
)

_PIPELINE_STEPS = [
    (
        "01",
        "Image ingestion & normalization",
        "Decodes JPG, JPEG, PNG, WEBP, and BMP uploads in memory, corrects EXIF orientation, and converts frames to RGB without saving uploads to disk.",
    ),
    (
        "02",
        "Custom YOLOv8 Nano inference",
        "Runs Ultralytics prediction with custom pothole weights (class 0) using configurable confidence threshold and input resolution.",
    ),
    (
        "03",
        "Prototype area-based severity",
        "Computes each bounding box's pixel coverage relative to frame area and classifies detections into Low, Medium, or High tiers.",
    ),
    (
        "04",
        "Local logging & export",
        "Logs session metrics in local SQLite for real-data analytics and exports annotated PNG frames and CSV detection tables.",
    ),
]

_TECH_STACK = [
    ("Python + Streamlit", "Application & UI"),
    ("Ultralytics YOLOv8", "Object detection"),
    ("OpenCV", "Box & label rendering"),
    ("Pillow", "Image decoding & EXIF"),
    ("Pandas", "Tabular data & CSV"),
    ("Plotly", "Interactive charts"),
    ("SQLite", "Local session storage"),
    ("Custom Weights (.pt)", "Single-class detector"),
]


def _render_overview_strip(model_status: ModelLoadStatus) -> None:
    classes = ", ".join((model_status.class_names or {0: "pothole"}).values())
    model_state = "Loaded" if model_status.loaded else "Offline"
    size_caption = (
        f"{model_status.file_size_mb} MB · {classes}"
        if model_status.loaded
        else "Weights missing"
    )

    cols = st.columns(4, gap="medium")
    specs = [
        ("Detector", "YOLOv8n", size_caption),
        ("Model state", model_state, f"Device: {model_status.device or 'cpu'}"),
        ("Default input", "640 px", "Configurable 320–1024 px"),
        ("Persistence", "SQLite", "Metadata only, no disk images"),
    ]
    for col, (label, val, caption) in zip(cols, specs):
        with col:
            render_kpi_card(label, val, caption)


def _render_pipeline_card() -> None:
    with st.container(border=True):
        render_card_header(
            "System pipeline",
            "End-to-end processing flow from uploaded road imagery to recorded analytics.",
        )
        steps_html = "".join(
            f'<div class="rs-step">'
            f'<span class="rs-step-num">{num}</span>'
            f'<div><div class="rs-step-title">{html.escape(title)}</div>'
            f'<div class="rs-step-desc">{html.escape(desc)}</div></div>'
            f"</div>"
            for num, title, desc in _PIPELINE_STEPS
        )
        st.html(f'<div class="rs-pipeline">{steps_html}</div>')


def _render_severity_card() -> None:
    with st.container(border=True):
        render_card_header(
            "Prototype severity rules",
            "Provisional 2D bounding-box coverage thresholds relative to total image area.",
        )
        rows = [
            ("rs-badge-low", "Low", "Small localized defect footprint", f"< {LOW_THRESHOLD_PCT:.0f}%"),
            ("rs-badge-medium", "Medium", "Moderate road surface coverage", f"{LOW_THRESHOLD_PCT:.0f}% – < {MEDIUM_THRESHOLD_PCT:.0f}%"),
            ("rs-badge-high", "High", "Large bounding-box frame share", f">= {MEDIUM_THRESHOLD_PCT:.0f}%"),
        ]
        rows_html = "".join(
            f'<div class="rs-sev-row">'
            f'<div class="rs-sev-left">'
            f'<span class="rs-badge {badge_cls}">{label}</span>'
            f'<span class="rs-sev-desc">{html.escape(desc)}</span>'
            f"</div>"
            f'<span class="rs-sev-range">{html.escape(rng)}</span>'
            f"</div>"
            for badge_cls, label, desc, rng in rows
        )
        st.html(f'<div class="rs-sev-table">{rows_html}</div>')
        render_severity_notice(SEVERITY_METHOD_NOTE)


def _render_model_diagnostics_card(model_status: ModelLoadStatus) -> None:
    with st.container(border=True):
        render_card_header(
            "Model configuration",
            "Configure the custom YOLOv8 weights path and inspect runtime diagnostics.",
        )
        current_path = st.session_state.get("model_path", get_default_model_path())
        input_col, reset_col = st.columns([3, 1], vertical_alignment="bottom", gap="small")
        with input_col:
            new_path = st.text_input(
                "Weights path",
                value=current_path,
                help="Relative or absolute path to custom YOLOv8 .pt weights.",
            ).strip()
        with reset_col:
            if st.button("Reset", type="secondary", width="stretch"):
                default_path = get_default_model_path()
                if current_path != default_path:
                    st.session_state["model_path"] = default_path
                    st.rerun()

        if new_path and new_path != current_path:
            st.session_state["model_path"] = new_path
            st.rerun()

        status_text = "Loaded" if model_status.loaded else "Missing"
        dot_color = "#10B981" if model_status.loaded else "#EF4444"
        classes_str = (
            ", ".join(f"{cid}: {name}" for cid, name in (model_status.class_names or {}).items())
            if model_status.loaded
            else "0: pothole (expected)"
        )
        size_str = f"{model_status.file_size_mb} MB" if model_status.file_size_mb else "N/A"
        device_str = model_status.device or "N/A"

        kv_rows = [
            ("Status", f'<span style="color:{dot_color};">●</span> {html.escape(status_text)}'),
            ("Configured path", f"<code>{html.escape(model_status.model_path)}</code>"),
            ("Weights size", html.escape(size_str)),
            ("Device", html.escape(device_str)),
            ("Classes", html.escape(classes_str)),
        ]
        kv_html = "".join(
            f'<div class="rs-kv-row"><span class="rs-kv-key">{key}</span>'
            f'<span class="rs-kv-val">{val}</span></div>'
            for key, val in kv_rows
        )
        st.html(f'<div class="rs-kv-list">{kv_html}</div>')

        if not model_status.loaded and model_status.error_message:
            st.warning(model_status.error_message)


def _render_stack_card() -> None:
    with st.container(border=True):
        render_card_header(
            "Technology stack",
            "Core libraries powering detection, visualization, and storage.",
        )
        items_html = "".join(
            f'<div class="rs-stack-item">'
            f'<div class="rs-stack-name">{html.escape(name)}</div>'
            f'<div class="rs-stack-role">{html.escape(role)}</div>'
            f"</div>"
            for name, role in _TECH_STACK
        )
        st.html(f'<div class="rs-stack-grid">{items_html}</div>')


def render_about_page(model_status: ModelLoadStatus) -> None:
    render_page_header(
        eyebrow="Documentation",
        title="About RoadSense AI",
        subtitle=(
            "Architecture, custom YOLOv8 Nano diagnostics, and prototype severity "
            "estimation rules for road surface pothole assessment."
        ),
        model_status=model_status,
    )

    _render_overview_strip(model_status)
    st.markdown("<div style='height: 0.9rem;'></div>", unsafe_allow_html=True)

    left_col, right_col = st.columns([1.3, 1], gap="medium")
    with left_col:
        _render_pipeline_card()
        _render_severity_card()
    with right_col:
        _render_model_diagnostics_card(model_status)
        _render_stack_card()
