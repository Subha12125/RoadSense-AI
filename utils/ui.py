"""Shared dark-theme design tokens, card primitives, and Plotly styling."""

from __future__ import annotations

import html
from typing import Any, Optional

import plotly.graph_objects as go
import streamlit as st

from utils.model_loader import ModelLoadStatus

_THEME_CSS = """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap');

    :root {
        --bg-canvas: #090B10;
        --bg-surface: #11131A;
        --bg-surface-hover: #171A23;
        --border-hairline: rgba(255, 255, 255, 0.08);
        --border-strong: rgba(255, 255, 255, 0.14);
        --text-primary: #F4F4F5;
        --text-secondary: #A1A1AA;
        --text-muted: #71717A;
        --accent-blue: #3B82F6;
    }

    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
    }

    .stApp {
        background-color: var(--bg-canvas);
        color: var(--text-primary);
    }

    /* Hide deploy/chrome noise while keeping the sidebar toggle accessible */
    #MainMenu,
    footer,
    [data-testid="stAppDeployButton"],
    .stDeployButton {
        display: none !important;
    }

    [data-testid="stHeader"] {
        background-color: rgba(9, 11, 16, 0.85);
        backdrop-filter: blur(8px);
        border-bottom: 1px solid rgba(255, 255, 255, 0.04);
    }

    [data-testid="stExpandSidebarButton"] {
        visibility: visible !important;
        color: #E4E4E7 !important;
        border: 1px solid rgba(255, 255, 255, 0.12) !important;
        border-radius: 8px !important;
        background-color: #11131A !important;
    }
    [data-testid="stExpandSidebarButton"]:hover {
        border-color: rgba(255, 255, 255, 0.25) !important;
        color: #FFFFFF !important;
    }

    .block-container {
        padding-top: 3.6rem;
        padding-bottom: 2.75rem;
        max-width: 1360px;
    }

    /* Native st.container(border=True) styled with hairline borders */
    [data-testid="stVerticalBlockBorderWrapper"] {
        background-color: var(--bg-surface);
        border: 1px solid var(--border-hairline) !important;
        border-radius: 12px !important;
        padding: 1.15rem 1.25rem !important;
        box-shadow: none !important;
    }

    /* Sidebar */
    [data-testid="stSidebar"] {
        background-color: #0D0F15;
        border-right: 1px solid var(--border-hairline);
    }
    [data-testid="stSidebar"] .block-container {
        padding-top: 1.25rem;
        padding-bottom: 1.5rem;
    }

    .rs-nav-heading {
        font-size: 0.72rem;
        font-weight: 500;
        color: var(--text-muted);
        margin: 0.85rem 0 0.4rem 0.2rem;
    }

    [data-testid="stSidebar"] div.stButton > button {
        width: 100%;
        justify-content: flex-start;
        text-align: left;
        border-radius: 8px;
        padding: 0.52rem 0.78rem;
        font-size: 0.875rem;
        font-weight: 500;
        border: 1px solid transparent;
        background-color: transparent;
        color: var(--text-secondary);
        transition: background-color 0.14s ease, color 0.14s ease;
    }
    [data-testid="stSidebar"] div.stButton > button:hover {
        background-color: rgba(255, 255, 255, 0.04);
        color: var(--text-primary);
    }
    [data-testid="stSidebar"] div.stButton > button[kind="primary"] {
        background-color: rgba(255, 255, 255, 0.07);
        border: 1px solid rgba(255, 255, 255, 0.1);
        color: #FFFFFF;
        font-weight: 600;
    }

    /* Main area buttons */
    .stMain div.stButton > button[kind="primary"],
    .stMain div.stDownloadButton > button {
        background-color: #2563EB;
        color: #FFFFFF;
        border: 1px solid #3B82F6;
        border-radius: 8px;
        font-weight: 500;
        font-size: 0.88rem;
        min-height: 2.55rem;
        transition: background-color 0.14s ease;
    }
    .stMain div.stButton > button[kind="primary"]:hover,
    .stMain div.stDownloadButton > button:hover {
        background-color: #3B82F6;
    }
    .stMain div.stButton > button[kind="secondary"] {
        background-color: var(--bg-surface);
        color: var(--text-primary);
        border: 1px solid var(--border-strong);
        border-radius: 8px;
        font-size: 0.875rem;
        min-height: 2.45rem;
    }
    .stMain div.stButton > button[kind="secondary"]:hover {
        background-color: var(--bg-surface-hover);
        border-color: rgba(255, 255, 255, 0.25);
    }

    /* Page header */
    .rs-header-row {
        display: flex;
        justify-content: space-between;
        align-items: flex-end;
        gap: 1rem;
        padding-bottom: 1.05rem;
        margin-bottom: 1.25rem;
        border-bottom: 1px solid var(--border-hairline);
        flex-wrap: wrap;
    }
    .rs-title {
        font-size: 1.55rem;
        font-weight: 600;
        letter-spacing: -0.025em;
        color: var(--text-primary);
        margin: 0;
        line-height: 1.25;
    }
    .rs-subtitle {
        font-size: 0.89rem;
        color: var(--text-secondary);
        margin: 0.25rem 0 0 0;
        line-height: 1.48;
        max-width: 740px;
    }

    /* Compact model status tag */
    .rs-status-pill {
        display: inline-flex;
        align-items: center;
        gap: 0.42rem;
        padding: 0.3rem 0.68rem;
        border-radius: 6px;
        font-size: 0.76rem;
        font-weight: 500;
        font-family: 'JetBrains Mono', monospace;
        background-color: var(--bg-surface);
        border: 1px solid var(--border-hairline);
        color: var(--text-secondary);
        white-space: nowrap;
    }
    .rs-dot {
        width: 6px;
        height: 6px;
        border-radius: 50%;
        display: inline-block;
    }

    /* Clean metric cards (Linear / Vercel style: hairline border, no neon stripes) */
    .rs-kpi-card {
        background-color: var(--bg-surface);
        border: 1px solid var(--border-hairline);
        border-radius: 10px;
        padding: 1rem 1.15rem;
        transition: border-color 0.15s ease;
    }
    .rs-kpi-card:hover {
        border-color: var(--border-strong);
    }
    .rs-kpi-label {
        font-size: 0.8rem;
        font-weight: 500;
        color: var(--text-secondary);
        margin-bottom: 0.45rem;
    }
    .rs-kpi-value {
        font-size: 1.72rem;
        font-weight: 600;
        color: var(--text-primary);
        line-height: 1.15;
        letter-spacing: -0.025em;
        font-variant-numeric: tabular-nums;
    }
    .rs-kpi-caption {
        margin-top: 0.42rem;
        font-size: 0.76rem;
        color: var(--text-muted);
    }

    /* Card titles */
    .rs-card-title {
        font-size: 0.95rem;
        font-weight: 600;
        color: var(--text-primary);
        margin: 0;
        line-height: 1.3;
    }
    .rs-card-desc {
        font-size: 0.81rem;
        color: var(--text-secondary);
        margin: 0.2rem 0 0.85rem 0;
        line-height: 1.45;
    }

    /* Empty state */
    .rs-empty {
        background-color: rgba(255, 255, 255, 0.015);
        border: 1px dashed rgba(255, 255, 255, 0.12);
        border-radius: 10px;
        padding: 1.9rem 1.4rem;
        text-align: center;
        margin: 0.35rem 0;
    }
    .rs-empty-title {
        font-size: 0.94rem;
        font-weight: 600;
        color: var(--text-primary);
        margin-bottom: 0.3rem;
    }
    .rs-empty-body {
        font-size: 0.83rem;
        color: var(--text-secondary);
        max-width: 500px;
        margin: 0 auto;
        line-height: 1.5;
    }

    /* Sidebar status panel */
    .rs-sidebar-status {
        border-radius: 8px;
        padding: 0.72rem 0.85rem;
        font-size: 0.78rem;
        line-height: 1.5;
        margin-top: 0.4rem;
        background-color: rgba(255, 255, 255, 0.025);
        border: 1px solid var(--border-hairline);
        color: var(--text-secondary);
    }
    .rs-status-ok {
        border-color: rgba(16, 185, 129, 0.28);
    }
    .rs-status-warn {
        border-color: rgba(239, 68, 68, 0.32);
    }

    /* Prototype notice */
    .rs-notice {
        background-color: rgba(255, 255, 255, 0.025);
        border: 1px solid var(--border-hairline);
        border-left: 2px solid var(--accent-blue);
        border-radius: 8px;
        padding: 0.75rem 0.95rem;
        font-size: 0.81rem;
        color: var(--text-secondary);
        line-height: 1.5;
        margin: 0.6rem 0;
    }

    /* Severity chips */
    .rs-legend-row {
        display: flex;
        flex-wrap: wrap;
        gap: 0.45rem;
        margin: 0.35rem 0;
    }
    .rs-badge {
        display: inline-flex;
        align-items: center;
        gap: 0.35rem;
        padding: 0.2rem 0.55rem;
        border-radius: 6px;
        font-size: 0.74rem;
        font-weight: 500;
        background-color: rgba(255, 255, 255, 0.03);
        border: 1px solid var(--border-hairline);
    }
    .rs-badge-low { color: #22D3EE; border-color: rgba(34, 211, 238, 0.28); }
    .rs-badge-medium { color: #FBBF24; border-color: rgba(245, 158, 11, 0.28); }
    .rs-badge-high { color: #F87171; border-color: rgba(239, 68, 68, 0.28); }

    /* Dropzone & dataframe */
    [data-testid="stFileUploaderDropzone"] {
        background-color: #0D0F15;
        border: 1px dashed rgba(255, 255, 255, 0.14);
        border-radius: 10px;
    }
    [data-testid="stFileUploaderDropzone"]:hover {
        border-color: var(--accent-blue);
    }
    [data-testid="stDataFrame"] {
        border: 1px solid var(--border-hairline);
        border-radius: 8px;
        overflow: hidden;
    }

    /* About page structured spec rows, pipeline steps, and stack grid */
    .rs-pipeline {
        display: flex;
        flex-direction: column;
        gap: 0.65rem;
    }
    .rs-step {
        display: flex;
        align-items: flex-start;
        gap: 0.85rem;
        padding: 0.72rem 0.85rem;
        border-radius: 8px;
        background-color: rgba(255, 255, 255, 0.02);
        border: 1px solid var(--border-hairline);
    }
    .rs-step-num {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.75rem;
        font-weight: 600;
        color: #60A5FA;
        background-color: rgba(59, 130, 246, 0.12);
        border: 1px solid rgba(59, 130, 246, 0.25);
        border-radius: 6px;
        padding: 0.18rem 0.45rem;
        line-height: 1.3;
        flex-shrink: 0;
        margin-top: 0.08rem;
    }
    .rs-step-title {
        font-size: 0.87rem;
        font-weight: 600;
        color: var(--text-primary);
        line-height: 1.3;
    }
    .rs-step-desc {
        font-size: 0.8rem;
        color: var(--text-secondary);
        margin-top: 0.18rem;
        line-height: 1.45;
    }

    .rs-sev-table {
        display: flex;
        flex-direction: column;
        gap: 0.5rem;
        margin-bottom: 0.75rem;
    }
    .rs-sev-row {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 0.75rem;
        padding: 0.65rem 0.85rem;
        border-radius: 8px;
        background-color: rgba(255, 255, 255, 0.02);
        border: 1px solid var(--border-hairline);
    }
    .rs-sev-left {
        display: flex;
        align-items: center;
        gap: 0.65rem;
    }
    .rs-sev-desc {
        font-size: 0.81rem;
        color: var(--text-secondary);
    }
    .rs-sev-range {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.78rem;
        color: var(--text-primary);
        white-space: nowrap;
    }

    .rs-kv-list {
        display: flex;
        flex-direction: column;
        border: 1px solid var(--border-hairline);
        border-radius: 8px;
        overflow: hidden;
        margin-top: 0.55rem;
    }
    .rs-kv-row {
        display: flex;
        justify-content: space-between;
        align-items: center;
        gap: 0.75rem;
        padding: 0.56rem 0.82rem;
        border-bottom: 1px solid var(--border-hairline);
        font-size: 0.81rem;
    }
    .rs-kv-row:last-child {
        border-bottom: none;
    }
    .rs-kv-key {
        color: var(--text-secondary);
        white-space: nowrap;
    }
    .rs-kv-val {
        color: var(--text-primary);
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.78rem;
        text-align: right;
        word-break: break-all;
    }

    .rs-stack-grid {
        display: grid;
        grid-template-columns: repeat(2, minmax(0, 1fr));
        gap: 0.55rem;
    }
    .rs-stack-item {
        padding: 0.62rem 0.78rem;
        border-radius: 8px;
        background-color: rgba(255, 255, 255, 0.02);
        border: 1px solid var(--border-hairline);
    }
    .rs-stack-name {
        font-size: 0.83rem;
        font-weight: 600;
        color: var(--text-primary);
    }
    .rs-stack-role {
        font-size: 0.75rem;
        color: var(--text-muted);
        margin-top: 0.14rem;
    }
</style>
"""


def inject_custom_css() -> None:
    st.markdown(_THEME_CSS, unsafe_allow_html=True)


def render_page_header(
    eyebrow: str,
    title: str,
    subtitle: str,
    model_status: Optional[ModelLoadStatus] = None,
) -> None:
    """Render a clean header row with optional model runtime status."""
    _ = eyebrow  # Kept in signature for compatibility; omitted for a cleaner header.
    pill_html = ""
    if model_status is not None:
        if model_status.loaded:
            device_label = (model_status.device or "cpu").lower()
            pill_html = (
                '<div class="rs-status-pill">'
                '<span class="rs-dot" style="background:#10B981;"></span>'
                f"yolov8n · {html.escape(device_label)}</div>"
            )
        else:
            pill_html = (
                '<div class="rs-status-pill">'
                '<span class="rs-dot" style="background:#EF4444;"></span>'
                "model offline</div>"
            )

    st.html(
        f'<div class="rs-header-row">'
        f'<div><h1 class="rs-title">{html.escape(title)}</h1>'
        f'<p class="rs-subtitle">{html.escape(subtitle)}</p></div>'
        f"{pill_html}</div>"
    )


def render_card_header(title: str, description: str = "") -> None:
    desc_html = f'<p class="rs-card-desc">{html.escape(description)}</p>' if description else ""
    st.html(f'<div class="rs-card-title">{html.escape(title)}</div>{desc_html}')


def render_kpi_card(
    label: str,
    value: str,
    caption: str,
    accent_color: str = "#3B82F6",
) -> None:
    _ = accent_color
    st.html(
        f'<div class="rs-kpi-card">'
        f'<div class="rs-kpi-label">{html.escape(label)}</div>'
        f'<div class="rs-kpi-value">{html.escape(value)}</div>'
        f'<div class="rs-kpi-caption">{html.escape(caption)}</div>'
        f"</div>"
    )


def render_empty_state(title: str, message: str) -> None:
    st.html(
        f'<div class="rs-empty">'
        f'<div class="rs-empty-title">{html.escape(title)}</div>'
        f'<div class="rs-empty-body">{html.escape(message)}</div>'
        f"</div>"
    )


def render_severity_notice(text: str) -> None:
    st.html(f'<div class="rs-notice">{html.escape(text)}</div>')


def render_severity_legend() -> None:
    st.html(
        '<div class="rs-legend-row">'
        '<span class="rs-badge rs-badge-low">Low &lt; 1%</span>'
        '<span class="rs-badge rs-badge-medium">Medium 1% – &lt; 3%</span>'
        '<span class="rs-badge rs-badge-high">High &ge; 3%</span>'
        "</div>"
    )


def style_plotly_figure(
    fig: go.Figure,
    height: int = 320,
    xaxis_title: Optional[str] = None,
    yaxis_title: Optional[str] = None,
) -> go.Figure:
    """Apply minimal, crisp dark styling to Plotly charts."""
    fig.update_layout(
        template="plotly_dark",
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif", color="#A1A1AA", size=12),
        margin=dict(l=16, r=16, t=34, b=22),
        legend=dict(
            bgcolor="rgba(0,0,0,0)",
            font=dict(color="#A1A1AA", size=11),
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
        ),
        hoverlabel=dict(
            bgcolor="#11131A",
            bordercolor="rgba(255,255,255,0.18)",
            font=dict(color="#F4F4F5", size=12),
        ),
    )
    fig.update_xaxes(
        title_text=xaxis_title,
        showgrid=False,
        zeroline=False,
        tickfont=dict(color="#71717A", size=11),
        title_font=dict(color="#A1A1AA", size=11),
    )
    fig.update_yaxes(
        title_text=yaxis_title,
        gridcolor="rgba(255, 255, 255, 0.06)",
        zerolinecolor="rgba(255, 255, 255, 0.08)",
        tickfont=dict(color="#71717A", size=11),
        title_font=dict(color="#A1A1AA", size=11),
    )
    return fig


def format_confidence(value: Optional[Any]) -> str:
    if value is None or (isinstance(value, float) and value != value):
        return "N/A"
    return f"{float(value):.1f}%"
