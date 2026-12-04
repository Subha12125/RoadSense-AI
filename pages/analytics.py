"""Interactive Plotly analytics built exclusively from stored SQLite data."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from utils.database import get_all_detections, get_all_sessions, get_kpi_metrics
from utils.model_loader import ModelLoadStatus
from utils.severity import SEVERITY_COLORS_HEX, SEVERITY_METHOD_NOTE
from utils.ui import (
    format_confidence,
    render_card_header,
    render_empty_state,
    render_kpi_card,
    render_page_header,
    render_severity_notice,
    style_plotly_figure,
)


def _render_potholes_over_time(chrono_sessions: pd.DataFrame) -> None:
    with st.container(border=True):
        render_card_header(
            "Potholes detected over time",
            "Per-session detection counts ordered chronologically.",
        )
        max_val = max(1, int(chrono_sessions["total_potholes"].max()))
        fig = go.Figure(
            data=[
                go.Scatter(
                    x=chrono_sessions["detected_dt"],
                    y=chrono_sessions["total_potholes"],
                    mode="lines+markers",
                    line=dict(color="#3B82F6", width=2.2),
                    marker=dict(size=7, color="#60A5FA", line=dict(color="#090B10", width=1.5)),
                    customdata=chrono_sessions[["filename", "detected_at", "id"]],
                    hovertemplate=(
                        "<b>%{customdata[0]}</b> (Session #%{customdata[2]})<br>"
                        "Timestamp: %{customdata[1]}<br>"
                        "Potholes: %{y}<extra></extra>"
                    ),
                )
            ]
        )
        style_plotly_figure(fig, height=310, xaxis_title=None, yaxis_title="Potholes")
        fig.update_yaxes(range=[0, max_val * 1.2])
        fig.update_layout(showlegend=False)
        st.plotly_chart(fig, width="stretch")


def _render_severity_breakdown(kpis: dict) -> None:
    with st.container(border=True):
        render_card_header(
            "Severity breakdown",
            "Low, Medium, and High counts from 2D frame coverage.",
        )
        sev_df = pd.DataFrame(
            {
                "Severity": ["Low", "Medium", "High"],
                "Count": [kpis["low_severity"], kpis["medium_severity"], kpis["high_severity"]],
            }
        )
        if sev_df["Count"].sum() == 0:
            render_empty_state(
                "No severity records yet",
                "Processed images so far contain zero detections above threshold.",
            )
            return

        max_count = max(1, int(sev_df["Count"].max()))
        fig = px.bar(
            sev_df,
            x="Severity",
            y="Count",
            text="Count",
            color="Severity",
            color_discrete_map=SEVERITY_COLORS_HEX,
        )
        fig.update_traces(
            width=0.45,
            textposition="outside",
            marker_line_width=0,
            textfont=dict(color="#A1A1AA", size=11),
            hovertemplate="<b>%{x}</b><br>Detections: %{y}<extra></extra>",
        )
        style_plotly_figure(fig, height=310, xaxis_title=None, yaxis_title="Detections")
        fig.update_yaxes(range=[0, max_count * 1.22])
        fig.update_layout(showlegend=False)
        st.plotly_chart(fig, width="stretch")


def _render_confidence_histogram(detections_df: pd.DataFrame) -> None:
    with st.container(border=True):
        render_card_header(
            "Confidence distribution",
            "Histogram of YOLOv8 confidence scores across detections.",
        )
        if detections_df.empty:
            render_empty_state(
                "No individual detections",
                "Confidence distribution appears once at least one pothole is detected.",
            )
            return

        fig = px.histogram(
            detections_df,
            x="confidence",
            nbins=15,
            color="severity",
            color_discrete_map=SEVERITY_COLORS_HEX,
            barmode="stack",
            labels={"confidence": "Confidence (%)", "severity": "Severity"},
        )
        fig.update_xaxes(range=[0, 100])
        style_plotly_figure(fig, height=310, xaxis_title="Confidence (%)", yaxis_title="Detections")
        st.plotly_chart(fig, width="stretch")


def _render_cumulative_images(chrono_sessions: pd.DataFrame) -> None:
    with st.container(border=True):
        render_card_header(
            "Total processed images",
            "Cumulative processed image volume across sessions.",
        )
        max_img = max(1, int(chrono_sessions["cumulative_images"].max()))
        fig = go.Figure(
            data=[
                go.Scatter(
                    x=chrono_sessions["detected_dt"],
                    y=chrono_sessions["cumulative_images"],
                    mode="lines+markers",
                    fill="tozeroy",
                    fillcolor="rgba(59, 130, 246, 0.12)",
                    line=dict(color="#3B82F6", width=2.2),
                    marker=dict(size=7, color="#60A5FA", line=dict(color="#090B10", width=1.5)),
                    customdata=chrono_sessions[["filename", "detected_at"]],
                    hovertemplate=(
                        "<b>%{customdata[0]}</b><br>"
                        "Timestamp: %{customdata[1]}<br>"
                        "Cumulative images: %{y}<extra></extra>"
                    ),
                )
            ]
        )
        style_plotly_figure(fig, height=310, xaxis_title=None, yaxis_title="Images")
        fig.update_yaxes(range=[0, max_img * 1.2])
        fig.update_layout(showlegend=False)
        st.plotly_chart(fig, width="stretch")


def render_analytics_page(model_status: ModelLoadStatus) -> None:
    render_page_header(
        eyebrow="Analytics",
        title="Analytics",
        subtitle="Trends and distributions computed directly from stored SQLite detection logs.",
        model_status=model_status,
    )

    sessions_df = get_all_sessions()
    if sessions_df.empty:
        with st.container(border=True):
            render_empty_state(
                "No analytics data available",
                "Process at least one road image on the Pothole Detection page to unlock charts.",
            )
        return

    kpis = get_kpi_metrics()
    detections_df = get_all_detections()

    avg_density = kpis["total_potholes"] / kpis["total_images"] if kpis["total_images"] else 0.0
    cols = st.columns(4, gap="medium")
    summary_cards = [
        ("Processed images", f"{kpis['total_images']:,}", "Logged sessions"),
        ("Cumulative potholes", f"{kpis['total_potholes']:,}", "Verified detections"),
        ("Mean confidence", format_confidence(kpis["avg_confidence"]), "Across bounding boxes"),
        ("Avg potholes / image", f"{avg_density:.2f}", "Session density"),
    ]
    for col, (label, val, caption) in zip(cols, summary_cards):
        with col:
            render_kpi_card(label, val, caption)

    st.markdown("<div style='height: 0.9rem;'></div>", unsafe_allow_html=True)

    chrono = sessions_df.copy()
    chrono["detected_dt"] = pd.to_datetime(chrono["detected_at"])
    chrono = chrono.sort_values(by=["detected_dt", "id"], ascending=True).reset_index(drop=True)
    chrono["cumulative_images"] = range(1, len(chrono) + 1)

    r1_left, r1_right = st.columns(2, gap="medium")
    with r1_left:
        _render_potholes_over_time(chrono)
    with r1_right:
        _render_severity_breakdown(kpis)

    r2_left, r2_right = st.columns(2, gap="medium")
    with r2_left:
        _render_confidence_histogram(detections_df)
    with r2_right:
        _render_cumulative_images(chrono)

    render_severity_notice(SEVERITY_METHOD_NOTE)
