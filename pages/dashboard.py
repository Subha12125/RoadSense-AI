"""Main overview dashboard backed by real SQLite detection metrics."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from utils.database import get_all_sessions, get_kpi_metrics
from utils.model_loader import ModelLoadStatus
from utils.severity import SEVERITY_COLORS_HEX
from utils.ui import (
    format_confidence,
    render_card_header,
    render_empty_state,
    render_kpi_card,
    render_page_header,
    style_plotly_figure,
)


def _render_kpi_row(kpis: dict) -> None:
    cols = st.columns(4, gap="medium")
    cards = [
        ("Images processed", f"{kpis['total_images']:,}", "Stored inspection sessions"),
        ("Potholes detected", f"{kpis['total_potholes']:,}", "Total bounding boxes"),
        ("Mean confidence", format_confidence(kpis["avg_confidence"]), "Across all detections"),
        ("High severity", f"{kpis['high_severity']:,}", "Area >= 3% of frame"),
    ]
    for col, (label, value, caption) in zip(cols, cards):
        with col:
            render_kpi_card(label, value, caption)


def _render_detection_chart(sessions_df: pd.DataFrame) -> None:
    with st.container(border=True):
        render_card_header(
            "Detection distribution",
            "Potholes detected across the 15 most recent sessions.",
        )
        recent = sessions_df.head(15).iloc[::-1].copy()
        recent["label"] = recent.apply(
            lambda r: f"#{int(r['id'])} {str(r['filename'])[:14]}", axis=1
        )
        max_count = max(1, int(recent["total_potholes"].max()))
        fig = px.bar(
            recent,
            x="label",
            y="total_potholes",
            text="total_potholes",
            color_discrete_sequence=["#3B82F6"],
            custom_data=["filename", "detected_at"],
        )
        fig.update_traces(
            width=0.52,
            textposition="outside",
            marker_line_width=0,
            textfont=dict(color="#A1A1AA", size=11),
            hovertemplate=(
                "<b>%{customdata[0]}</b><br>"
                "Time: %{customdata[1]}<br>"
                "Potholes: %{y}<extra></extra>"
            ),
        )
        style_plotly_figure(fig, height=300, xaxis_title=None, yaxis_title="Potholes")
        fig.update_yaxes(
            range=[0, max_count * 1.22],
            dtick=1 if max_count <= 10 else None,
        )
        st.plotly_chart(fig, width="stretch")


def _render_severity_chart(kpis: dict) -> None:
    with st.container(border=True):
        render_card_header(
            "Severity distribution",
            "Share of detections by 2D bounding-box area tier.",
        )
        counts = [kpis["low_severity"], kpis["medium_severity"], kpis["high_severity"]]
        if sum(counts) == 0:
            render_empty_state(
                "No potholes detected yet",
                "Processed images so far had zero detections above the confidence threshold.",
            )
            return

        labels = ["Low", "Medium", "High"]
        colors = [
            SEVERITY_COLORS_HEX["Low"],
            SEVERITY_COLORS_HEX["Medium"],
            SEVERITY_COLORS_HEX["High"],
        ]
        # Hide 0% text inside slices so labels never overlap around the ring.
        text_labels = [
            f"{val}" if val > 0 else "" for val in counts
        ]

        fig = go.Figure(
            data=[
                go.Pie(
                    labels=labels,
                    values=counts,
                    hole=0.62,
                    sort=False,
                    text=text_labels,
                    textinfo="percent",
                    textposition="inside",
                    insidetextorientation="horizontal",
                    marker=dict(colors=colors, line=dict(color="#11131A", width=2)),
                    hovertemplate="<b>%{label}</b><br>Detections: %{value}<br>Share: %{percent}<extra></extra>",
                )
            ]
        )
        style_plotly_figure(fig, height=300)
        fig.update_layout(
            margin=dict(l=12, r=12, t=36, b=12),
            showlegend=True,
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5),
        )
        st.plotly_chart(fig, width="stretch")


def _render_recent_activity(sessions_df: pd.DataFrame) -> None:
    with st.container(border=True):
        render_card_header(
            "Recent activity",
            "Latest inspection runs logged in local SQLite.",
        )
        table = sessions_df.head(8)[
            ["filename", "detected_at", "total_potholes", "avg_confidence", "low_count", "medium_count", "high_count"]
        ].copy()
        table.columns = ["Image", "Detected at", "Potholes", "Avg conf", "Low", "Medium", "High"]
        table["Avg conf"] = table["Avg conf"].apply(
            lambda v: "N/A" if pd.isna(v) else f"{float(v):.1f}%"
        )
        st.dataframe(table, width="stretch", hide_index=True)


def _render_session_gallery() -> None:
    with st.container(border=True):
        render_card_header(
            "Recent uploads",
            "Active-session previews (not stored permanently on disk).",
        )
        recent_images = st.session_state.get("recent_session_images", [])
        if not recent_images:
            render_empty_state(
                "No active-session uploads",
                "Inspect an image on the Pothole Detection page to preview annotated frames here.",
            )
            return

        latest = list(reversed(recent_images[-4:]))
        for start in range(0, len(latest), 2):
            cols = st.columns(2, gap="small")
            for idx, item in enumerate(latest[start : start + 2]):
                with cols[idx]:
                    st.image(
                        item["thumbnail_bytes"],
                        caption=f"{item['filename']} · {item['total_potholes']} pothole(s)",
                        width="stretch",
                    )


def render_dashboard_page(model_status: ModelLoadStatus) -> None:
    render_page_header(
        eyebrow="Overview",
        title="Dashboard",
        subtitle="Summary of processed road imagery, custom YOLOv8 detections, and prototype severity scores.",
        model_status=model_status,
    )

    kpis = get_kpi_metrics()
    sessions_df = get_all_sessions()

    _render_kpi_row(kpis)
    st.markdown("<div style='height: 0.9rem;'></div>", unsafe_allow_html=True)

    if sessions_df.empty:
        with st.container(border=True):
            render_empty_state(
                "No detection sessions yet",
                "Run your first inspection on the Pothole Detection page to populate metrics, charts, and history.",
            )
            _, center_col, _ = st.columns([2, 1.3, 2])
            with center_col:
                if st.button("Open Pothole Detection", type="primary", width="stretch"):
                    st.session_state["current_page"] = "Pothole Detection"
                    st.rerun()
        return

    chart_left, chart_right = st.columns([1.35, 1], gap="medium")
    with chart_left:
        _render_detection_chart(sessions_df)
    with chart_right:
        _render_severity_chart(kpis)

    st.markdown("<div style='height: 0.35rem;'></div>", unsafe_allow_html=True)

    bottom_left, bottom_right = st.columns([1.35, 1], gap="medium")
    with bottom_left:
        _render_recent_activity(sessions_df)
    with bottom_right:
        _render_session_gallery()
