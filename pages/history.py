"""Detection history log and per-session inspector backed by SQLite."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from utils.database import (
    clear_history,
    delete_session,
    get_all_sessions,
    get_session_detections,
)
from utils.model_loader import ModelLoadStatus
from utils.ui import render_card_header, render_empty_state, render_page_header


def render_history_page(model_status: ModelLoadStatus) -> None:
    render_page_header(
        eyebrow="Audit Log",
        title="Detection Session History",
        subtitle=(
            "Review stored inspection metadata and per-box results in local SQLite. "
            "Uploaded images are not retained on disk."
        ),
        model_status=model_status,
    )

    sessions_df = get_all_sessions()
    if sessions_df.empty:
        with st.container(border=True):
            render_empty_state(
                "Detection History Is Empty",
                "No sessions have been recorded yet. Run an inspection on the Pothole Detection page to start logging.",
            )
        return

    with st.container(border=True):
        render_card_header(
            "Session Log",
            "Filter saved runs by filename or minimum pothole count, or export the full log.",
        )
        f1, f2, f3 = st.columns([1.8, 1, 1], gap="medium")
        with f1:
            search_query = st.text_input(
                "Filter by filename",
                placeholder="Search image filename...",
            ).strip()
        with f2:
            min_potholes = st.number_input(
                "Minimum potholes",
                min_value=0,
                max_value=500,
                value=0,
                step=1,
            )

        filtered = sessions_df.copy()
        if search_query:
            filtered = filtered[
                filtered["filename"].str.contains(search_query, case=False, na=False)
            ]
        if min_potholes > 0:
            filtered = filtered[filtered["total_potholes"] >= int(min_potholes)]

        export_df = filtered.rename(
            columns={
                "id": "Session ID",
                "filename": "Image Filename",
                "detected_at": "Detected At",
                "image_width": "Width (px)",
                "image_height": "Height (px)",
                "confidence_threshold": "Conf Threshold",
                "imgsz": "Image Size (px)",
                "inference_time_ms": "Inference Time (ms)",
                "total_potholes": "Potholes Detected",
                "avg_confidence": "Avg Confidence (%)",
                "low_count": "Low Severity",
                "medium_count": "Medium Severity",
                "high_count": "High Severity",
            }
        )

        with f3:
            st.markdown("<div style='height: 1.72rem;'></div>", unsafe_allow_html=True)
            st.download_button(
                label="Export History CSV",
                data=export_df.to_csv(index=False).encode("utf-8"),
                file_name="pothole_detection_history.csv",
                mime="text/csv",
                disabled=export_df.empty,
                width="stretch",
            )

        if filtered.empty:
            render_empty_state(
                "No Matching Sessions",
                "Adjust the filename filter or minimum pothole threshold to view records.",
            )
            return

        display_df = export_df[
            [
                "Session ID",
                "Image Filename",
                "Detected At",
                "Potholes Detected",
                "Avg Confidence (%)",
                "Low Severity",
                "Medium Severity",
                "High Severity",
                "Conf Threshold",
                "Image Size (px)",
            ]
        ].copy()
        display_df["Avg Confidence (%)"] = display_df["Avg Confidence (%)"].apply(
            lambda v: "N/A" if pd.isna(v) else f"{float(v):.2f}%"
        )
        st.dataframe(display_df, width="stretch", hide_index=True)

    st.markdown("<div style='height: 0.4rem;'></div>", unsafe_allow_html=True)

    inspect_col, manage_col = st.columns([1.8, 1], gap="medium")
    session_labels = {
        int(row["id"]): (
            f"Session #{int(row['id'])} — {row['filename']} "
            f"({row['detected_at']}, {int(row['total_potholes'])} pothole(s))"
        )
        for _, row in filtered.iterrows()
    }

    with inspect_col:
        with st.container(border=True):
            render_card_header(
                "Session Bounding-Box Inspector",
                "Select a stored session to inspect each detected pothole.",
            )
            selected_id = st.selectbox(
                "Select session",
                options=list(session_labels.keys()),
                format_func=lambda sid: session_labels[sid],
                label_visibility="collapsed",
            )
            det_df = get_session_detections(selected_id)
            if det_df.empty:
                st.info("Zero potholes were detected during this session.")
            else:
                det_display = det_df.rename(
                    columns={
                        "detection_index": "Detection #",
                        "class_name": "Class",
                        "confidence": "Confidence (%)",
                        "severity": "Severity",
                        "area_pct": "BBox Area (%)",
                        "x1": "X1",
                        "y1": "Y1",
                        "x2": "X2",
                        "y2": "Y2",
                    }
                )
                st.dataframe(
                    det_display,
                    width="stretch",
                    hide_index=True,
                    column_config={
                        "Confidence (%)": st.column_config.NumberColumn(format="%.2f%%"),
                        "BBox Area (%)": st.column_config.NumberColumn(format="%.2f%%"),
                    },
                )

    with manage_col:
        with st.container(border=True):
            render_card_header(
                "Manage Records",
                "Delete the selected session or reset all local history.",
            )
            if st.button("Delete Selected Session", type="secondary", width="stretch"):
                if delete_session(selected_id):
                    st.success(f"Deleted session #{selected_id}.")
                    st.rerun()

            st.markdown("<div style='height: 0.5rem;'></div>", unsafe_allow_html=True)
            confirm_clear = st.checkbox("Confirm clearing all stored history")
            if st.button(
                "Clear All History",
                type="secondary",
                disabled=not confirm_clear,
                width="stretch",
            ):
                removed = clear_history()
                st.session_state.pop("last_detection_payload", None)
                st.session_state["recent_session_images"] = []
                st.success(f"Cleared {removed} session(s) from SQLite.")
                st.rerun()
