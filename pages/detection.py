"""Interactive pothole detection workspace with upload, inference, and export."""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import streamlit as st

from utils.database import save_detection_session
from utils.detection import detections_to_dataframe, run_pothole_detection
from utils.image_processing import (
    create_thumbnail_bytes,
    image_to_bytes,
    load_image_from_bytes,
)
from utils.model_loader import ModelLoadStatus
from utils.severity import SEVERITY_METHOD_NOTE
from utils.ui import (
    format_confidence,
    render_card_header,
    render_empty_state,
    render_kpi_card,
    render_page_header,
    render_severity_legend,
    render_severity_notice,
)

SUPPORTED_IMAGE_TYPES = ["jpg", "jpeg", "png", "webp", "bmp"]
IMAGE_SIZE_OPTIONS = [320, 416, 512, 640, 800, 1024]


def _render_controls_panel() -> Tuple[float, int]:
    with st.container(border=True):
        render_card_header(
            "Inference Parameters",
            "Tune YOLOv8 confidence filtering and input resolution.",
        )
        conf_threshold = st.slider(
            "Confidence Threshold",
            min_value=0.05,
            max_value=0.95,
            value=0.25,
            step=0.05,
            help="Minimum confidence required to keep a predicted bounding box.",
        )
        imgsz = st.selectbox(
            "Inference Image Size (px)",
            options=IMAGE_SIZE_OPTIONS,
            index=IMAGE_SIZE_OPTIONS.index(640),
            help="Square target dimension passed to YOLOv8 inference.",
        )

    with st.container(border=True):
        render_card_header(
            "Severity Classification",
            "2D bounding-box area share relative to the full image.",
        )
        render_severity_legend()
        render_severity_notice(SEVERITY_METHOD_NOTE)

    return conf_threshold, int(imgsz)


def _execute_and_store_detection(
    model_status: ModelLoadStatus,
    original_image,
    filename: str,
    conf_threshold: float,
    imgsz: int,
) -> None:
    with st.spinner("Running custom YOLOv8 inference..."):
        try:
            output = run_pothole_detection(
                model=model_status.model,
                image=original_image,
                filename=filename,
                conf_threshold=conf_threshold,
                imgsz=imgsz,
            )
            session_id = save_detection_session(output)
            annotated_bytes = image_to_bytes(output.annotated_image, fmt="PNG")
            thumb_bytes = create_thumbnail_bytes(output.annotated_image)

            st.session_state["last_detection_payload"] = {
                "session_id": session_id,
                "original_image": original_image,
                "output": output,
                "annotated_bytes": annotated_bytes,
            }

            recent_list = st.session_state.setdefault("recent_session_images", [])
            recent_list.append(
                {
                    "session_id": session_id,
                    "filename": filename,
                    "total_potholes": output.total_potholes,
                    "thumbnail_bytes": thumb_bytes,
                }
            )
            if len(recent_list) > 12:
                st.session_state["recent_session_images"] = recent_list[-12:]
        except Exception as exc:
            st.error(f"Detection failed: {exc}")


def _render_results_section(payload: dict) -> None:
    output = payload["output"]
    original_img = payload["original_image"]
    annotated_bytes = payload["annotated_bytes"]

    st.markdown("<div style='height: 0.75rem;'></div>", unsafe_allow_html=True)

    with st.container(border=True):
        render_card_header(
            f"Detection Results · Session #{payload['session_id']}",
            (
                f"File: {output.filename} · Threshold: {output.confidence_threshold:.2f} · "
                f"Input: {output.imgsz}px · Latency: {output.inference_time_ms:.1f} ms"
            ),
        )

        m1, m2, m3, m4 = st.columns(4, gap="medium")
        with m1:
            render_kpi_card(
                "Potholes Detected",
                str(output.total_potholes),
                f"Low {output.severity_counts['Low']} · Med {output.severity_counts['Medium']} · High {output.severity_counts['High']}",
                "#38BDF8",
            )
        with m2:
            render_kpi_card(
                "Average Confidence",
                format_confidence(output.avg_confidence_pct),
                "Across detected boxes",
                "#22D3EE",
            )
        with m3:
            render_kpi_card(
                "High Severity Boxes",
                str(output.severity_counts["High"]),
                "Area >= 3% of frame",
                "#EF4444",
            )
        with m4:
            render_kpi_card(
                "Inference Time",
                f"{output.inference_time_ms:.0f} ms",
                f"{output.image_width} × {output.image_height} px",
                "#0EA5E9",
            )

        st.markdown("<div style='height: 1rem;'></div>", unsafe_allow_html=True)

        img_left, img_right = st.columns(2, gap="medium")
        with img_left:
            st.caption("Original image")
            st.image(original_img, width="stretch")
        with img_right:
            st.caption("Annotated output")
            st.image(output.annotated_image, width="stretch")

        stem = Path(output.filename).stem
        results_df = detections_to_dataframe(output.detections)

        dl_left, dl_mid, _ = st.columns([1.2, 1.2, 2], gap="medium")
        with dl_left:
            st.download_button(
                label="Download Annotated Image (PNG)",
                data=annotated_bytes,
                file_name=f"{stem}_annotated.png",
                mime="image/png",
                width="stretch",
            )
        with dl_mid:
            st.download_button(
                label="Export Results (CSV)",
                data=results_df.to_csv(index=False).encode("utf-8"),
                file_name=f"{stem}_detections.csv",
                mime="text/csv",
                disabled=results_df.empty,
                width="stretch",
            )

        st.markdown("<div style='height: 0.75rem;'></div>", unsafe_allow_html=True)
        if results_df.empty:
            render_empty_state(
                "Zero Potholes Detected",
                (
                    f"No boxes exceeded the {output.confidence_threshold:.2f} confidence threshold. "
                    "The session has been logged to SQLite; try lowering the threshold if needed."
                ),
            )
        else:
            st.caption("Detection breakdown")
            st.dataframe(
                results_df,
                width="stretch",
                hide_index=True,
                column_config={
                    "Confidence (%)": st.column_config.NumberColumn(format="%.2f%%"),
                    "BBox Area (%)": st.column_config.NumberColumn(format="%.2f%%"),
                },
            )


def render_detection_page(model_status: ModelLoadStatus) -> None:
    render_page_header(
        eyebrow="Inference Workspace",
        title="Pothole Detection & Severity Assessment",
        subtitle=(
            "Upload road imagery, run custom YOLOv8 Nano inference, inspect bounding-box "
            "severity estimates, and export annotated images or CSV logs."
        ),
        model_status=model_status,
    )

    if not model_status.loaded:
        st.warning(
            f"**Custom YOLO Model Not Loaded** — {model_status.error_message}\n\n"
            "Inference is disabled until a valid custom model file is configured on the About Project page."
        )

    ctrl_col, upload_col = st.columns([1, 1.75], gap="large")
    with ctrl_col:
        conf_threshold, imgsz = _render_controls_panel()

    with upload_col:
        with st.container(border=True):
            render_card_header(
                "Upload Road Surface Image",
                "Supported formats: JPG, JPEG, PNG, WEBP, BMP. Processed in memory without permanent disk storage.",
            )
            uploaded_file = st.file_uploader(
                "Choose a road image",
                type=SUPPORTED_IMAGE_TYPES,
                label_visibility="collapsed",
            )

            if uploaded_file is not None:
                raw_bytes = uploaded_file.getvalue()
                try:
                    original_image = load_image_from_bytes(raw_bytes)
                except Exception as exc:
                    st.error(f"Could not decode '{uploaded_file.name}': {exc}")
                    return

                img_w, img_h = original_image.size
                st.caption(
                    f"Ready: **{uploaded_file.name}** · {img_w} × {img_h} px · {len(raw_bytes) / 1024:.1f} KB"
                )
                st.image(original_image, caption="Uploaded Preview", width="stretch")

                if st.button(
                    "Detect Potholes",
                    type="primary",
                    disabled=not model_status.loaded,
                    width="stretch",
                ):
                    _execute_and_store_detection(
                        model_status=model_status,
                        original_image=original_image,
                        filename=uploaded_file.name,
                        conf_threshold=conf_threshold,
                        imgsz=imgsz,
                    )
            else:
                render_empty_state(
                    "Awaiting Image Upload",
                    "Drop or browse a road image above to preview it and run pothole detection.",
                )

    payload = st.session_state.get("last_detection_payload")
    if payload is not None:
        _render_results_section(payload)
