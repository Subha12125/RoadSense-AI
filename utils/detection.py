"""YOLOv8 pothole detection runner and tabular result formatting."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import pandas as pd
from PIL import Image

from utils.image_processing import draw_detections_on_image, pil_to_bgr
from utils.severity import assess_bbox_severity, summarize_severities


@dataclass(frozen=True)
class DetectionItem:
    detection_index: int
    class_id: int
    class_name: str
    confidence: float
    confidence_pct: float
    x1: float
    y1: float
    x2: float
    y2: float
    width_px: float
    height_px: float
    area_px: float
    area_pct: float
    severity: str


@dataclass
class DetectionOutput:
    filename: str
    image_width: int
    image_height: int
    confidence_threshold: float
    imgsz: int
    inference_time_ms: float
    detections: List[DetectionItem]
    total_potholes: int
    avg_confidence_pct: Optional[float]
    severity_counts: Dict[str, int]
    annotated_image: Image.Image


def _normalize_class_name(raw_name: str, class_id: int) -> str:
    if not raw_name:
        return "Pothole" if class_id == 0 else f"Class {class_id}"
    cleaned = raw_name.strip().replace("_", " ")
    return "Pothole" if cleaned.lower() == "pothole" else cleaned.title()


def _resolve_label(names_map: Any, class_id: int) -> str:
    if isinstance(names_map, dict):
        raw = names_map.get(class_id, "")
    elif isinstance(names_map, (list, tuple)) and class_id < len(names_map):
        raw = names_map[class_id]
    else:
        raw = ""
    return _normalize_class_name(str(raw), class_id)


def run_pothole_detection(
    model: Any,
    image: Image.Image,
    filename: str = "uploaded_image.jpg",
    conf_threshold: float = 0.25,
    imgsz: int = 640,
) -> DetectionOutput:
    """Run YOLOv8 inference on an image, score severities, and annotate the frame."""
    if model is None:
        raise ValueError("Cannot run detection because the YOLO model is not loaded.")

    rgb_image = image.convert("RGB")
    image_width, image_height = rgb_image.size

    start = time.perf_counter()
    results = model.predict(
        source=pil_to_bgr(rgb_image),
        conf=float(conf_threshold),
        imgsz=int(imgsz),
        verbose=False,
    )
    elapsed_ms = (time.perf_counter() - start) * 1000.0

    detections: List[DetectionItem] = []
    if results:
        result = results[0]
        boxes = getattr(result, "boxes", None)
        names_map = getattr(result, "names", None) or getattr(model, "names", None) or {}

        if boxes is not None and len(boxes) > 0:
            raw_boxes = zip(
                boxes.xyxy.cpu().tolist(),
                boxes.conf.cpu().tolist(),
                boxes.cls.cpu().tolist(),
            )
            # Present highest-confidence detections first so numbering matches priority.
            sorted_boxes = sorted(raw_boxes, key=lambda row: float(row[1]), reverse=True)

            for idx, (coords, conf, cls_val) in enumerate(sorted_boxes, start=1):
                x1, y1, x2, y2 = [float(v) for v in coords]
                class_id = int(cls_val)
                sev = assess_bbox_severity(x1, y1, x2, y2, image_width, image_height)
                conf_float = float(conf)

                detections.append(
                    DetectionItem(
                        detection_index=idx,
                        class_id=class_id,
                        class_name=_resolve_label(names_map, class_id),
                        confidence=round(conf_float, 4),
                        confidence_pct=round(conf_float * 100.0, 2),
                        x1=round(x1, 1),
                        y1=round(y1, 1),
                        x2=round(x2, 1),
                        y2=round(y2, 1),
                        width_px=round(max(0.0, x2 - x1), 1),
                        height_px=round(max(0.0, y2 - y1), 1),
                        area_px=sev.area_px,
                        area_pct=round(sev.area_pct, 2),
                        severity=sev.level,
                    )
                )

    total_potholes = len(detections)
    avg_conf_pct = (
        round(sum(d.confidence_pct for d in detections) / total_potholes, 2)
        if total_potholes > 0
        else None
    )

    return DetectionOutput(
        filename=filename,
        image_width=image_width,
        image_height=image_height,
        confidence_threshold=float(conf_threshold),
        imgsz=int(imgsz),
        inference_time_ms=round(elapsed_ms, 1),
        detections=detections,
        total_potholes=total_potholes,
        avg_confidence_pct=avg_conf_pct,
        severity_counts=summarize_severities(d.severity for d in detections),
        annotated_image=draw_detections_on_image(rgb_image, detections),
    )


def detections_to_dataframe(detections: List[DetectionItem]) -> pd.DataFrame:
    """Format detections into a clean DataFrame suitable for UI display and CSV export."""
    columns = [
        "Detection #",
        "Class",
        "Confidence (%)",
        "Severity",
        "BBox Area (%)",
        "X1",
        "Y1",
        "X2",
        "Y2",
        "Width (px)",
        "Height (px)",
    ]
    if not detections:
        return pd.DataFrame(columns=columns)

    rows = [
        {
            "Detection #": d.detection_index,
            "Class": d.class_name,
            "Confidence (%)": d.confidence_pct,
            "Severity": d.severity,
            "BBox Area (%)": d.area_pct,
            "X1": d.x1,
            "Y1": d.y1,
            "X2": d.x2,
            "Y2": d.y2,
            "Width (px)": d.width_px,
            "Height (px)": d.height_px,
        }
        for d in detections
    ]
    return pd.DataFrame(rows, columns=columns)
