"""Prototype severity estimation using 2D bounding-box area coverage."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, Literal, Tuple

SeverityLevel = Literal["Low", "Medium", "High"]

LOW_THRESHOLD_PCT = 1.0
MEDIUM_THRESHOLD_PCT = 3.0

SEVERITY_METHOD_NOTE = (
    "Prototype estimate: severity is derived from 2D bounding-box area as a percentage "
    "of the image frame (Low < 1%, Medium 1% to < 3%, High >= 3%). It does not measure "
    "physical pothole depth, real-world width, or structural pavement failure."
)

SEVERITY_COLORS_HEX: Dict[str, str] = {
    "Low": "#22D3EE",
    "Medium": "#F59E0B",
    "High": "#EF4444",
}

# BGR colors used by OpenCV when drawing boxes and label accents.
SEVERITY_COLORS_BGR: Dict[str, Tuple[int, int, int]] = {
    "Low": (238, 211, 34),
    "Medium": (11, 158, 245),
    "High": (68, 68, 239),
}


@dataclass(frozen=True)
class SeverityAssessment:
    area_px: float
    image_area_px: int
    area_pct: float
    level: SeverityLevel
    color_hex: str


def classify_area_percentage(area_pct: float) -> SeverityLevel:
    """Map bounding-box frame coverage (%) to a provisional severity tier."""
    if area_pct < 0:
        raise ValueError(f"area_pct cannot be negative (got {area_pct})")
    if area_pct < LOW_THRESHOLD_PCT:
        return "Low"
    if area_pct < MEDIUM_THRESHOLD_PCT:
        return "Medium"
    return "High"


def assess_bbox_severity(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    image_width: int,
    image_height: int,
) -> SeverityAssessment:
    """Clamp coordinates to image bounds and score severity from pixel area share."""
    if image_width <= 0 or image_height <= 0:
        raise ValueError(f"Invalid image dimensions: {image_width}x{image_height}")

    # YOLO can occasionally emit sub-pixel coordinates slightly outside frame edges.
    cx1 = max(0.0, min(float(x1), float(image_width)))
    cy1 = max(0.0, min(float(y1), float(image_height)))
    cx2 = max(0.0, min(float(x2), float(image_width)))
    cy2 = max(0.0, min(float(y2), float(image_height)))

    area_px = max(0.0, cx2 - cx1) * max(0.0, cy2 - cy1)
    image_area_px = int(image_width * image_height)
    area_pct = (area_px / float(image_area_px)) * 100.0
    level = classify_area_percentage(area_pct)

    return SeverityAssessment(
        area_px=round(area_px, 2),
        image_area_px=image_area_px,
        area_pct=round(area_pct, 4),
        level=level,
        color_hex=SEVERITY_COLORS_HEX[level],
    )


def summarize_severities(levels: Iterable[str]) -> Dict[str, int]:
    """Tally Low, Medium, and High detections in a fixed-key dictionary."""
    counts = {"Low": 0, "Medium": 0, "High": 0}
    for level in levels:
        if level in counts:
            counts[level] += 1
    return counts
