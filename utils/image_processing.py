"""Image decoding, OpenCV annotation rendering, and byte serialization."""

from __future__ import annotations

import io
from typing import Iterable, Tuple, Union

import cv2
import numpy as np
from PIL import Image, ImageOps

from utils.severity import SEVERITY_COLORS_BGR


def load_image_from_bytes(image_bytes: bytes) -> Image.Image:
    """Decode uploaded image bytes into an EXIF-corrected RGB PIL image."""
    with Image.open(io.BytesIO(image_bytes)) as img:
        oriented = ImageOps.exif_transpose(img)
        if oriented.mode != "RGB":
            oriented = oriented.convert("RGB")
        return oriented.copy()


def pil_to_bgr(image: Image.Image) -> np.ndarray:
    rgb = np.array(image.convert("RGB"), dtype=np.uint8)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def bgr_to_pil(image_bgr: np.ndarray) -> Image.Image:
    return Image.fromarray(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB))


def image_to_bytes(image: Union[Image.Image, np.ndarray], fmt: str = "PNG") -> bytes:
    """Encode an image or BGR array to PNG or JPEG bytes for downloads."""
    pil_img = bgr_to_pil(image) if isinstance(image, np.ndarray) else image.convert("RGB")
    buf = io.BytesIO()
    target_fmt = "JPEG" if fmt.upper() in ("JPG", "JPEG") else "PNG"
    save_kwargs = {"quality": 92} if target_fmt == "JPEG" else {}
    pil_img.save(buf, format=target_fmt, **save_kwargs)
    return buf.getvalue()


def create_thumbnail_bytes(
    image: Image.Image,
    max_size: Tuple[int, int] = (480, 320),
) -> bytes:
    """Generate an in-memory JPEG thumbnail for active-session previews."""
    thumb = image.convert("RGB").copy()
    thumb.thumbnail(max_size, Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    thumb.save(buf, format="JPEG", quality=82)
    return buf.getvalue()


def _draw_corner_brackets(
    canvas: np.ndarray,
    bounds: Tuple[int, int, int, int],
    color: Tuple[int, int, int],
    thickness: int,
) -> None:
    x1, y1, x2, y2 = bounds
    corner_len = max(8, min(22, (x2 - x1) // 4, (y2 - y1) // 4))
    if corner_len < 6:
        return

    accent_thick = thickness + 1
    for cx, cy, dx, dy in (
        (x1, y1, 1, 1),
        (x2, y1, -1, 1),
        (x1, y2, 1, -1),
        (x2, y2, -1, -1),
    ):
        cv2.line(canvas, (cx, cy), (cx + dx * corner_len, cy), color, accent_thick, cv2.LINE_AA)
        cv2.line(canvas, (cx, cy), (cx, cy + dy * corner_len), color, accent_thick, cv2.LINE_AA)


def _draw_label_pill(
    canvas: np.ndarray,
    text: str,
    anchor: Tuple[int, int],
    color: Tuple[int, int, int],
    font_scale: float,
    font_thickness: int,
) -> None:
    height, width = canvas.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    (text_w, text_h), baseline = cv2.getTextSize(text, font, font_scale, font_thickness)

    pad_x, pad_y = 8, 6
    pill_w = text_w + pad_x * 2
    pill_h = text_h + baseline + pad_y

    # Keep the label inside frame bounds; tuck inside the box if it hits the top edge.
    ax, ay = anchor
    pill_x1 = max(0, min(ax, width - pill_w))
    if ay - pill_h - 2 >= 0:
        pill_y2 = ay - 2
        pill_y1 = pill_y2 - pill_h
    else:
        pill_y1 = min(ay + 2, max(0, height - pill_h))
        pill_y2 = pill_y1 + pill_h

    pill_x2 = min(width - 1, pill_x1 + pill_w)
    pill_y2 = min(height - 1, pill_y2)

    overlay = canvas.copy()
    cv2.rectangle(overlay, (pill_x1, pill_y1), (pill_x2, pill_y2), (15, 23, 42), -1)
    cv2.addWeighted(overlay, 0.84, canvas, 0.16, 0, canvas)
    cv2.rectangle(canvas, (pill_x1, pill_y1), (min(width - 1, pill_x1 + 4), pill_y2), color, -1)

    text_org = (pill_x1 + pad_x + 2, pill_y2 - baseline - (pad_y // 2) + 1)
    cv2.putText(
        canvas,
        text,
        text_org,
        font,
        font_scale,
        (248, 250, 252),
        font_thickness,
        cv2.LINE_AA,
    )


def draw_detections_on_image(image: Image.Image, detections: Iterable[object]) -> Image.Image:
    """Render severity-colored bounding boxes and labels onto an image via OpenCV."""
    canvas = pil_to_bgr(image)
    height, width = canvas.shape[:2]

    # Scale stroke and label size proportionally to frame resolution.
    scale = max(0.5, min(1.15, min(width, height) / 720.0))
    thickness = max(2, int(round(2.5 * scale)))
    font_scale = max(0.45, 0.58 * scale)
    font_thickness = max(1, int(round(1.5 * scale)))

    for det in detections:
        x1 = int(round(max(0.0, min(float(det.x1), float(width - 1)))))
        y1 = int(round(max(0.0, min(float(det.y1), float(height - 1)))))
        x2 = int(round(max(0.0, min(float(det.x2), float(width - 1)))))
        y2 = int(round(max(0.0, min(float(det.y2), float(height - 1)))))

        color = SEVERITY_COLORS_BGR.get(det.severity, (238, 211, 34))
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, thickness, lineType=cv2.LINE_AA)
        _draw_corner_brackets(canvas, (x1, y1, x2, y2), color, thickness)

        label = f"#{det.detection_index} {det.class_name} {det.confidence_pct:.1f}% | {det.severity}"
        _draw_label_pill(canvas, label, (x1, y1), color, font_scale, font_thickness)

    return bgr_to_pil(canvas)
