"""Custom YOLOv8 weight loading and Streamlit resource caching."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional

DEFAULT_MODEL_PATH = "models/pothole_best.pt"


@dataclass
class ModelLoadStatus:
    loaded: bool
    model_path: str
    resolved_path: str
    model: Optional[Any] = None
    error_message: Optional[str] = None
    file_size_mb: Optional[float] = None
    class_names: Optional[Dict[int, str]] = None
    device: Optional[str] = None


def get_default_model_path() -> str:
    return os.environ.get("POTHOLE_MODEL_PATH", DEFAULT_MODEL_PATH)


def resolve_model_path(model_path: str) -> Path:
    """Resolve user-supplied paths against CWD first, then the repository root."""
    candidate = Path(model_path).expanduser()
    if candidate.is_absolute():
        return candidate
    if candidate.exists():
        return candidate.resolve()
    project_root = Path(__file__).resolve().parent.parent
    return (project_root / candidate).resolve()


def _extract_class_names(model: Any) -> Dict[int, str]:
    raw_names = getattr(model, "names", None)
    if isinstance(raw_names, dict):
        return {int(idx): str(name) for idx, name in raw_names.items()}
    if isinstance(raw_names, (list, tuple)):
        return {idx: str(name) for idx, name in enumerate(raw_names)}
    return {0: "Pothole"}


def load_custom_yolo_model(model_path: Optional[str] = None) -> ModelLoadStatus:
    """Load the custom YOLOv8 checkpoint. Never falls back to pretrained COCO weights."""
    cleaned_path = (model_path or get_default_model_path()).strip()
    resolved = resolve_model_path(cleaned_path)

    if not resolved.exists() or not resolved.is_file():
        return ModelLoadStatus(
            loaded=False,
            model_path=cleaned_path,
            resolved_path=str(resolved),
            error_message=(
                f"Custom model file not found at '{cleaned_path}' "
                f"(resolved: '{resolved}'). Place 'pothole_best.pt' in models/ "
                "or update the model path in the sidebar."
            ),
        )

    try:
        import torch
        from ultralytics import YOLO

        model = YOLO(str(resolved))
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
        file_size_mb = round(resolved.stat().st_size / (1024 * 1024), 2)

        return ModelLoadStatus(
            loaded=True,
            model_path=cleaned_path,
            resolved_path=str(resolved),
            model=model,
            file_size_mb=file_size_mb,
            class_names=_extract_class_names(model),
            device=device,
        )
    except Exception as exc:
        return ModelLoadStatus(
            loaded=False,
            model_path=cleaned_path,
            resolved_path=str(resolved),
            error_message=f"Could not initialize custom YOLO weights '{resolved}': {exc}",
        )


def _load_cached_resource(path_str: str, file_mtime: float, file_exists: bool) -> ModelLoadStatus:
    # Lazy import keeps this module testable outside a live Streamlit runtime.
    import streamlit as st

    @st.cache_resource(show_spinner=False)
    def _loader(resolved_path: str, mtime: float, exists: bool) -> ModelLoadStatus:
        # Include mtime and existence in the key so swapped weights reload automatically.
        _ = (mtime, exists)
        return load_custom_yolo_model(resolved_path)

    return _loader(path_str, file_mtime, file_exists)


def get_cached_model_status(model_path: Optional[str] = None) -> ModelLoadStatus:
    """Return a cached ModelLoadStatus without reloading weights across reruns."""
    cleaned = (model_path or get_default_model_path()).strip()
    resolved = resolve_model_path(cleaned)
    exists = resolved.exists() and resolved.is_file()
    mtime = resolved.stat().st_mtime if exists else 0.0
    return _load_cached_resource(str(resolved), mtime, exists)
