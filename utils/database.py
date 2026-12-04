"""Local SQLite storage for detection sessions and per-box inspection records."""

from __future__ import annotations

import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterator, Optional

import pandas as pd

from utils.detection import DetectionOutput

DEFAULT_DB_PATH = "data/pothole_history.db"

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS detection_sessions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    filename TEXT NOT NULL,
    detected_at TEXT NOT NULL,
    image_width INTEGER NOT NULL,
    image_height INTEGER NOT NULL,
    confidence_threshold REAL NOT NULL,
    imgsz INTEGER NOT NULL,
    inference_time_ms REAL NOT NULL DEFAULT 0.0,
    total_potholes INTEGER NOT NULL,
    avg_confidence REAL,
    low_count INTEGER NOT NULL DEFAULT 0,
    medium_count INTEGER NOT NULL DEFAULT 0,
    high_count INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS detections (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id INTEGER NOT NULL,
    detection_index INTEGER NOT NULL,
    class_id INTEGER NOT NULL,
    class_name TEXT NOT NULL,
    confidence REAL NOT NULL,
    area_pct REAL NOT NULL,
    severity TEXT NOT NULL,
    x1 REAL NOT NULL,
    y1 REAL NOT NULL,
    x2 REAL NOT NULL,
    y2 REAL NOT NULL,
    FOREIGN KEY (session_id) REFERENCES detection_sessions(id) ON DELETE CASCADE
);
"""


def get_default_db_path() -> str:
    return os.environ.get("POTHOLE_DB_PATH", DEFAULT_DB_PATH)


def _resolve_db_path(db_path: Optional[str] = None) -> Path:
    candidate = Path(db_path or get_default_db_path()).expanduser()
    if not candidate.is_absolute():
        project_root = Path(__file__).resolve().parent.parent
        candidate = (project_root / candidate).resolve()
    candidate.parent.mkdir(parents=True, exist_ok=True)
    return candidate


@contextmanager
def _get_connection(db_path: Optional[str] = None) -> Iterator[sqlite3.Connection]:
    resolved = _resolve_db_path(db_path)
    conn = sqlite3.connect(str(resolved), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("PRAGMA foreign_keys = ON;")
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        # Explicit close avoids Windows file-lock errors when deleting temp DBs.
        conn.close()


def init_db(db_path: Optional[str] = None) -> None:
    with _get_connection(db_path) as conn:
        conn.executescript(_SCHEMA_SQL)


def save_detection_session(
    result: DetectionOutput,
    db_path: Optional[str] = None,
    detected_at: Optional[str] = None,
) -> int:
    """Save session metadata and child detections; frames are never saved to disk."""
    init_db(db_path)
    timestamp = detected_at or datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    with _get_connection(db_path) as conn:
        # Leave avg_confidence as NULL when 0 potholes are found so empty frames
        # do not skew the overall confidence average downward.
        cursor = conn.execute(
            """
            INSERT INTO detection_sessions (
                filename, detected_at, image_width, image_height,
                confidence_threshold, imgsz, inference_time_ms,
                total_potholes, avg_confidence,
                low_count, medium_count, high_count
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                result.filename,
                timestamp,
                result.image_width,
                result.image_height,
                result.confidence_threshold,
                result.imgsz,
                result.inference_time_ms,
                result.total_potholes,
                result.avg_confidence_pct,
                result.severity_counts.get("Low", 0),
                result.severity_counts.get("Medium", 0),
                result.severity_counts.get("High", 0),
            ),
        )
        session_id = int(cursor.lastrowid)

        if result.detections:
            conn.executemany(
                """
                INSERT INTO detections (
                    session_id, detection_index, class_id, class_name,
                    confidence, area_pct, severity, x1, y1, x2, y2
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        session_id,
                        d.detection_index,
                        d.class_id,
                        d.class_name,
                        d.confidence_pct,
                        d.area_pct,
                        d.severity,
                        d.x1,
                        d.y1,
                        d.x2,
                        d.y2,
                    )
                    for d in result.detections
                ],
            )
    return session_id


def get_kpi_metrics(db_path: Optional[str] = None) -> Dict[str, Any]:
    """Compute aggregate dashboard KPIs directly from stored SQLite records."""
    init_db(db_path)
    with _get_connection(db_path) as conn:
        session_row = conn.execute(
            """
            SELECT
                COUNT(*) AS total_images,
                COALESCE(SUM(total_potholes), 0) AS total_potholes,
                COALESCE(SUM(low_count), 0) AS low_count,
                COALESCE(SUM(medium_count), 0) AS medium_count,
                COALESCE(SUM(high_count), 0) AS high_count
            FROM detection_sessions
            """
        ).fetchone()

        conf_row = conn.execute(
            "SELECT AVG(confidence) AS avg_confidence FROM detections"
        ).fetchone()

    avg_conf = (
        round(float(conf_row["avg_confidence"]), 2)
        if conf_row and conf_row["avg_confidence"] is not None
        else None
    )

    return {
        "total_images": int(session_row["total_images"]),
        "total_potholes": int(session_row["total_potholes"]),
        "avg_confidence": avg_conf,
        "low_severity": int(session_row["low_count"]),
        "medium_severity": int(session_row["medium_count"]),
        "high_severity": int(session_row["high_count"]),
    }


def get_all_sessions(
    db_path: Optional[str] = None,
    limit: Optional[int] = None,
) -> pd.DataFrame:
    init_db(db_path)
    query = """
        SELECT
            id, filename, detected_at, image_width, image_height,
            confidence_threshold, imgsz, inference_time_ms,
            total_potholes, avg_confidence,
            low_count, medium_count, high_count
        FROM detection_sessions
        ORDER BY datetime(detected_at) DESC, id DESC
    """
    params: tuple[Any, ...] = ()
    if limit is not None and limit > 0:
        query += " LIMIT ?"
        params = (int(limit),)

    with _get_connection(db_path) as conn:
        return pd.read_sql_query(query, conn, params=params)


def get_session_detections(
    session_id: int,
    db_path: Optional[str] = None,
) -> pd.DataFrame:
    init_db(db_path)
    query = """
        SELECT
            detection_index, class_name, confidence, severity, area_pct,
            x1, y1, x2, y2
        FROM detections
        WHERE session_id = ?
        ORDER BY detection_index ASC
    """
    with _get_connection(db_path) as conn:
        return pd.read_sql_query(query, conn, params=(int(session_id),))


def get_all_detections(db_path: Optional[str] = None) -> pd.DataFrame:
    init_db(db_path)
    query = """
        SELECT
            d.id, d.session_id, s.filename, s.detected_at,
            d.detection_index, d.class_name, d.confidence, d.area_pct, d.severity
        FROM detections d
        INNER JOIN detection_sessions s ON s.id = d.session_id
        ORDER BY datetime(s.detected_at) ASC, d.id ASC
    """
    with _get_connection(db_path) as conn:
        return pd.read_sql_query(query, conn)


def delete_session(session_id: int, db_path: Optional[str] = None) -> bool:
    init_db(db_path)
    with _get_connection(db_path) as conn:
        cursor = conn.execute(
            "DELETE FROM detection_sessions WHERE id = ?", (int(session_id),)
        )
        return cursor.rowcount > 0


def clear_history(db_path: Optional[str] = None) -> int:
    init_db(db_path)
    with _get_connection(db_path) as conn:
        cursor = conn.execute("DELETE FROM detection_sessions")
        return int(cursor.rowcount)
