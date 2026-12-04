# RoadSense AI — Pothole Detection & Road Damage Assessment Dashboard

An AI-powered road surface inspection dashboard built with **Python**, **Streamlit**, **Ultralytics YOLOv8**, **OpenCV**, **Pandas**, **Plotly**, and **SQLite**.

## Features

- **Custom YOLOv8 Nano Integration**: Loads `models/pothole_best.pt` via `ultralytics.YOLO` with Streamlit resource caching and configurable model path. Gracefully warns if the weights file is missing without falling back to COCO weights.
- **Interactive Detection Workspace**: Upload `JPG`, `JPEG`, `PNG`, `WEBP`, or `BMP` road images, tune confidence threshold (`0.25` default) and inference image size (`640` default), inspect side-by-side original and OpenCV-annotated outputs, and export annotated PNGs and CSV reports.
- **Prototype Severity Assessment**: Separate area-based severity classifier (`utils/severity.py`) computing bounding-box area as a percentage of total image area:
  - **Low**: `< 1%`
  - **Medium**: `1% to < 3%`
  - **High**: `>= 3%`
  > *Note: This is a prototype 2D image-area estimate and does not measure physical pothole depth, true width, or engineering-grade road damage.*
- **Local SQLite History**: Logs session metadata (`filename`, `detected_at`, `total_potholes`, `avg_confidence`, severity distribution) and per-detection bounding boxes in `data/pothole_history.db` without permanently storing uploaded images on disk.
- **Real-Data Dashboard & Analytics**: Live KPI cards and interactive Plotly charts computed directly from recorded SQLite sessions.

## Project Structure

```text
Pothole_Detection System/
├── app.py
├── requirements.txt
├── README.md
├── .streamlit/
│   └── config.toml
├── models/
│   └── pothole_best.pt
├── pages/
│   ├── __init__.py
│   ├── dashboard.py
│   ├── detection.py
│   ├── history.py
│   ├── analytics.py
│   └── about.py
├── utils/
│   ├── __init__.py
│   ├── model_loader.py
│   ├── detection.py
│   ├── severity.py
│   ├── database.py
│   ├── image_processing.py
│   └── ui.py
├── assets/
│   └── logo.png
├── data/
└── outputs/
```

## Setup & Execution (Windows)

```powershell
# 1. Activate virtual environment (or create one with Python 3.11+)
.\.venv\Scripts\Activate.ps1

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the Streamlit dashboard
streamlit run app.py
```

Set `POTHOLE_MODEL_PATH` or edit the weights path on the **About Project** page to point to a custom `.pt` model if stored elsewhere.

## Team Members

- Priyam Kr Mishra
- Subhabrata Paul
- Aryan Singh
- Priyangshu Saha
