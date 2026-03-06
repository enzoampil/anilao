# Anilao Reef Monitor - Development Guide

## Project Overview

Web application for analyzing underwater videos from the coral reefs of Anilao, Batangas (specifically Vivere Azure shoreline). Detects and classifies marine species, generates annotated videos, and estimates species populations.

## Architecture

```
anilao/
├── backend/
│   ├── app/
│   │   ├── main.py          # FastAPI application, routes, and endpoints
│   │   ├── config.py         # Configuration constants and paths
│   │   ├── detector.py       # YOLOv8-based marine species detector
│   │   ├── population.py     # Population estimation from detections
│   │   └── video_processor.py # Video processing pipeline orchestrator
│   └── tests/
│       ├── test_api.py        # API endpoint tests
│       ├── test_detector.py   # Detector unit tests
│       └── test_population.py # Population estimator tests
├── frontend/
│   ├── templates/index.html   # Main web page (Jinja2)
│   └── static/
│       ├── css/style.css      # Styles
│       └── js/app.js          # Frontend logic
├── data/
│   ├── uploads/               # Uploaded video files (gitignored)
│   ├── outputs/               # Processing results (gitignored)
│   └── models/                # YOLO model weights (gitignored)
├── run.py                     # Application entry point
├── requirements.txt           # Python dependencies
└── pyproject.toml             # Project config and tool settings
```

## Setup

```bash
# Create virtual environment
python3 -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Run the application
python run.py
# Visit http://localhost:8000
```

## Commands

- **Run app**: `python run.py` (starts on port 8000 with hot reload)
- **Run all tests**: `pytest`
- **Run specific test file**: `pytest backend/tests/test_population.py`
- **Run single test**: `pytest backend/tests/test_population.py::TestPopulationEstimator::test_empty_detections`
- **Lint**: `ruff check .`
- **Format**: `ruff format .`

## Key Design Decisions

1. **YOLOv8 with COCO pretrained weights**: Starting with `yolov8n.pt` (nano) for fast iteration. The COCO model doesn't have marine-specific classes, so `detector.py` maps COCO detections to marine species using heuristics. For production, fine-tune on FathomNet or Fish4Knowledge datasets.

2. **Object tracking for population counting**: Uses YOLO's built-in ByteTrack to assign consistent IDs across frames. This allows counting unique individuals rather than just total detections per frame.

3. **Background processing**: Video processing runs in a background thread to keep the API responsive. The frontend polls for status updates.

4. **Frame sampling**: Processes every Nth frame (configurable via `FRAME_SAMPLE_RATE` in config.py) to balance speed vs accuracy. Default: every 5th frame.

## Dependencies

- **FastAPI** + **Uvicorn**: Web framework and ASGI server
- **Ultralytics (YOLOv8)**: Object detection model
- **OpenCV**: Video I/O and frame processing
- **PyTorch**: ML backend for YOLO
- **Pandas**: Data export (CSV)

## Testing Notes

- Detector tests download the YOLO model on first run (~6MB for nano)
- API tests use FastAPI's TestClient (no server needed)
- Video files are gitignored; tests use synthetic frames (numpy arrays)
- Population tests are pure unit tests with no ML dependencies
