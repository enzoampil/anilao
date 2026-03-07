# Anilao Reef Monitor - Development Guide

## Project Overview

Web application for analyzing underwater videos from the coral reefs of Anilao, Batangas (specifically Vivere Azure shoreline). Detects and classifies marine species, generates annotated videos, and estimates species populations.

## Architecture

```
anilao/
├── backend/
│   ├── app/
│   │   ├── main.py          # FastAPI application, routes, and endpoints
│   │   ├── config.py         # Configuration, species catalog (23 Anilao species)
│   │   ├── classifier.py     # CLIP zero-shot species classifier
│   │   ├── detector.py       # Two-stage detector: Megalodon YOLO + CLIP
│   │   ├── population.py     # Population estimation, diversity indices, reef health
│   │   └── video_processor.py # Video processing pipeline orchestrator
│   └── tests/
│       ├── test_api.py        # API endpoint tests
│       ├── test_detector.py   # Detector unit tests
│       └── test_population.py # Population estimator tests (diversity, trophic, conservation)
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

# Download the FathomNet Megalodon model (130MB, marine-trained YOLOv8x)
python -c "from huggingface_hub import hf_hub_download; hf_hub_download('FathomNet/megalodon', 'mbari-megalodon-yolov8x.pt', local_dir='data/models')"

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

1. **Two-stage detection pipeline**: Stage 1 uses FathomNet's Megalodon (YOLOv8x trained on ~900K marine annotations) to detect all marine organisms. Stage 2 uses CLIP (ViT-B-32) for zero-shot species classification against a catalog of 23 Anilao reef species with detailed visual descriptions. This avoids needing species-specific training data.

2. **Object tracking for population counting**: Uses YOLO's built-in ByteTrack to assign consistent IDs across frames. MaxN methodology (standard for BRUVS surveys) provides conservative abundance estimates.

3. **Ecological metrics**: Shannon-Wiener diversity (H'), Simpson's index (1-D), Pielou's evenness (J'), trophic group composition analysis, and IUCN conservation status alerting.

4. **Background processing**: Video processing runs in a background thread. The frontend polls for status updates.

5. **Frame sampling**: Processes every Nth frame (configurable via `FRAME_SAMPLE_RATE` in config.py, default: 5). At 30fps this gives 6 analyzed frames/second.

6. **Species catalog**: `config.py` contains 23 species entries with scientific names, families, trophic groups, trophic levels, IUCN status, and CLIP text descriptions. Species were selected based on Anilao reef survey literature.

## Detection Pipeline

```
Input Frame
    ↓
FathomNet Megalodon (YOLOv8x) → bounding boxes (single "object" class)
    ↓
Crop detections + padding
    ↓
CLIP (ViT-B-32) batch classification → match against species text descriptions
    ↓
Filter: background labels vs species labels
    ↓
Detection with: species, confidence, bbox, track_id, trophic_group, IUCN status
```

## Dependencies

- **FastAPI** + **Uvicorn**: Web framework and ASGI server
- **Ultralytics (YOLOv8)**: FathomNet Megalodon object detection
- **OpenCLIP**: Zero-shot species classification
- **OpenCV**: Video I/O and frame processing
- **PyTorch**: ML backend
- **Pandas**: Data export (CSV)

## Testing Notes

- Detector tests use Megalodon if available, falls back to yolov8n
- CLIP classifier is disabled in detector tests (`use_classifier=False`) for speed
- API tests use FastAPI's TestClient (no server needed)
- Video files are gitignored; tests use synthetic frames (numpy arrays)
- Population tests are pure unit tests covering diversity indices, trophic analysis, conservation alerts, and CSV export
- 33 tests total across 3 test files
