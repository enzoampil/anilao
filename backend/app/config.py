"""Application configuration."""

from pathlib import Path

# Base paths
PROJECT_ROOT = Path(__file__).parent.parent.parent
DATA_DIR = PROJECT_ROOT / "data"
UPLOAD_DIR = DATA_DIR / "uploads"
OUTPUT_DIR = DATA_DIR / "outputs"
MODEL_DIR = DATA_DIR / "models"

# Ensure directories exist
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)

# Video processing settings
MAX_UPLOAD_SIZE_MB = 500
ALLOWED_VIDEO_EXTENSIONS = {".mov", ".mp4", ".avi", ".mkv", ".webm"}
FRAME_SAMPLE_RATE = 5  # Process every Nth frame (30fps / 5 = 6 frames/sec)

# Detection settings
CONFIDENCE_THRESHOLD = 0.25
IOU_THRESHOLD = 0.45

# YOLO model - using YOLOv8 pretrained on COCO as baseline
# COCO includes: person, fish (not specifically), but general object detection
# We map relevant COCO classes and add custom marine life mappings
YOLO_MODEL_NAME = "yolov8n.pt"  # Nano model for speed; upgrade to yolov8s/m for accuracy

# Marine species classification mapping
# COCO class IDs that are relevant or can be remapped for underwater context
# In practice, we'll use all detections and filter by underwater-relevant classes
MARINE_SPECIES_CATEGORIES = {
    "fish": {
        "description": "General fish species",
        "color": (0, 255, 0),  # Green
    },
    "coral": {
        "description": "Coral formations",
        "color": (255, 100, 50),  # Orange
    },
    "sea_urchin": {
        "description": "Sea urchins",
        "color": (128, 0, 128),  # Purple
    },
    "starfish": {
        "description": "Starfish / Sea stars",
        "color": (255, 255, 0),  # Yellow
    },
    "jellyfish": {
        "description": "Jellyfish",
        "color": (255, 192, 203),  # Pink
    },
    "turtle": {
        "description": "Sea turtles",
        "color": (0, 128, 128),  # Teal
    },
    "unknown_marine": {
        "description": "Unidentified marine organism",
        "color": (200, 200, 200),  # Gray
    },
}

# Population estimation settings
# Approximate field of view for typical underwater camera
ESTIMATED_FOV_AREA_SQ_METERS = 4.0  # ~2m x 2m visible area at typical diving distance
