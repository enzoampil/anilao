"""
Marine species detector using YOLOv8.

Uses a pretrained YOLOv8 model for initial object detection, then applies
heuristic-based classification to categorize detected objects as marine species.
For production use, this should be replaced with a model fine-tuned on
underwater/marine datasets (e.g., FathomNet, Fish4Knowledge).
"""

import logging
from dataclasses import dataclass, field

import cv2
import numpy as np
from ultralytics import YOLO

from .config import (
    CONFIDENCE_THRESHOLD,
    IOU_THRESHOLD,
    MARINE_SPECIES_CATEGORIES,
    MODEL_DIR,
    YOLO_MODEL_NAME,
)

logger = logging.getLogger(__name__)


@dataclass
class Detection:
    """A single detection in a frame."""

    species: str
    confidence: float
    bbox: tuple[int, int, int, int]  # x1, y1, x2, y2
    frame_number: int
    track_id: int | None = None

    @property
    def area(self) -> int:
        x1, y1, x2, y2 = self.bbox
        return (x2 - x1) * (y2 - y1)

    @property
    def center(self) -> tuple[int, int]:
        x1, y1, x2, y2 = self.bbox
        return ((x1 + x2) // 2, (y1 + y2) // 2)

    def to_dict(self) -> dict:
        return {
            "species": self.species,
            "confidence": round(self.confidence, 3),
            "bbox": list(self.bbox),
            "frame_number": self.frame_number,
            "track_id": self.track_id,
            "area_px": self.area,
            "center": list(self.center),
        }


@dataclass
class FrameResult:
    """Detection results for a single frame."""

    frame_number: int
    timestamp_sec: float
    detections: list[Detection] = field(default_factory=list)
    annotated_frame: np.ndarray | None = None


# COCO classes that map to marine species
# YOLOv8 pretrained on COCO has 80 classes
COCO_TO_MARINE = {
    # Direct mappings
    "bird": None,  # Exclude - above water
    "cat": None,
    "dog": None,
    "horse": None,
    "sheep": None,
    "cow": None,
    "elephant": None,
    "bear": None,
    "zebra": None,
    "giraffe": None,
    # Potential underwater detections (COCO doesn't have great marine coverage)
    # We'll rely on shape/color heuristics for underwater scenes
}

# Classes from COCO that could appear underwater or be misidentified marine life
POSSIBLE_MARINE_COCO_CLASSES = {
    "bird",  # Could detect fish shapes
    "kite",  # Could detect manta rays
    "frisbee",  # Could detect jellyfish
    "sports ball",  # Could detect pufferfish
    "bottle",  # Actual underwater debris
}


class MarineDetector:
    """Detects and classifies marine species in underwater video frames."""

    def __init__(self, model_path: str | None = None):
        """Initialize the detector with a YOLO model.

        Args:
            model_path: Path to YOLO model weights. If None, downloads default.
        """
        if model_path is None:
            model_path = str(MODEL_DIR / YOLO_MODEL_NAME)

        logger.info(f"Loading YOLO model: {model_path}")
        self.model = YOLO(model_path)
        self.class_names = self.model.names
        logger.info(f"Model loaded with {len(self.class_names)} classes")

    def detect_frame(
        self,
        frame: np.ndarray,
        frame_number: int,
        confidence_threshold: float = CONFIDENCE_THRESHOLD,
    ) -> FrameResult:
        """Run detection on a single frame.

        Args:
            frame: BGR image as numpy array.
            frame_number: Frame index in the video.
            confidence_threshold: Minimum confidence for detections.

        Returns:
            FrameResult with detections and annotated frame.
        """
        # Run YOLO inference
        results = self.model(
            frame,
            conf=confidence_threshold,
            iou=IOU_THRESHOLD,
            verbose=False,
        )

        detections = []
        result = results[0]

        if result.boxes is not None and len(result.boxes) > 0:
            for box in result.boxes:
                cls_id = int(box.cls[0])
                conf = float(box.conf[0])
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                coco_class = self.class_names[cls_id]

                # Map COCO detection to marine species
                species = self._classify_marine_species(
                    coco_class, frame, (x1, y1, x2, y2)
                )

                if species is not None:
                    detection = Detection(
                        species=species,
                        confidence=conf,
                        bbox=(x1, y1, x2, y2),
                        frame_number=frame_number,
                    )
                    detections.append(detection)

        # Create annotated frame
        annotated = self._annotate_frame(frame.copy(), detections)

        frame_result = FrameResult(
            frame_number=frame_number,
            timestamp_sec=0.0,  # Set by caller
            detections=detections,
            annotated_frame=annotated,
        )

        return frame_result

    def detect_frame_with_tracking(
        self,
        frame: np.ndarray,
        frame_number: int,
        confidence_threshold: float = CONFIDENCE_THRESHOLD,
    ) -> FrameResult:
        """Run detection with object tracking on a single frame.

        Uses YOLO's built-in tracker to assign consistent IDs across frames.

        Args:
            frame: BGR image as numpy array.
            frame_number: Frame index in the video.
            confidence_threshold: Minimum confidence for detections.

        Returns:
            FrameResult with detections (including track IDs) and annotated frame.
        """
        # Run YOLO tracking
        results = self.model.track(
            frame,
            conf=confidence_threshold,
            iou=IOU_THRESHOLD,
            persist=True,
            verbose=False,
        )

        detections = []
        result = results[0]

        if result.boxes is not None and len(result.boxes) > 0:
            for box in result.boxes:
                cls_id = int(box.cls[0])
                conf = float(box.conf[0])
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                coco_class = self.class_names[cls_id]

                # Get track ID if available
                track_id = None
                if box.id is not None:
                    track_id = int(box.id[0])

                # Map to marine species
                species = self._classify_marine_species(
                    coco_class, frame, (x1, y1, x2, y2)
                )

                if species is not None:
                    detection = Detection(
                        species=species,
                        confidence=conf,
                        bbox=(x1, y1, x2, y2),
                        frame_number=frame_number,
                        track_id=track_id,
                    )
                    detections.append(detection)

        # Create annotated frame
        annotated = self._annotate_frame(frame.copy(), detections)

        return FrameResult(
            frame_number=frame_number,
            timestamp_sec=0.0,
            detections=detections,
            annotated_frame=annotated,
        )

    def _classify_marine_species(
        self,
        coco_class: str,
        frame: np.ndarray,
        bbox: tuple[int, int, int, int],
    ) -> str | None:
        """Classify a COCO detection as a marine species.

        This is a heuristic mapper. For production, replace with a dedicated
        marine species classifier (e.g., fine-tuned on FathomNet data).

        Args:
            coco_class: COCO class name from YOLO.
            frame: Full frame image.
            bbox: Bounding box (x1, y1, x2, y2).

        Returns:
            Marine species name or None if not marine-relevant.
        """
        # Since we're processing underwater video, we apply a permissive mapping:
        # - Any detected object in an underwater scene is potentially marine life
        # - We use the COCO class + visual heuristics to categorize

        # Analyze the region color profile for underwater heuristics
        x1, y1, x2, y2 = bbox
        roi = frame[y1:y2, x1:x2]

        if roi.size == 0:
            return None

        # Calculate mean color in the ROI
        mean_color = cv2.mean(roi)[:3]  # BGR

        # Size-based heuristics
        area = (x2 - x1) * (y2 - y1)
        aspect_ratio = (x2 - x1) / max(y2 - y1, 1)

        # Map COCO classes to marine species with underwater context
        # In underwater footage, COCO models often detect fish as birds,
        # marine objects as sports equipment, etc.
        marine_mappings = {
            # Animals that could be fish in underwater context
            "bird": "fish",
            "cat": "fish",  # Similar silhouette underwater
            "dog": "fish",
            # Objects that could be marine life
            "frisbee": "jellyfish",
            "kite": "fish",  # Rays, flat fish
            "sports ball": "sea_urchin",
            "umbrella": "jellyfish",
            # Things that are actually what they are
            "person": None,  # Diver - exclude from marine count
            "bottle": None,  # Debris
            "cup": None,
            # Vehicles - exclude
            "car": None,
            "truck": None,
            "bus": None,
            "train": None,
            "airplane": None,
            "bicycle": None,
            "motorcycle": None,
            # Furniture - exclude
            "chair": None,
            "couch": None,
            "bed": None,
            "dining table": None,
            "toilet": None,
            # Electronics - exclude
            "tv": None,
            "laptop": None,
            "cell phone": None,
            "keyboard": None,
            "mouse": None,
        }

        if coco_class in marine_mappings:
            return marine_mappings[coco_class]

        # For unmapped classes in underwater context, use heuristics
        # Check if the detection looks "organic" based on color
        b, g, r = mean_color
        is_organic_color = (
            (g > b * 0.5)  # Not too blue-dominant (water)
            and (area > 500)  # Minimum size
            and (0.2 < aspect_ratio < 5.0)  # Reasonable shape
        )

        if is_organic_color:
            # Use aspect ratio to guess category
            if aspect_ratio > 1.5:
                return "fish"  # Elongated = likely fish
            elif aspect_ratio < 0.7:
                return "coral"  # Tall/vertical = likely coral
            else:
                return "unknown_marine"

        return None

    def _annotate_frame(
        self, frame: np.ndarray, detections: list[Detection]
    ) -> np.ndarray:
        """Draw detection boxes and labels on a frame.

        Args:
            frame: BGR image to annotate (will be modified in place).
            detections: List of detections to draw.

        Returns:
            Annotated frame.
        """
        for det in detections:
            x1, y1, x2, y2 = det.bbox
            species_info = MARINE_SPECIES_CATEGORIES.get(
                det.species, MARINE_SPECIES_CATEGORIES["unknown_marine"]
            )
            color = species_info["color"]
            # Convert RGB to BGR for OpenCV
            color_bgr = (color[2], color[1], color[0])

            # Draw bounding box
            cv2.rectangle(frame, (x1, y1), (x2, y2), color_bgr, 2)

            # Build label
            label = f"{det.species}"
            if det.track_id is not None:
                label += f" #{det.track_id}"
            label += f" {det.confidence:.0%}"

            # Draw label background
            (label_w, label_h), baseline = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1
            )
            cv2.rectangle(
                frame,
                (x1, y1 - label_h - baseline - 4),
                (x1 + label_w, y1),
                color_bgr,
                -1,
            )

            # Draw label text
            cv2.putText(
                frame,
                label,
                (x1, y1 - baseline - 2),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )

        # Draw detection count overlay
        count_text = f"Detections: {len(detections)}"
        cv2.putText(
            frame,
            count_text,
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 255),
            2,
            cv2.LINE_AA,
        )

        return frame
