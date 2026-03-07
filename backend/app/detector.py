"""
Marine species detector for Anilao reef monitoring.

Two-stage pipeline:
  Stage 1: FathomNet Megalodon (YOLOv8x) detects all marine objects
  Stage 2: CLIP classifies each detection into Anilao reef species

Megalodon is trained on the full FathomNet dataset (~900K marine annotations)
and outputs a single "object" class. CLIP then performs zero-shot species
identification by matching cropped detections against text descriptions
of 20+ species known to inhabit Anilao, Batangas.
"""

import logging
from dataclasses import dataclass, field

import cv2
import numpy as np
from ultralytics import YOLO

from .classifier import SpeciesClassifier
from .config import (
    ANILAO_SPECIES,
    CONFIDENCE_THRESHOLD,
    IOU_THRESHOLD,
    MIN_DETECTION_AREA_PX,
    MODEL_DIR,
    YOLO_MODEL_FALLBACK,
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
    # Species classification metadata
    common_name: str = ""
    scientific_name: str = ""
    family: str = ""
    trophic_group: str = "unknown"
    conservation_status: str = "NE"
    clip_score: float = 0.0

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
            "common_name": self.common_name,
            "scientific_name": self.scientific_name,
            "family": self.family,
            "trophic_group": self.trophic_group,
            "conservation_status": self.conservation_status,
            "confidence": round(self.confidence, 3),
            "clip_score": round(self.clip_score, 4),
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


class MarineDetector:
    """Two-stage marine species detector: Megalodon (YOLO) + CLIP classifier."""

    def __init__(self, model_path: str | None = None, use_classifier: bool = True):
        """Initialize the detector.

        Args:
            model_path: Path to YOLO model weights. If None, uses Megalodon
                        (falls back to yolov8n if Megalodon not downloaded).
            use_classifier: Whether to use CLIP species classifier.
        """
        if model_path is None:
            megalodon_path = MODEL_DIR / YOLO_MODEL_NAME
            if megalodon_path.exists():
                model_path = str(megalodon_path)
                logger.info("Using FathomNet Megalodon model (marine-trained)")
            else:
                model_path = str(MODEL_DIR / YOLO_MODEL_FALLBACK)
                logger.warning(
                    f"Megalodon model not found at {megalodon_path}. "
                    f"Falling back to {YOLO_MODEL_FALLBACK}. "
                    f'Run: python -c "from huggingface_hub import hf_hub_download; '
                    f"hf_hub_download('FathomNet/megalodon', "
                    f"'mbari-megalodon-yolov8x.pt', local_dir='data/models')\""
                )

        logger.info(f"Loading YOLO model: {model_path}")
        self.model = YOLO(model_path)
        self.class_names = self.model.names
        self._is_megalodon = len(self.class_names) == 1
        logger.info(
            f"Model loaded: {len(self.class_names)} classes "
            f"({'Megalodon' if self._is_megalodon else 'COCO'})"
        )

        # Initialize CLIP classifier
        self.classifier: SpeciesClassifier | None = None
        if use_classifier:
            try:
                self.classifier = SpeciesClassifier()
            except Exception as e:
                logger.warning(
                    f"CLIP classifier failed to load: {e}. Species classification disabled."
                )

    def detect_frame(
        self,
        frame: np.ndarray,
        frame_number: int,
        confidence_threshold: float = CONFIDENCE_THRESHOLD,
    ) -> FrameResult:
        """Run detection on a single frame without tracking.

        Args:
            frame: BGR image as numpy array.
            frame_number: Frame index in the video.
            confidence_threshold: Minimum confidence for detections.

        Returns:
            FrameResult with detections and annotated frame.
        """
        results = self.model(
            frame,
            conf=confidence_threshold,
            iou=IOU_THRESHOLD,
            verbose=False,
        )

        detections = self._process_results(results, frame, frame_number)
        annotated = self._annotate_frame(frame.copy(), detections)

        return FrameResult(
            frame_number=frame_number,
            timestamp_sec=0.0,
            detections=detections,
            annotated_frame=annotated,
        )

    def detect_frame_with_tracking(
        self,
        frame: np.ndarray,
        frame_number: int,
        confidence_threshold: float = CONFIDENCE_THRESHOLD,
    ) -> FrameResult:
        """Run detection with object tracking.

        Uses YOLO's built-in ByteTrack to assign consistent IDs across frames,
        enabling accurate individual counting for population estimation.

        Args:
            frame: BGR image as numpy array.
            frame_number: Frame index in the video.
            confidence_threshold: Minimum confidence for detections.

        Returns:
            FrameResult with detections (including track IDs) and annotated frame.
        """
        results = self.model.track(
            frame,
            conf=confidence_threshold,
            iou=IOU_THRESHOLD,
            persist=True,
            verbose=False,
        )

        detections = self._process_results(results, frame, frame_number, extract_tracks=True)
        annotated = self._annotate_frame(frame.copy(), detections)

        return FrameResult(
            frame_number=frame_number,
            timestamp_sec=0.0,
            detections=detections,
            annotated_frame=annotated,
        )

    def _process_results(
        self,
        results,
        frame: np.ndarray,
        frame_number: int,
        extract_tracks: bool = False,
    ) -> list[Detection]:
        """Process YOLO results and classify species with CLIP.

        Args:
            results: YOLO inference results.
            frame: Original BGR frame.
            frame_number: Frame index.
            extract_tracks: Whether to extract track IDs.

        Returns:
            List of Detection objects with species classification.
        """
        result = results[0]
        if result.boxes is None or len(result.boxes) == 0:
            return []

        # Extract bounding boxes
        raw_detections = []
        for box in result.boxes:
            conf = float(box.conf[0])
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            area = (x2 - x1) * (y2 - y1)

            # Filter tiny detections
            if area < MIN_DETECTION_AREA_PX:
                continue

            track_id = None
            if extract_tracks and box.id is not None:
                track_id = int(box.id[0])

            raw_detections.append((conf, x1, y1, x2, y2, track_id))

        if not raw_detections:
            return []

        # Crop regions for CLIP classification
        # Use generous padding (40%) so CLIP gets reef context around each detection.
        # Enforce minimum 100x100px crop -- tiny fish crops are unrecognizable to CLIP.
        MIN_CROP_SIZE = 100
        crops = []
        for _, x1, y1, x2, y2, _ in raw_detections:
            h, w = frame.shape[:2]
            det_w, det_h = x2 - x1, y2 - y1
            pad_x = max(int(det_w * 0.4), (MIN_CROP_SIZE - det_w) // 2)
            pad_y = max(int(det_h * 0.4), (MIN_CROP_SIZE - det_h) // 2)
            cx1 = max(0, x1 - pad_x)
            cy1 = max(0, y1 - pad_y)
            cx2 = min(w, x2 + pad_x)
            cy2 = min(h, y2 + pad_y)
            crops.append(frame[cy1:cy2, cx1:cx2])

        # Batch classify with CLIP
        if self.classifier is not None:
            classifications = self.classifier.classify_batch(crops)
        else:
            classifications = [[] for _ in crops]

        # Build Detection objects
        detections = []
        for i, (conf, x1, y1, x2, y2, track_id) in enumerate(raw_detections):
            cls_results = classifications[i]

            if cls_results:
                # Use top CLIP result
                top = cls_results[0]
                det = Detection(
                    species=top["species_id"],
                    confidence=conf,
                    bbox=(x1, y1, x2, y2),
                    frame_number=frame_number,
                    track_id=track_id,
                    common_name=top["common_name"],
                    scientific_name=top["scientific_name"],
                    family=top["family"],
                    trophic_group=top["trophic_group"],
                    conservation_status=top["conservation_status"],
                    clip_score=top["clip_score"],
                )
            else:
                # CLIP couldn't classify (background or too ambiguous)
                # Still record as detection from Megalodon but mark unidentified
                det = Detection(
                    species="unidentified_fish",
                    confidence=conf,
                    bbox=(x1, y1, x2, y2),
                    frame_number=frame_number,
                    track_id=track_id,
                    common_name="Unidentified",
                    scientific_name="",
                    family="Unknown",
                    trophic_group="unknown",
                    conservation_status="NE",
                    clip_score=0.0,
                )

            detections.append(det)

        return detections

    def _annotate_frame(self, frame: np.ndarray, detections: list[Detection]) -> np.ndarray:
        """Draw detection boxes with species labels on a frame.

        Color-coded by trophic group for ecological visualization.
        """
        for det in detections:
            x1, y1, x2, y2 = det.bbox

            # Get color from species config, fallback to trophic group color
            species_info = ANILAO_SPECIES.get(det.species)
            if species_info:
                color = species_info["color"]
            else:
                from .config import TROPHIC_COLORS

                color = TROPHIC_COLORS.get(det.trophic_group, (180, 180, 180))

            color_bgr = (color[2], color[1], color[0])

            # Draw bounding box (thicker for higher confidence)
            thickness = 2 if det.confidence < 0.5 else 3
            cv2.rectangle(frame, (x1, y1), (x2, y2), color_bgr, thickness)

            # Build label: species name + track ID + confidence
            if det.common_name and det.common_name != "Unidentified":
                label = det.common_name
            else:
                label = det.species.replace("_", " ").title()

            if det.track_id is not None:
                label += f" #{det.track_id}"
            label += f" {det.confidence:.0%}"
            if det.clip_score > 0:
                label += f" [{det.clip_score:.0%}]"

            # Draw label background
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 0.45
            (label_w, label_h), baseline = cv2.getTextSize(label, font, font_scale, 1)
            cv2.rectangle(
                frame,
                (x1, y1 - label_h - baseline - 4),
                (x1 + label_w + 4, y1),
                color_bgr,
                -1,
            )
            cv2.putText(
                frame,
                label,
                (x1 + 2, y1 - baseline - 2),
                font,
                font_scale,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )

            # Draw conservation status badge for threatened species
            if det.conservation_status in ("CR", "EN", "VU"):
                badge = det.conservation_status
                badge_color = {"CR": (0, 0, 200), "EN": (0, 100, 255), "VU": (0, 200, 255)}[
                    det.conservation_status
                ]
                (bw, bh), _ = cv2.getTextSize(badge, font, 0.35, 1)
                cv2.rectangle(frame, (x2 - bw - 6, y1), (x2, y1 + bh + 6), badge_color, -1)
                cv2.putText(
                    frame,
                    badge,
                    (x2 - bw - 3, y1 + bh + 3),
                    font,
                    0.35,
                    (255, 255, 255),
                    1,
                    cv2.LINE_AA,
                )

        # Draw overlay: detection count + model info
        overlay_lines = [
            f"Detections: {len(detections)}",
            "Model: FathomNet Megalodon + BioCLIP 2",
        ]
        for i, line in enumerate(overlay_lines):
            cv2.putText(
                frame,
                line,
                (10, 25 + i * 22),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 255, 255),
                1,
                cv2.LINE_AA,
            )

        return frame
