"""Tests for the marine species detector."""

import numpy as np
import pytest

from backend.app.detector import Detection, FrameResult, MarineDetector


class TestDetection:
    """Tests for the Detection dataclass."""

    def test_detection_area(self):
        det = Detection(
            species="clarks_anemonefish",
            confidence=0.9,
            bbox=(10, 20, 110, 120),
            frame_number=0,
        )
        assert det.area == 100 * 100

    def test_detection_center(self):
        det = Detection(
            species="hard_coral",
            confidence=0.8,
            bbox=(0, 0, 100, 200),
            frame_number=5,
        )
        assert det.center == (50, 100)

    def test_detection_to_dict_v2_fields(self):
        det = Detection(
            species="clarks_anemonefish",
            confidence=0.95,
            bbox=(10, 20, 50, 60),
            frame_number=42,
            track_id=7,
            common_name="Clark's Anemonefish",
            scientific_name="Amphiprion clarkii",
            family="Pomacentridae",
            trophic_group="omnivore",
            conservation_status="LC",
            clip_score=0.28,
        )
        d = det.to_dict()
        assert d["species"] == "clarks_anemonefish"
        assert d["common_name"] == "Clark's Anemonefish"
        assert d["scientific_name"] == "Amphiprion clarkii"
        assert d["family"] == "Pomacentridae"
        assert d["trophic_group"] == "omnivore"
        assert d["conservation_status"] == "LC"
        assert d["clip_score"] == 0.28
        assert d["confidence"] == 0.95
        assert d["bbox"] == [10, 20, 50, 60]
        assert d["track_id"] == 7
        assert d["area_px"] == 40 * 40

    def test_detection_defaults(self):
        det = Detection(
            species="unidentified_fish",
            confidence=0.5,
            bbox=(0, 0, 10, 10),
            frame_number=0,
        )
        assert det.common_name == ""
        assert det.trophic_group == "unknown"
        assert det.conservation_status == "NE"
        assert det.clip_score == 0.0


class TestFrameResult:
    """Tests for the FrameResult dataclass."""

    def test_empty_frame_result(self):
        fr = FrameResult(frame_number=0, timestamp_sec=0.0)
        assert fr.detections == []
        assert fr.annotated_frame is None

    def test_frame_result_with_detections(self):
        dets = [
            Detection("clarks_anemonefish", 0.9, (0, 0, 50, 50), 0),
            Detection("hard_coral", 0.8, (60, 60, 100, 100), 0),
        ]
        fr = FrameResult(frame_number=0, timestamp_sec=0.0, detections=dets)
        assert len(fr.detections) == 2


class TestMarineDetector:
    """Tests for the MarineDetector class."""

    @pytest.fixture
    def detector(self):
        """Create a detector (uses Megalodon if available, CLIP disabled for speed)."""
        return MarineDetector(use_classifier=False)

    def test_detector_initializes(self, detector):
        assert detector.model is not None
        assert len(detector.class_names) > 0

    def test_detect_blank_frame(self, detector):
        blank = np.zeros((480, 640, 3), dtype=np.uint8)
        result = detector.detect_frame(blank, frame_number=0)
        assert isinstance(result, FrameResult)
        assert result.frame_number == 0
        assert result.annotated_frame is not None
        assert result.annotated_frame.shape == (480, 640, 3)

    def test_detect_noise_frame(self, detector):
        noise = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        result = detector.detect_frame(noise, frame_number=10)
        assert isinstance(result, FrameResult)
        assert result.annotated_frame is not None

    def test_annotate_frame_with_detections(self, detector):
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        detections = [
            Detection(
                "clarks_anemonefish",
                0.9,
                (10, 10, 100, 100),
                0,
                track_id=1,
                common_name="Clark's Anemonefish",
                conservation_status="LC",
                clip_score=0.3,
            ),
            Detection(
                "sea_turtle",
                0.7,
                (200, 200, 400, 400),
                0,
                common_name="Hawksbill Sea Turtle",
                conservation_status="CR",
                clip_score=0.22,
            ),
        ]
        annotated = detector._annotate_frame(frame.copy(), detections)
        assert np.any(annotated > 0)

    def test_is_megalodon_flag(self, detector):
        """Detector should know if it's using Megalodon or COCO."""
        assert isinstance(detector._is_megalodon, bool)
