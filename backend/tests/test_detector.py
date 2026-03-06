"""Tests for the marine species detector."""

import numpy as np
import pytest

from backend.app.detector import Detection, FrameResult, MarineDetector


class TestDetection:
    """Tests for the Detection dataclass."""

    def test_detection_area(self):
        det = Detection(
            species="fish",
            confidence=0.9,
            bbox=(10, 20, 110, 120),
            frame_number=0,
        )
        assert det.area == 100 * 100

    def test_detection_center(self):
        det = Detection(
            species="coral",
            confidence=0.8,
            bbox=(0, 0, 100, 200),
            frame_number=5,
        )
        assert det.center == (50, 100)

    def test_detection_to_dict(self):
        det = Detection(
            species="fish",
            confidence=0.95,
            bbox=(10, 20, 50, 60),
            frame_number=42,
            track_id=7,
        )
        d = det.to_dict()
        assert d["species"] == "fish"
        assert d["confidence"] == 0.95
        assert d["bbox"] == [10, 20, 50, 60]
        assert d["frame_number"] == 42
        assert d["track_id"] == 7
        assert d["area_px"] == 40 * 40
        assert d["center"] == [30, 40]

    def test_detection_to_dict_no_track(self):
        det = Detection(
            species="coral",
            confidence=0.5,
            bbox=(0, 0, 10, 10),
            frame_number=0,
        )
        d = det.to_dict()
        assert d["track_id"] is None


class TestFrameResult:
    """Tests for the FrameResult dataclass."""

    def test_empty_frame_result(self):
        fr = FrameResult(frame_number=0, timestamp_sec=0.0)
        assert fr.detections == []
        assert fr.annotated_frame is None

    def test_frame_result_with_detections(self):
        dets = [
            Detection("fish", 0.9, (0, 0, 50, 50), 0),
            Detection("coral", 0.8, (60, 60, 100, 100), 0),
        ]
        fr = FrameResult(frame_number=0, timestamp_sec=0.0, detections=dets)
        assert len(fr.detections) == 2


class TestMarineDetector:
    """Tests for the MarineDetector class."""

    @pytest.fixture
    def detector(self):
        """Create a detector instance (downloads model on first run)."""
        return MarineDetector()

    def test_detector_initializes(self, detector):
        assert detector.model is not None
        assert len(detector.class_names) > 0

    def test_detect_blank_frame(self, detector):
        """Detection on a blank frame should return no detections."""
        blank = np.zeros((480, 640, 3), dtype=np.uint8)
        result = detector.detect_frame(blank, frame_number=0)
        assert isinstance(result, FrameResult)
        assert result.frame_number == 0
        assert result.annotated_frame is not None
        assert result.annotated_frame.shape == (480, 640, 3)

    def test_detect_noise_frame(self, detector):
        """Detection on random noise should not crash."""
        noise = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        result = detector.detect_frame(noise, frame_number=10)
        assert isinstance(result, FrameResult)
        assert result.annotated_frame is not None

    def test_annotate_frame_with_detections(self, detector):
        """Annotation should draw boxes on the frame."""
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        detections = [
            Detection("fish", 0.9, (10, 10, 100, 100), 0, track_id=1),
            Detection("coral", 0.7, (200, 200, 400, 400), 0),
        ]
        annotated = detector._annotate_frame(frame.copy(), detections)
        # Annotated frame should have non-zero pixels (boxes drawn)
        assert np.any(annotated > 0)
