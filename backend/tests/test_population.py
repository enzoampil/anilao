"""Tests for the population estimation module."""

import tempfile
from pathlib import Path

from backend.app.detector import Detection
from backend.app.population import PopulationEstimator


class TestPopulationEstimator:
    """Tests for PopulationEstimator."""

    def setup_method(self):
        self.estimator = PopulationEstimator()

    def test_empty_detections(self):
        result = self.estimator.estimate([], video_duration_sec=10.0, fps=30.0)
        assert result["total_unique_organisms"] == 0
        assert result["species_counts"] == {}

    def test_single_species_single_detection(self):
        detections = [
            Detection("fish", 0.9, (10, 10, 50, 50), frame_number=0, track_id=1),
        ]
        result = self.estimator.estimate(detections, video_duration_sec=10.0, fps=30.0)
        assert result["total_unique_organisms"] == 1
        assert "fish" in result["species_counts"]
        assert result["species_counts"]["fish"]["unique_count"] == 1
        assert result["species_counts"]["fish"]["total_detections"] == 1

    def test_multiple_species(self):
        detections = [
            Detection("fish", 0.9, (10, 10, 50, 50), 0, track_id=1),
            Detection("fish", 0.85, (10, 10, 50, 50), 5, track_id=1),
            Detection("fish", 0.88, (100, 100, 150, 150), 5, track_id=2),
            Detection("coral", 0.7, (200, 200, 300, 300), 0, track_id=3),
        ]
        result = self.estimator.estimate(detections, video_duration_sec=10.0, fps=30.0)
        assert result["total_unique_organisms"] == 3
        assert result["species_counts"]["fish"]["unique_count"] == 2
        assert result["species_counts"]["fish"]["total_detections"] == 3
        assert result["species_counts"]["coral"]["unique_count"] == 1

    def test_unique_counting_by_track_id(self):
        """Same track ID across frames should count as one individual."""
        detections = [
            Detection("fish", 0.9, (10, 10, 50, 50), 0, track_id=1),
            Detection("fish", 0.88, (15, 15, 55, 55), 5, track_id=1),
            Detection("fish", 0.92, (20, 20, 60, 60), 10, track_id=1),
        ]
        result = self.estimator.estimate(detections, video_duration_sec=10.0, fps=30.0)
        assert result["species_counts"]["fish"]["unique_count"] == 1
        assert result["species_counts"]["fish"]["total_detections"] == 3

    def test_fallback_counting_without_tracking(self):
        """Without track IDs, use peak frame count."""
        detections = [
            Detection("fish", 0.9, (10, 10, 50, 50), 0),
            Detection("fish", 0.85, (60, 60, 100, 100), 0),
            Detection("fish", 0.88, (10, 10, 50, 50), 5),
        ]
        result = self.estimator.estimate(detections, video_duration_sec=10.0, fps=30.0)
        # Peak count is 2 (frame 0 has 2 detections)
        assert result["species_counts"]["fish"]["unique_count"] == 2

    def test_density_calculation(self):
        detections = [
            Detection("fish", 0.9, (10, 10, 50, 50), 0, track_id=1),
            Detection("fish", 0.85, (60, 60, 100, 100), 0, track_id=2),
        ]
        result = self.estimator.estimate(detections, video_duration_sec=10.0, fps=30.0)
        assert "fish" in result["density_per_sq_meter"]
        assert result["total_density_per_sq_meter"] > 0

    def test_avg_confidence(self):
        detections = [
            Detection("fish", 0.8, (10, 10, 50, 50), 0, track_id=1),
            Detection("fish", 1.0, (10, 10, 50, 50), 5, track_id=1),
        ]
        result = self.estimator.estimate(detections, video_duration_sec=10.0, fps=30.0)
        assert result["species_counts"]["fish"]["avg_confidence"] == 0.9

    def test_save_csv(self):
        detections = [
            Detection("fish", 0.9, (10, 10, 50, 50), 0, track_id=1),
            Detection("coral", 0.7, (200, 200, 300, 300), 0, track_id=2),
        ]
        result = self.estimator.estimate(detections, video_duration_sec=10.0, fps=30.0)

        with tempfile.NamedTemporaryFile(suffix=".csv", delete=False) as f:
            csv_path = Path(f.name)

        self.estimator.save_csv(result, csv_path)
        assert csv_path.exists()

        content = csv_path.read_text()
        assert "Species" in content
        assert "fish" in content.lower() or "Fish" in content
        assert "coral" in content.lower() or "Coral" in content

        csv_path.unlink()
