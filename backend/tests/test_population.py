"""Tests for the population estimation module."""

import tempfile
from pathlib import Path

from backend.app.detector import Detection
from backend.app.population import PopulationEstimator


class TestPopulationEstimator:
    """Tests for PopulationEstimator."""

    def setup_method(self):
        self.estimator = PopulationEstimator()

    def _make_det(
        self,
        species="fish",
        conf=0.9,
        bbox=(10, 10, 50, 50),
        frame=0,
        track_id=None,
        trophic="omnivore",
        status="LC",
    ):
        """Helper to create a Detection with v2 fields."""
        return Detection(
            species=species,
            confidence=conf,
            bbox=bbox,
            frame_number=frame,
            track_id=track_id,
            common_name=species.replace("_", " ").title(),
            scientific_name="",
            family="TestFamily",
            trophic_group=trophic,
            conservation_status=status,
            clip_score=0.25,
        )

    def test_empty_detections(self):
        result = self.estimator.estimate([], video_duration_sec=10.0, fps=30.0)
        assert result["total_unique_organisms"] == 0
        assert result["species_counts"] == {}
        assert result["diversity_indices"]["shannon_wiener"] == 0

    def test_single_species_single_detection(self):
        detections = [self._make_det(track_id=1)]
        result = self.estimator.estimate(detections, video_duration_sec=10.0, fps=30.0)
        assert result["total_unique_organisms"] == 1
        assert result["total_species"] == 1

    def test_multiple_species(self):
        detections = [
            self._make_det("clarks_anemonefish", track_id=1, frame=0),
            self._make_det("clarks_anemonefish", track_id=1, frame=5),
            self._make_det("clarks_anemonefish", track_id=2, frame=5),
            self._make_det("parrotfish", track_id=3, frame=0, trophic="herbivore"),
        ]
        result = self.estimator.estimate(detections, video_duration_sec=10.0, fps=30.0)
        assert result["total_unique_organisms"] == 3
        assert result["total_species"] == 2
        assert result["species_counts"]["clarks_anemonefish"]["unique_count"] == 2
        assert result["species_counts"]["parrotfish"]["unique_count"] == 1

    def test_unique_counting_by_track_id(self):
        detections = [
            self._make_det(track_id=1, frame=0),
            self._make_det(track_id=1, frame=5),
            self._make_det(track_id=1, frame=10),
        ]
        result = self.estimator.estimate(detections, video_duration_sec=10.0, fps=30.0)
        assert result["species_counts"]["fish"]["unique_count"] == 1
        assert result["species_counts"]["fish"]["total_detections"] == 3

    def test_fallback_counting_without_tracking(self):
        detections = [
            self._make_det(frame=0),
            self._make_det(bbox=(60, 60, 100, 100), frame=0),
            self._make_det(frame=5),
        ]
        result = self.estimator.estimate(detections, video_duration_sec=10.0, fps=30.0)
        assert result["species_counts"]["fish"]["unique_count"] == 2

    def test_maxn_calculation(self):
        detections = [
            self._make_det(track_id=1, frame=0),
            self._make_det(track_id=2, frame=0),
            self._make_det(track_id=3, frame=0),
            self._make_det(track_id=1, frame=5),
        ]
        result = self.estimator.estimate(detections, video_duration_sec=10.0, fps=30.0)
        assert result["species_counts"]["fish"]["maxn"] == 3

    def test_density_calculation(self):
        detections = [
            self._make_det(track_id=1),
            self._make_det(track_id=2, bbox=(60, 60, 100, 100)),
        ]
        result = self.estimator.estimate(detections, video_duration_sec=10.0, fps=30.0)
        assert "fish" in result["density_per_sq_meter"]
        assert result["total_density_per_sq_meter"] > 0

    def test_shannon_diversity_single_species(self):
        detections = [self._make_det(track_id=1)]
        result = self.estimator.estimate(detections, video_duration_sec=10.0, fps=30.0)
        assert result["diversity_indices"]["shannon_wiener"] == 0

    def test_shannon_diversity_two_equal_species(self):
        detections = [
            self._make_det("fish", track_id=1, frame=0),
            self._make_det("parrotfish", track_id=2, frame=0, trophic="herbivore"),
        ]
        result = self.estimator.estimate(detections, video_duration_sec=10.0, fps=30.0)
        assert abs(result["diversity_indices"]["shannon_wiener"] - 0.693) < 0.01
        assert result["diversity_indices"]["evenness"] == 1.0
        assert result["diversity_indices"]["simpson"] == 0.5

    def test_conservation_alerts(self):
        detections = [
            self._make_det("sea_turtle", track_id=1, status="CR"),
            self._make_det("grouper", track_id=2, status="VU"),
            self._make_det("fish", track_id=3, status="LC"),
        ]
        result = self.estimator.estimate(detections, video_duration_sec=10.0, fps=30.0)
        alerts = result["conservation_alerts"]
        assert len(alerts) == 2
        assert alerts[0]["status_code"] == "CR"
        assert alerts[1]["status_code"] == "VU"

    def test_trophic_analysis(self):
        detections = [
            self._make_det("sergeant_major", track_id=1, trophic="omnivore"),
            self._make_det("parrotfish", track_id=2, trophic="herbivore"),
            self._make_det("lionfish", track_id=3, trophic="carnivore"),
        ]
        result = self.estimator.estimate(detections, video_duration_sec=10.0, fps=30.0)
        trophic = result["trophic_analysis"]["groups"]
        assert "omnivore" in trophic
        assert "herbivore" in trophic
        assert "carnivore" in trophic
        assert abs(trophic["omnivore"]["proportion"] - 0.333) < 0.01

    def test_avg_confidence(self):
        detections = [
            self._make_det(conf=0.8, track_id=1),
            self._make_det(conf=1.0, track_id=1, frame=5),
        ]
        result = self.estimator.estimate(detections, video_duration_sec=10.0, fps=30.0)
        assert result["species_counts"]["fish"]["avg_confidence"] == 0.9

    def test_save_csv(self):
        detections = [
            self._make_det("clarks_anemonefish", track_id=1),
            self._make_det("parrotfish", track_id=2, trophic="herbivore"),
        ]
        result = self.estimator.estimate(detections, video_duration_sec=10.0, fps=30.0)

        with tempfile.NamedTemporaryFile(suffix=".csv", delete=False) as f:
            csv_path = Path(f.name)

        self.estimator.save_csv(result, csv_path)
        assert csv_path.exists()

        content = csv_path.read_text()
        assert "Species" in content
        assert "Scientific Name" in content
        assert "Shannon" in content
        csv_path.unlink()
