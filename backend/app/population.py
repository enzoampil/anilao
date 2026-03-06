"""
Population estimation module.

Estimates species populations from detection data using tracking-based
counting and temporal analysis.
"""

import csv
import logging
from collections import defaultdict
from pathlib import Path

from .config import ESTIMATED_FOV_AREA_SQ_METERS
from .detector import Detection

logger = logging.getLogger(__name__)


class PopulationEstimator:
    """Estimates species populations from video detection data."""

    def estimate(
        self,
        detections: list[Detection],
        video_duration_sec: float,
        fps: float,
    ) -> dict:
        """Estimate population from detections.

        Uses track IDs when available to count unique individuals.
        Falls back to peak-count heuristic when tracking is unavailable.

        Args:
            detections: All detections across all frames.
            video_duration_sec: Total video duration in seconds.
            fps: Video frame rate.

        Returns:
            Dictionary with population estimates per species.
        """
        if not detections:
            return {
                "species_counts": {},
                "total_unique_organisms": 0,
                "observation_area_sq_meters": ESTIMATED_FOV_AREA_SQ_METERS,
                "video_duration_sec": round(video_duration_sec, 2),
                "density_per_sq_meter": {},
                "methodology": "No detections found",
            }

        # Group detections by species
        species_detections: dict[str, list[Detection]] = defaultdict(list)
        for det in detections:
            species_detections[det.species].append(det)

        species_counts = {}
        density_per_sq_meter = {}

        for species, dets in species_detections.items():
            count = self._count_unique_individuals(dets)
            species_counts[species] = {
                "unique_count": count,
                "total_detections": len(dets),
                "avg_confidence": round(
                    sum(d.confidence for d in dets) / len(dets), 3
                ),
                "first_seen_sec": round(
                    min(d.frame_number for d in dets) / fps if fps > 0 else 0, 2
                ),
                "last_seen_sec": round(
                    max(d.frame_number for d in dets) / fps if fps > 0 else 0, 2
                ),
                "avg_size_px": round(sum(d.area for d in dets) / len(dets), 0),
                "frames_present": len(set(d.frame_number for d in dets)),
            }

            # Density estimate
            if ESTIMATED_FOV_AREA_SQ_METERS > 0:
                density_per_sq_meter[species] = round(
                    count / ESTIMATED_FOV_AREA_SQ_METERS, 2
                )

        total_unique = sum(sc["unique_count"] for sc in species_counts.values())

        return {
            "species_counts": species_counts,
            "total_unique_organisms": total_unique,
            "observation_area_sq_meters": ESTIMATED_FOV_AREA_SQ_METERS,
            "video_duration_sec": round(video_duration_sec, 2),
            "density_per_sq_meter": density_per_sq_meter,
            "total_density_per_sq_meter": round(
                total_unique / ESTIMATED_FOV_AREA_SQ_METERS, 2
            )
            if ESTIMATED_FOV_AREA_SQ_METERS > 0
            else 0,
            "methodology": (
                "Unique individuals counted via object tracking (track IDs). "
                "When tracking unavailable, peak simultaneous count per species "
                "per temporal window is used. Density calculated assuming "
                f"~{ESTIMATED_FOV_AREA_SQ_METERS}m² field of view."
            ),
        }

    def _count_unique_individuals(self, detections: list[Detection]) -> int:
        """Count unique individuals from detections of a single species.

        Uses track IDs when available. Falls back to peak count per frame.

        Args:
            detections: Detections of a single species.

        Returns:
            Estimated number of unique individuals.
        """
        # If we have track IDs, count unique tracks
        tracked = [d for d in detections if d.track_id is not None]
        if tracked:
            unique_tracks = set(d.track_id for d in tracked)
            return len(unique_tracks)

        # Fallback: use peak simultaneous count across frames
        frame_counts: dict[int, int] = defaultdict(int)
        for det in detections:
            frame_counts[det.frame_number] += 1

        if frame_counts:
            return max(frame_counts.values())

        return 0

    def save_csv(self, population_data: dict, output_path: Path) -> None:
        """Save population summary as CSV.

        Args:
            population_data: Population estimate dictionary.
            output_path: Path to write CSV file.
        """
        species_counts = population_data.get("species_counts", {})

        with open(output_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    "Species",
                    "Unique Count",
                    "Total Detections",
                    "Avg Confidence",
                    "First Seen (sec)",
                    "Last Seen (sec)",
                    "Avg Size (px²)",
                    "Frames Present",
                    "Density (per m²)",
                ]
            )

            for species, data in species_counts.items():
                density = population_data.get("density_per_sq_meter", {}).get(
                    species, 0
                )
                writer.writerow(
                    [
                        species,
                        data["unique_count"],
                        data["total_detections"],
                        data["avg_confidence"],
                        data["first_seen_sec"],
                        data["last_seen_sec"],
                        data["avg_size_px"],
                        data["frames_present"],
                        density,
                    ]
                )

            # Summary row
            writer.writerow([])
            writer.writerow(
                [
                    "TOTAL",
                    population_data.get("total_unique_organisms", 0),
                    "",
                    "",
                    "",
                    "",
                    "",
                    "",
                    population_data.get("total_density_per_sq_meter", 0),
                ]
            )
            writer.writerow(
                [
                    f"Observation area: {population_data.get('observation_area_sq_meters', 0)} m²"
                ]
            )
            writer.writerow(
                [
                    f"Video duration: {population_data.get('video_duration_sec', 0)} sec"
                ]
            )

        logger.info(f"Population summary saved to {output_path}")
