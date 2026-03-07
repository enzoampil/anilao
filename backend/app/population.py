"""
Population estimation and reef health analysis module.

Implements marine biology survey methodologies:
- Track-based unique individual counting (MaxN analogue for video transects)
- Shannon-Wiener diversity index (H')
- Simpson's diversity index (1-D)
- Trophic group composition analysis
- Species accumulation tracking
- Conservation status reporting

References:
- Cappo et al. (2004) - BRUVS MaxN methodology
- Shannon & Weaver (1949) - Information theory diversity
- Reef Life Survey methodology (Edgar & Stuart-Smith, 2014)
"""

import csv
import logging
import math
from collections import defaultdict
from pathlib import Path

from .config import ANILAO_SPECIES, ESTIMATED_FOV_AREA_SQ_METERS, IUCN_STATUS
from .detector import Detection

logger = logging.getLogger(__name__)


class PopulationEstimator:
    """Estimates species populations and reef health from video detections."""

    def estimate(
        self,
        detections: list[Detection],
        video_duration_sec: float,
        fps: float,
    ) -> dict:
        """Full population and reef health analysis.

        Uses MaxN methodology: for each species, the maximum number of
        individuals visible in any single frame represents the minimum
        population count (avoids double-counting mobile individuals).

        Track IDs from ByteTrack provide an upper-bound count by tracking
        unique individuals across frames.

        Args:
            detections: All detections across all processed frames.
            video_duration_sec: Total video duration in seconds.
            fps: Video frame rate.

        Returns:
            Comprehensive analysis dictionary.
        """
        if not detections:
            return self._empty_result(video_duration_sec)

        # Group detections by species
        species_detections: dict[str, list[Detection]] = defaultdict(list)
        for det in detections:
            species_detections[det.species].append(det)

        # --- Per-species analysis ---
        species_counts = {}
        all_unique_counts = {}

        for species, dets in species_detections.items():
            unique_count = self._count_unique_individuals(dets)
            maxn = self._calculate_maxn(dets)
            all_unique_counts[species] = unique_count

            species_info = ANILAO_SPECIES.get(species, {})
            species_counts[species] = {
                "common_name": species_info.get("common_name", species),
                "scientific_name": species_info.get("scientific_name", ""),
                "family": species_info.get("family", "Unknown"),
                "unique_count": unique_count,
                "maxn": maxn,
                "total_detections": len(dets),
                "avg_confidence": round(sum(d.confidence for d in dets) / len(dets), 3),
                "avg_clip_score": round(sum(d.clip_score for d in dets) / len(dets), 4),
                "first_seen_sec": round(
                    min(d.frame_number for d in dets) / fps if fps > 0 else 0, 2
                ),
                "last_seen_sec": round(
                    max(d.frame_number for d in dets) / fps if fps > 0 else 0, 2
                ),
                "avg_size_px": round(sum(d.area for d in dets) / len(dets), 0),
                "frames_present": len(set(d.frame_number for d in dets)),
                "trophic_group": species_info.get("trophic_group", "unknown"),
                "trophic_level": species_info.get("trophic_level", 0),
                "conservation_status": species_info.get("conservation_status", "NE"),
            }

        total_unique = sum(all_unique_counts.values())

        # --- Diversity indices ---
        diversity = self._calculate_diversity(all_unique_counts)

        # --- Trophic analysis ---
        trophic = self._analyze_trophic_groups(species_counts)

        # --- Conservation alerts ---
        conservation = self._assess_conservation(species_counts)

        # --- Density estimates ---
        density_per_sq_meter = {}
        for species, count in all_unique_counts.items():
            if ESTIMATED_FOV_AREA_SQ_METERS > 0:
                density_per_sq_meter[species] = round(count / ESTIMATED_FOV_AREA_SQ_METERS, 2)

        return {
            "species_counts": species_counts,
            "total_unique_organisms": total_unique,
            "total_species": len(species_counts),
            "observation_area_sq_meters": ESTIMATED_FOV_AREA_SQ_METERS,
            "video_duration_sec": round(video_duration_sec, 2),
            "density_per_sq_meter": density_per_sq_meter,
            "total_density_per_sq_meter": round(total_unique / ESTIMATED_FOV_AREA_SQ_METERS, 2)
            if ESTIMATED_FOV_AREA_SQ_METERS > 0
            else 0,
            "diversity_indices": diversity,
            "trophic_analysis": trophic,
            "conservation_alerts": conservation,
            "methodology": (
                "Population estimated using two methods: "
                "(1) Track-based counting via ByteTrack assigns unique IDs to "
                "individuals across frames. "
                "(2) MaxN records the maximum number of individuals of each "
                "species visible in any single frame (standard BRUVS methodology). "
                "Species identified via FathomNet Megalodon (YOLOv8x, marine-trained) "
                "for detection + CLIP zero-shot classification against Anilao "
                "reef species catalog. "
                f"Density assumes ~{ESTIMATED_FOV_AREA_SQ_METERS}m2 field of view."
            ),
        }

    def _empty_result(self, video_duration_sec: float) -> dict:
        return {
            "species_counts": {},
            "total_unique_organisms": 0,
            "total_species": 0,
            "observation_area_sq_meters": ESTIMATED_FOV_AREA_SQ_METERS,
            "video_duration_sec": round(video_duration_sec, 2),
            "density_per_sq_meter": {},
            "total_density_per_sq_meter": 0,
            "diversity_indices": {
                "shannon_wiener": 0,
                "simpson": 0,
                "evenness": 0,
                "species_richness": 0,
            },
            "trophic_analysis": {},
            "conservation_alerts": [],
            "methodology": "No detections found",
        }

    def _count_unique_individuals(self, detections: list[Detection]) -> int:
        """Count unique individuals using track IDs or MaxN fallback."""
        tracked = [d for d in detections if d.track_id is not None]
        if tracked:
            return len(set(d.track_id for d in tracked))

        return self._calculate_maxn(detections)

    def _calculate_maxn(self, detections: list[Detection]) -> int:
        """Calculate MaxN: peak count in any single frame.

        MaxN is the standard metric for baited remote underwater video
        surveys (BRUVS). It represents the maximum number of individuals
        of a species visible simultaneously, providing a conservative
        abundance estimate that avoids recounting.
        """
        frame_counts: dict[int, int] = defaultdict(int)
        for det in detections:
            frame_counts[det.frame_number] += 1
        return max(frame_counts.values()) if frame_counts else 0

    def _calculate_diversity(self, species_counts: dict[str, int]) -> dict:
        """Calculate ecological diversity indices.

        Shannon-Wiener H' = -SUM(pi * ln(pi))
        Simpson's D = 1 - SUM(pi^2)
        Pielou's evenness J' = H' / ln(S)

        where pi = proportion of species i, S = total species count
        """
        total = sum(species_counts.values())
        if total == 0 or len(species_counts) == 0:
            return {
                "shannon_wiener": 0,
                "simpson": 0,
                "evenness": 0,
                "species_richness": 0,
            }

        proportions = [count / total for count in species_counts.values()]

        # Shannon-Wiener
        shannon = -sum(p * math.log(p) for p in proportions if p > 0)

        # Simpson's diversity (1 - D form, higher = more diverse)
        simpson = 1 - sum(p**2 for p in proportions)

        # Pielou's evenness
        s = len(species_counts)
        evenness = shannon / math.log(s) if s > 1 else 1.0

        return {
            "shannon_wiener": round(shannon, 3),
            "simpson": round(simpson, 3),
            "evenness": round(evenness, 3),
            "species_richness": s,
            "interpretation": self._interpret_diversity(shannon, s),
        }

    def _interpret_diversity(self, shannon: float, richness: int) -> str:
        """Interpret diversity index for reef health context."""
        if richness <= 1:
            return "Single species observed; insufficient data for diversity assessment."

        # For coral reef fish communities, typical H' ranges:
        # Low: < 1.5, Moderate: 1.5-3.0, High: > 3.0
        if shannon < 1.0:
            quality = "Low diversity"
            context = (
                "This may indicate a degraded reef or limited sampling. "
                "Healthy Philippine reefs typically show H' > 2.0."
            )
        elif shannon < 2.0:
            quality = "Moderate diversity"
            context = (
                "Moderate species diversity. Additional sampling across "
                "different reef zones and times may reveal higher diversity."
            )
        elif shannon < 3.0:
            quality = "Good diversity"
            context = (
                "Good species diversity consistent with a functioning reef "
                "ecosystem in the Coral Triangle."
            )
        else:
            quality = "High diversity"
            context = (
                "High species diversity indicative of a healthy, well-connected "
                "reef ecosystem typical of the best sites in Anilao."
            )

        return f"{quality} (H'={shannon:.2f}, {richness} species). {context}"

    def _analyze_trophic_groups(self, species_counts: dict) -> dict:
        """Analyze trophic group composition.

        A healthy reef shows a balanced pyramid with more herbivores/omnivores
        at the base and fewer top predators.
        """
        trophic_groups: dict[str, dict] = {}

        for species_id, data in species_counts.items():
            group = data.get("trophic_group", "unknown")
            if group not in trophic_groups:
                trophic_groups[group] = {
                    "count": 0,
                    "species": [],
                    "total_individuals": 0,
                }
            trophic_groups[group]["count"] += 1
            trophic_groups[group]["species"].append(data.get("common_name", species_id))
            trophic_groups[group]["total_individuals"] += data["unique_count"]

        total_individuals = sum(g["total_individuals"] for g in trophic_groups.values())

        for group_data in trophic_groups.values():
            group_data["proportion"] = (
                round(group_data["total_individuals"] / total_individuals, 3)
                if total_individuals > 0
                else 0
            )

        # Assess trophic balance
        herbivore_pct = trophic_groups.get("herbivore", {}).get("proportion", 0)
        carnivore_pct = trophic_groups.get("carnivore", {}).get("proportion", 0)

        if herbivore_pct > 0.3:
            balance = "Healthy herbivore presence supports reef resilience through algae control."
        elif carnivore_pct > 0.5:
            balance = "Carnivore-dominated; may indicate overfishing of lower trophic levels."
        else:
            balance = "Mixed trophic composition; typical of reef survey snapshots."

        return {
            "groups": trophic_groups,
            "assessment": balance,
        }

    def _assess_conservation(self, species_counts: dict) -> list[dict]:
        """Flag species with IUCN conservation concern."""
        alerts = []
        concern_statuses = {"CR", "EN", "VU", "NT"}

        for species_id, data in species_counts.items():
            status = data.get("conservation_status", "NE")
            if status in concern_statuses:
                alerts.append(
                    {
                        "species": data.get("common_name", species_id),
                        "scientific_name": data.get("scientific_name", ""),
                        "status_code": status,
                        "status_name": IUCN_STATUS.get(status, status),
                        "count": data["unique_count"],
                        "note": self._conservation_note(species_id, status),
                    }
                )

        # Sort by severity: CR > EN > VU > NT
        severity = {"CR": 0, "EN": 1, "VU": 2, "NT": 3}
        alerts.sort(key=lambda x: severity.get(x["status_code"], 99))

        return alerts

    def _conservation_note(self, species_id: str, status: str) -> str:
        """Contextual conservation note for Anilao species."""
        notes = {
            "sea_turtle": (
                "Hawksbill turtles are Critically Endangered globally. "
                "Sightings in Anilao contribute to population monitoring "
                "for the Coral Triangle's recovery programs."
            ),
            "grouper": (
                "Many grouper species are Vulnerable due to overfishing. "
                "Their presence indicates reef health as apex predators."
            ),
            "hard_coral": (
                "Reef-building corals face threats from bleaching and "
                "ocean acidification. Monitoring colony size and health "
                "is critical for Anilao's reef resilience."
            ),
            "bluespotted_ray": (
                "Near Threatened due to bycatch and habitat loss. "
                "Regular sightings suggest suitable habitat quality."
            ),
        }
        default = f"Species of conservation concern ({IUCN_STATUS.get(status, status)})."
        return notes.get(species_id, default)

    def save_csv(self, population_data: dict, output_path: Path) -> None:
        """Save population summary as CSV with ecological metrics."""
        species_counts = population_data.get("species_counts", {})

        with open(output_path, "w", newline="") as f:
            writer = csv.writer(f)

            # Header
            writer.writerow(
                [
                    "Species",
                    "Scientific Name",
                    "Family",
                    "Unique Count",
                    "MaxN",
                    "Total Detections",
                    "Avg Confidence",
                    "Avg CLIP Score",
                    "First Seen (sec)",
                    "Last Seen (sec)",
                    "Trophic Group",
                    "Trophic Level",
                    "IUCN Status",
                    "Density (per m2)",
                ]
            )

            # Species rows
            for species_id, data in species_counts.items():
                density = population_data.get("density_per_sq_meter", {}).get(species_id, 0)
                writer.writerow(
                    [
                        data.get("common_name", species_id),
                        data.get("scientific_name", ""),
                        data.get("family", ""),
                        data["unique_count"],
                        data.get("maxn", 0),
                        data["total_detections"],
                        data["avg_confidence"],
                        data.get("avg_clip_score", 0),
                        data["first_seen_sec"],
                        data["last_seen_sec"],
                        data.get("trophic_group", ""),
                        data.get("trophic_level", ""),
                        data.get("conservation_status", ""),
                        density,
                    ]
                )

            # Summary section
            writer.writerow([])
            diversity = population_data.get("diversity_indices", {})
            writer.writerow(["--- SUMMARY ---"])
            writer.writerow(
                [
                    "Total Organisms",
                    population_data.get("total_unique_organisms", 0),
                ]
            )
            writer.writerow(
                [
                    "Total Species",
                    population_data.get("total_species", 0),
                ]
            )
            writer.writerow(
                [
                    "Shannon-Wiener H'",
                    diversity.get("shannon_wiener", 0),
                ]
            )
            writer.writerow(
                [
                    "Simpson's Diversity",
                    diversity.get("simpson", 0),
                ]
            )
            writer.writerow(
                [
                    "Evenness (Pielou J')",
                    diversity.get("evenness", 0),
                ]
            )
            writer.writerow(
                [
                    f"Observation area: {population_data.get('observation_area_sq_meters', 0)} m2",
                ]
            )
            writer.writerow(
                [
                    f"Video duration: {population_data.get('video_duration_sec', 0)} sec",
                ]
            )

        logger.info(f"Population summary saved to {output_path}")
