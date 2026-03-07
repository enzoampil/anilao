"""
CLIP-based marine species classifier.

Uses OpenAI's CLIP (Contrastive Language-Image Pre-training) to classify
cropped detection regions into specific Anilao reef species. CLIP matches
image regions against text descriptions of each species, allowing zero-shot
classification without species-specific training data.

This approach is viable because:
1. CLIP has seen millions of underwater/nature images during pre-training
2. We use detailed visual descriptions tuned for each species
3. Background filtering reduces false positives from water/substrate
4. Confidence thresholds prevent low-quality classifications
"""

import logging

import cv2
import numpy as np
import open_clip
import torch
from PIL import Image

from .config import (
    ANILAO_SPECIES,
    BACKGROUND_LABELS,
    CLIP_CLASSIFICATION_THRESHOLD,
    CLIP_MODEL_NAME,
    CLIP_PRETRAINED,
)

logger = logging.getLogger(__name__)


class SpeciesClassifier:
    """Zero-shot marine species classifier using CLIP."""

    def __init__(self):
        """Initialize the CLIP model and precompute text embeddings."""
        logger.info(f"Loading CLIP model: {CLIP_MODEL_NAME}")
        self.device = "mps" if torch.backends.mps.is_available() else "cpu"
        logger.info(f"Using device: {self.device}")

        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            CLIP_MODEL_NAME, pretrained=CLIP_PRETRAINED
        )
        self.model = self.model.to(self.device)
        self.model.eval()
        self.tokenizer = open_clip.get_tokenizer(CLIP_MODEL_NAME)

        # Build species label index
        self._build_label_index()
        logger.info(
            f"CLIP classifier ready: {len(self.species_keys)} species, "
            f"{len(self.all_labels)} total labels"
        )

    def _build_label_index(self) -> None:
        """Precompute text embeddings for all species labels."""
        self.species_keys: list[str] = []
        self.all_labels: list[str] = []
        self.label_to_species: dict[int, str] = {}

        # Add species labels
        for species_id, info in ANILAO_SPECIES.items():
            self.species_keys.append(species_id)
            for label in info["clip_labels"]:
                idx = len(self.all_labels)
                self.all_labels.append(label)
                self.label_to_species[idx] = species_id

        # Add background labels (for filtering false positives)
        self.background_start_idx = len(self.all_labels)
        for label in BACKGROUND_LABELS:
            self.all_labels.append(label)

        # Tokenize and encode all labels
        with torch.no_grad():
            tokens = self.tokenizer(self.all_labels).to(self.device)
            self.text_features = self.model.encode_text(tokens)
            self.text_features = self.text_features / self.text_features.norm(
                dim=-1, keepdim=True
            )

    def classify(
        self,
        image_crop: np.ndarray,
        top_k: int = 3,
    ) -> list[dict]:
        """Classify a cropped image region into marine species.

        Args:
            image_crop: BGR image crop (from OpenCV) of a detected object.
            top_k: Number of top predictions to return.

        Returns:
            List of dicts with species_id, common_name, confidence, etc.
            Returns empty list if the crop is likely background.
        """
        if image_crop.size == 0 or image_crop.shape[0] < 10 or image_crop.shape[1] < 10:
            return []

        # Convert BGR to RGB PIL Image
        rgb = cv2.cvtColor(image_crop, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(rgb)

        # Preprocess and encode
        image_tensor = self.preprocess(pil_image).unsqueeze(0).to(self.device)

        with torch.no_grad():
            image_features = self.model.encode_image(image_tensor)
            image_features = image_features / image_features.norm(dim=-1, keepdim=True)

            # Compute similarity with all labels
            similarity = (image_features @ self.text_features.T).squeeze(0)
            similarity = similarity.cpu().numpy()

        # Check if background scores higher than any species
        species_scores = similarity[: self.background_start_idx]
        background_scores = similarity[self.background_start_idx :]

        max_species_score = float(np.max(species_scores)) if len(species_scores) > 0 else 0
        max_background_score = (
            float(np.max(background_scores)) if len(background_scores) > 0 else 0
        )

        # If background is the best match, this is not a real organism
        if max_background_score > max_species_score:
            return []

        # Aggregate scores per species (max across that species' labels)
        species_scores_agg: dict[str, float] = {}
        for idx in range(self.background_start_idx):
            species_id = self.label_to_species[idx]
            score = float(similarity[idx])
            if species_id not in species_scores_agg:
                species_scores_agg[species_id] = score
            else:
                species_scores_agg[species_id] = max(species_scores_agg[species_id], score)

        # Sort by score
        sorted_species = sorted(
            species_scores_agg.items(), key=lambda x: x[1], reverse=True
        )

        # Filter by threshold and build results
        results = []
        for species_id, score in sorted_species[:top_k]:
            if score < CLIP_CLASSIFICATION_THRESHOLD:
                continue
            info = ANILAO_SPECIES[species_id]
            results.append(
                {
                    "species_id": species_id,
                    "common_name": info["common_name"],
                    "scientific_name": info["scientific_name"],
                    "family": info["family"],
                    "trophic_group": info["trophic_group"],
                    "conservation_status": info["conservation_status"],
                    "clip_score": round(score, 4),
                }
            )

        return results

    def classify_batch(
        self,
        image_crops: list[np.ndarray],
    ) -> list[list[dict]]:
        """Classify multiple crops in a single batch for efficiency.

        Args:
            image_crops: List of BGR image crops.

        Returns:
            List of classification results, one per crop.
        """
        if not image_crops:
            return []

        # Filter out empty/tiny crops
        valid_indices = []
        valid_tensors = []
        for i, crop in enumerate(image_crops):
            if crop.size == 0 or crop.shape[0] < 10 or crop.shape[1] < 10:
                continue
            rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
            pil_image = Image.fromarray(rgb)
            tensor = self.preprocess(pil_image)
            valid_indices.append(i)
            valid_tensors.append(tensor)

        # Initialize results with empty lists
        results: list[list[dict]] = [[] for _ in range(len(image_crops))]

        if not valid_tensors:
            return results

        # Batch encode
        batch = torch.stack(valid_tensors).to(self.device)
        with torch.no_grad():
            image_features = self.model.encode_image(batch)
            image_features = image_features / image_features.norm(dim=-1, keepdim=True)
            similarities = (image_features @ self.text_features.T).cpu().numpy()

        # Process each result
        for batch_idx, orig_idx in enumerate(valid_indices):
            sim = similarities[batch_idx]
            species_sim = sim[: self.background_start_idx]
            background_sim = sim[self.background_start_idx :]

            max_species = float(np.max(species_sim)) if len(species_sim) > 0 else 0
            max_bg = float(np.max(background_sim)) if len(background_sim) > 0 else 0

            if max_bg > max_species:
                continue

            # Aggregate per species
            species_scores: dict[str, float] = {}
            for idx in range(self.background_start_idx):
                species_id = self.label_to_species[idx]
                score = float(sim[idx])
                if species_id not in species_scores:
                    species_scores[species_id] = score
                else:
                    species_scores[species_id] = max(species_scores[species_id], score)

            sorted_species = sorted(
                species_scores.items(), key=lambda x: x[1], reverse=True
            )

            for species_id, score in sorted_species[:1]:  # Top-1 for batch
                if score < CLIP_CLASSIFICATION_THRESHOLD:
                    continue
                info = ANILAO_SPECIES[species_id]
                results[orig_idx].append(
                    {
                        "species_id": species_id,
                        "common_name": info["common_name"],
                        "scientific_name": info["scientific_name"],
                        "family": info["family"],
                        "trophic_group": info["trophic_group"],
                        "conservation_status": info["conservation_status"],
                        "clip_score": round(score, 4),
                    }
                )

        return results
