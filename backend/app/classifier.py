"""
BioCLIP-based marine species classifier with k-NN reference image matching.

Uses BioCLIP 2 (ViT-L/14, trained on 214M biology images) to classify
cropped detection regions into Anilao reef species. Two classification modes:

1. **k-NN image matching (primary)**: Compares detection crops against a bank
   of reference images for each species using cosine similarity of BioCLIP
   image embeddings. Much more accurate than text matching because it's
   comparing images against real species photos, not text descriptions.

2. **Text-based zero-shot (fallback)**: Falls back to CLIP text-image matching
   if no reference images are available. Uses species text descriptions.

Rarity-aware thresholds prevent false positives for uncommon/rare species
(e.g., sea turtles, stingrays) by requiring higher similarity scores.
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
    EMBEDDINGS_CACHE_FILE,
    KNN_K,
    KNN_MIN_SIMILARITY,
    RARITY_THRESHOLD_BOOST,
    REFERENCE_DIR,
)

logger = logging.getLogger(__name__)


class SpeciesClassifier:
    """Marine species classifier using BioCLIP 2 with k-NN reference matching."""

    def __init__(self):
        """Initialize BioCLIP model, load reference embeddings, and set up fallback."""
        logger.info(f"Loading BioCLIP model: {CLIP_MODEL_NAME}")
        self.device = "mps" if torch.backends.mps.is_available() else "cpu"
        logger.info(f"Using device: {self.device}")

        # Load BioCLIP 2 model
        if CLIP_PRETRAINED is None:
            # HuggingFace hub model (BioCLIP 2) — pretrained weights bundled
            self.model, _, self.preprocess = open_clip.create_model_and_transforms(CLIP_MODEL_NAME)
        else:
            self.model, _, self.preprocess = open_clip.create_model_and_transforms(
                CLIP_MODEL_NAME, pretrained=CLIP_PRETRAINED
            )
        self.model = self.model.to(self.device)
        self.model.eval()
        self.tokenizer = open_clip.get_tokenizer(CLIP_MODEL_NAME)

        # Load k-NN reference embeddings (primary classifier)
        self.ref_embeddings: torch.Tensor | None = None
        self.ref_species_ids: list[str] = []
        self._load_reference_embeddings()

        # Build text label index (fallback classifier)
        self._build_label_index()

        mode = "k-NN image matching" if self.ref_embeddings is not None else "text-only (fallback)"
        logger.info(
            f"Classifier ready: {len(ANILAO_SPECIES)} species, mode={mode}, "
            f"ref_images={len(self.ref_species_ids)}"
        )

    def _load_reference_embeddings(self) -> None:
        """Load or compute reference image embeddings for k-NN classification."""
        # Try loading from cache first
        if EMBEDDINGS_CACHE_FILE.exists():
            try:
                cache = torch.load(
                    EMBEDDINGS_CACHE_FILE,
                    map_location=self.device,
                    weights_only=True,
                )
                self.ref_embeddings = cache["embeddings"].to(self.device)
                self.ref_species_ids = cache["species_ids"]
                logger.info(
                    f"Loaded cached embeddings: {len(self.ref_species_ids)} reference images"
                )
                return
            except Exception as e:
                logger.warning(f"Failed to load embedding cache: {e}")

        # Compute embeddings from reference images
        self._compute_reference_embeddings()

    def _compute_reference_embeddings(self) -> None:
        """Compute BioCLIP embeddings for all reference images and cache them."""
        if not REFERENCE_DIR.exists():
            logger.info("No reference image directory found. Using text-only fallback.")
            return

        all_embeddings = []
        all_species_ids = []

        for species_key in ANILAO_SPECIES:
            species_dir = REFERENCE_DIR / species_key
            if not species_dir.exists():
                continue

            image_paths = sorted(
                list(species_dir.glob("*.jpg"))
                + list(species_dir.glob("*.jpeg"))
                + list(species_dir.glob("*.png"))
            )

            if not image_paths:
                continue

            # Batch encode reference images
            tensors = []
            for img_path in image_paths:
                try:
                    pil_img = Image.open(img_path).convert("RGB")
                    tensor = self.preprocess(pil_img)
                    tensors.append(tensor)
                    all_species_ids.append(species_key)
                except Exception as e:
                    logger.warning(f"Failed to load reference image {img_path}: {e}")

            if tensors:
                batch = torch.stack(tensors).to(self.device)
                with torch.no_grad():
                    features = self.model.encode_image(batch)
                    features = features / features.norm(dim=-1, keepdim=True)
                    all_embeddings.append(features)

        if all_embeddings:
            self.ref_embeddings = torch.cat(all_embeddings, dim=0)
            self.ref_species_ids = all_species_ids

            # Cache to disk
            try:
                cache = {
                    "embeddings": self.ref_embeddings.cpu(),
                    "species_ids": self.ref_species_ids,
                }
                EMBEDDINGS_CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)
                torch.save(cache, EMBEDDINGS_CACHE_FILE)
                logger.info(
                    f"Computed and cached {len(self.ref_species_ids)} reference embeddings "
                    f"for {len(set(self.ref_species_ids))} species"
                )
            except Exception as e:
                logger.warning(f"Failed to cache embeddings: {e}")
        else:
            logger.info("No reference images found. Using text-only fallback.")

    def _build_label_index(self) -> None:
        """Precompute text embeddings for fallback classification."""
        self.species_keys: list[str] = []
        self.all_labels: list[str] = []
        self.label_to_species: dict[int, str] = {}

        for species_id, info in ANILAO_SPECIES.items():
            self.species_keys.append(species_id)
            for label in info["clip_labels"]:
                idx = len(self.all_labels)
                self.all_labels.append(label)
                self.label_to_species[idx] = species_id

        # Add background labels
        self.background_start_idx = len(self.all_labels)
        for label in BACKGROUND_LABELS:
            self.all_labels.append(label)

        # Tokenize and encode all labels
        with torch.no_grad():
            tokens = self.tokenizer(self.all_labels).to(self.device)
            self.text_features = self.model.encode_text(tokens)
            self.text_features = self.text_features / self.text_features.norm(dim=-1, keepdim=True)

    def _encode_image(self, image_crop: np.ndarray) -> torch.Tensor | None:
        """Encode a single image crop to a BioCLIP embedding.

        Args:
            image_crop: BGR image crop from OpenCV.

        Returns:
            Normalized embedding tensor, or None if invalid.
        """
        if image_crop.size == 0 or image_crop.shape[0] < 10 or image_crop.shape[1] < 10:
            return None

        rgb = cv2.cvtColor(image_crop, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(rgb)
        image_tensor = self.preprocess(pil_image).unsqueeze(0).to(self.device)

        with torch.no_grad():
            features = self.model.encode_image(image_tensor)
            features = features / features.norm(dim=-1, keepdim=True)

        return features

    def _classify_knn(self, image_features: torch.Tensor, k: int = KNN_K) -> list[dict]:
        """Classify using k-NN against reference image embeddings.

        Args:
            image_features: Normalized BioCLIP embedding of the detection crop.
            k: Number of nearest neighbors.

        Returns:
            List of classification results, or empty if no match.
        """
        if self.ref_embeddings is None or len(self.ref_species_ids) == 0:
            return []

        # Cosine similarity against all reference images
        similarities = (image_features @ self.ref_embeddings.T).squeeze(0)
        similarities = similarities.cpu().numpy()

        # Get top-k nearest neighbors
        actual_k = min(k, len(similarities))
        top_k_indices = np.argsort(similarities)[-actual_k:][::-1]
        top_k_scores = similarities[top_k_indices]
        top_k_species = [self.ref_species_ids[i] for i in top_k_indices]

        # Weighted voting: each neighbor votes for its species weighted by similarity
        species_votes: dict[str, float] = {}
        species_max_sim: dict[str, float] = {}
        for species_id, score in zip(top_k_species, top_k_scores):
            species_votes[species_id] = species_votes.get(species_id, 0) + float(score)
            species_max_sim[species_id] = max(species_max_sim.get(species_id, 0), float(score))

        # Sort by total vote weight
        sorted_species = sorted(species_votes.items(), key=lambda x: x[1], reverse=True)

        results = []
        for species_id, vote_weight in sorted_species[:3]:
            max_sim = species_max_sim[species_id]

            # Apply rarity-aware threshold
            info = ANILAO_SPECIES[species_id]
            rarity = info.get("rarity", "common")
            threshold = KNN_MIN_SIMILARITY + RARITY_THRESHOLD_BOOST.get(rarity, 0)

            if max_sim < threshold:
                continue

            results.append(
                {
                    "species_id": species_id,
                    "common_name": info["common_name"],
                    "scientific_name": info["scientific_name"],
                    "family": info["family"],
                    "trophic_group": info["trophic_group"],
                    "conservation_status": info["conservation_status"],
                    "clip_score": round(max_sim, 4),
                }
            )

        return results

    def _classify_text(self, image_features: torch.Tensor) -> list[dict]:
        """Fallback: classify using text-image similarity.

        Args:
            image_features: Normalized BioCLIP embedding.

        Returns:
            List of classification results.
        """
        with torch.no_grad():
            similarity = (image_features @ self.text_features.T).squeeze(0)
            similarity = similarity.cpu().numpy()

        # Background filtering
        species_scores = similarity[: self.background_start_idx]
        background_scores = similarity[self.background_start_idx :]

        max_species_score = float(np.max(species_scores)) if len(species_scores) > 0 else 0
        max_background_score = float(np.max(background_scores)) if len(background_scores) > 0 else 0

        if max_background_score > max_species_score + 0.05:
            return []

        # Aggregate per species (max across labels)
        species_scores_agg: dict[str, float] = {}
        for idx in range(self.background_start_idx):
            species_id = self.label_to_species[idx]
            score = float(similarity[idx])
            if species_id not in species_scores_agg:
                species_scores_agg[species_id] = score
            else:
                species_scores_agg[species_id] = max(species_scores_agg[species_id], score)

        sorted_species = sorted(species_scores_agg.items(), key=lambda x: x[1], reverse=True)

        results = []
        for species_id, score in sorted_species[:1]:
            if score < CLIP_CLASSIFICATION_THRESHOLD:
                continue

            # Apply rarity threshold for text mode too
            info = ANILAO_SPECIES[species_id]
            rarity = info.get("rarity", "common")
            boost = RARITY_THRESHOLD_BOOST.get(rarity, 0)
            if score < CLIP_CLASSIFICATION_THRESHOLD + boost:
                continue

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

    def classify(
        self,
        image_crop: np.ndarray,
        top_k: int = 3,
    ) -> list[dict]:
        """Classify a cropped image region into marine species.

        Uses k-NN image matching if reference images are available,
        falls back to text-based classification otherwise.

        Args:
            image_crop: BGR image crop (from OpenCV) of a detected object.
            top_k: Number of top predictions to return.

        Returns:
            List of dicts with species_id, common_name, confidence, etc.
            Returns empty list if the crop is likely background.
        """
        image_features = self._encode_image(image_crop)
        if image_features is None:
            return []

        # Primary: k-NN image matching
        if self.ref_embeddings is not None:
            results = self._classify_knn(image_features, k=KNN_K)
            if results:
                return results[:top_k]

        # Fallback: text-based classification
        return self._classify_text(image_features)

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

        # Filter out empty/tiny crops and prepare tensors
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

        results: list[list[dict]] = [[] for _ in range(len(image_crops))]

        if not valid_tensors:
            return results

        # Batch encode all crops
        batch = torch.stack(valid_tensors).to(self.device)
        with torch.no_grad():
            image_features = self.model.encode_image(batch)
            image_features = image_features / image_features.norm(dim=-1, keepdim=True)

        # Classify each crop
        for batch_idx, orig_idx in enumerate(valid_indices):
            features = image_features[batch_idx : batch_idx + 1]

            # Primary: k-NN
            if self.ref_embeddings is not None:
                knn_results = self._classify_knn(features, k=KNN_K)
                if knn_results:
                    results[orig_idx] = knn_results[:1]
                    continue

            # Fallback: text-based
            text_results = self._classify_text(features)
            if text_results:
                results[orig_idx] = text_results[:1]

        return results

    def rebuild_embeddings(self) -> None:
        """Force rebuild of reference image embeddings (e.g., after adding new images)."""
        if EMBEDDINGS_CACHE_FILE.exists():
            EMBEDDINGS_CACHE_FILE.unlink()
        self._compute_reference_embeddings()
