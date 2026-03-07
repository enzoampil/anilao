#!/usr/bin/env python3
"""
Download reference images from iNaturalist for k-NN species classification.

Uses the iNaturalist API to fetch research-grade observation photos for each
species in the Anilao reef catalog. Images are saved to data/reference_images/
organized by species key.

Usage:
    python scripts/download_reference_images.py
    python scripts/download_reference_images.py --per-species 30
    python scripts/download_reference_images.py --species clarks_anemonefish lionfish
"""

import argparse
import logging
import sys
import time
from pathlib import Path

import requests

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))
from backend.app.config import ANILAO_SPECIES, REFERENCE_DIR, REFERENCE_IMAGES_PER_SPECIES

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

INAT_API_BASE = "https://api.inaturalist.org/v1"

# Rate limiting: iNaturalist asks for max 60 requests/minute
REQUEST_DELAY = 1.0  # seconds between API calls


def fetch_observation_photos(
    taxon_id: int,
    per_page: int = 30,
    page: int = 1,
    quality_grade: str = "research",
) -> list[dict]:
    """Fetch observation photos from iNaturalist API.

    Args:
        taxon_id: iNaturalist taxon ID for the species.
        per_page: Number of observations to fetch.
        quality_grade: Filter by quality grade (research, needs_id, casual).

    Returns:
        List of dicts with photo URLs and metadata.
    """
    url = f"{INAT_API_BASE}/observations"
    params = {
        "taxon_id": taxon_id,
        "quality_grade": quality_grade,
        "photos": "true",
        "per_page": per_page,
        "page": page,
        "order": "desc",
        "order_by": "votes",  # highest-quality photos first
        "locale": "en",
    }

    try:
        resp = requests.get(url, params=params, timeout=30)
        resp.raise_for_status()
        data = resp.json()
    except requests.RequestException as e:
        logger.error(f"API request failed for taxon {taxon_id}: {e}")
        return []

    photos = []
    for obs in data.get("results", []):
        for photo in obs.get("photos", []):
            # Get medium-sized photo (500px wide) - good for CLIP embedding
            photo_url = photo.get("url", "")
            if photo_url:
                # iNaturalist URL format: replace "square" with "medium"
                medium_url = photo_url.replace("/square.", "/medium.")
                photos.append(
                    {
                        "url": medium_url,
                        "photo_id": photo.get("id"),
                        "attribution": photo.get("attribution", ""),
                        "observation_id": obs.get("id"),
                    }
                )

    return photos


def resolve_taxon_id(species_key: str, species_info: dict) -> int | None:
    """Resolve iNaturalist taxon ID from scientific name.

    Uses exact scientific-name matching first, then falls back to best search result.
    This avoids stale/incorrect hardcoded IDs.
    """
    scientific_name = species_info.get("scientific_name", "").replace(" spp.", "").strip()
    if not scientific_name:
        return species_info.get("inat_taxon_id")

    try:
        resp = requests.get(
            f"{INAT_API_BASE}/taxa",
            params={"q": scientific_name, "per_page": 10},
            timeout=30,
        )
        resp.raise_for_status()
        results = resp.json().get("results", [])
    except requests.RequestException as e:
        logger.warning(f"  Taxon lookup failed for {species_key}: {e}")
        return species_info.get("inat_taxon_id")

    if not results:
        return species_info.get("inat_taxon_id")

    # Prefer exact scientific-name match
    exact = [r for r in results if r.get("name", "").lower() == scientific_name.lower()]
    if exact:
        return int(exact[0]["id"])

    # Otherwise use current configured ID if present in candidates
    configured = species_info.get("inat_taxon_id")
    if configured is not None:
        for r in results:
            if int(r.get("id", -1)) == int(configured):
                return int(configured)

    # Fallback to highest-observation candidate
    results_sorted = sorted(results, key=lambda r: r.get("observations_count", 0), reverse=True)
    return int(results_sorted[0]["id"])


def download_image(url: str, save_path: Path) -> bool:
    """Download a single image from URL.

    Args:
        url: Image URL to download.
        save_path: Local path to save the image.

    Returns:
        True if download succeeded.
    """
    try:
        resp = requests.get(url, timeout=30)
        resp.raise_for_status()

        # Verify it's actually an image
        content_type = resp.headers.get("content-type", "")
        if "image" not in content_type:
            logger.warning(f"Non-image content type: {content_type} for {url}")
            return False

        save_path.write_bytes(resp.content)
        return True
    except requests.RequestException as e:
        logger.warning(f"Download failed: {url} - {e}")
        return False


def download_species_references(
    species_key: str,
    species_info: dict,
    target_count: int = REFERENCE_IMAGES_PER_SPECIES,
) -> int:
    """Download reference images for a single species.

    Args:
        species_key: Species identifier (e.g., "clarks_anemonefish").
        species_info: Species config dict from ANILAO_SPECIES.
        target_count: Number of images to download.

    Returns:
        Number of images successfully downloaded.
    """
    taxon_id = resolve_taxon_id(species_key, species_info)
    if taxon_id is None:
        logger.info(f"  Skipping {species_key}: no iNaturalist taxon ID")
        return 0

    species_dir = REFERENCE_DIR / species_key
    species_dir.mkdir(parents=True, exist_ok=True)

    # Check how many we already have
    existing = list(species_dir.glob("*.jpg")) + list(species_dir.glob("*.jpeg"))
    if len(existing) >= target_count:
        logger.info(
            f"  {species_key}: already have {len(existing)}/{target_count} images, skipping"
        )
        return len(existing)

    needed = target_count - len(existing)
    logger.info(
        f"  {species_key} (taxon {taxon_id}): need {needed} more images ({len(existing)} existing)"
    )

    # Fetch pages until we have enough candidate photos.
    photos = []
    page = 1
    while len(photos) < needed * 2 and page <= 5:
        page_photos = fetch_observation_photos(
            taxon_id,
            per_page=min(max(needed, 20), 100),
            page=page,
            quality_grade="research",
        )
        photos.extend(page_photos)
        time.sleep(REQUEST_DELAY)
        if not page_photos:
            break
        page += 1

    # If research-grade is sparse, widen to needs_id.
    if len(photos) < needed:
        page = 1
        while len(photos) < needed * 2 and page <= 3:
            page_photos = fetch_observation_photos(
                taxon_id,
                per_page=min(max(needed, 20), 100),
                page=page,
                quality_grade="needs_id",
            )
            photos.extend(page_photos)
            time.sleep(REQUEST_DELAY)
            if not page_photos:
                break
            page += 1

    if not photos:
        logger.warning(f"  No photos found for {species_key} (taxon {taxon_id})")
        return len(existing)

    downloaded = 0
    seen_photo_ids: set[int] = set()
    for photo in photos:
        if len(existing) + downloaded >= target_count:
            break

        photo_id = photo["photo_id"]
        if photo_id in seen_photo_ids:
            continue
        seen_photo_ids.add(photo_id)
        save_path = species_dir / f"inat_{photo_id}.jpg"

        if save_path.exists():
            continue

        if download_image(photo["url"], save_path):
            downloaded += 1
        time.sleep(0.3)  # Be polite to iNaturalist servers

    total = len(existing) + downloaded
    logger.info(f"  {species_key}: {total}/{target_count} images (downloaded {downloaded} new)")
    return total


def main():
    parser = argparse.ArgumentParser(description="Download iNaturalist reference images")
    parser.add_argument(
        "--per-species",
        type=int,
        default=REFERENCE_IMAGES_PER_SPECIES,
        help=f"Images per species (default: {REFERENCE_IMAGES_PER_SPECIES})",
    )
    parser.add_argument(
        "--species",
        nargs="*",
        help="Only download for specific species keys",
    )
    args = parser.parse_args()

    logger.info(f"Reference image directory: {REFERENCE_DIR}")
    logger.info(f"Target: {args.per_species} images per species")

    species_to_download = {}
    for key, info in ANILAO_SPECIES.items():
        if args.species and key not in args.species:
            continue
        if info.get("inat_taxon_id") is not None:
            species_to_download[key] = info

    logger.info(f"Species to download: {len(species_to_download)}")
    print()

    total_images = 0
    for key, info in species_to_download.items():
        count = download_species_references(key, info, target_count=args.per_species)
        total_images += count

    print()
    logger.info(f"Done! Total reference images: {total_images}")
    logger.info(f"Location: {REFERENCE_DIR}")


if __name__ == "__main__":
    main()
