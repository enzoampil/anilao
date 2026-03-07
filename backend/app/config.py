"""Application configuration."""

from pathlib import Path

# Base paths
PROJECT_ROOT = Path(__file__).parent.parent.parent
DATA_DIR = PROJECT_ROOT / "data"
UPLOAD_DIR = DATA_DIR / "uploads"
OUTPUT_DIR = DATA_DIR / "outputs"
MODEL_DIR = DATA_DIR / "models"

# Ensure directories exist
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)

# Video processing settings
MAX_UPLOAD_SIZE_MB = 500
ALLOWED_VIDEO_EXTENSIONS = {".mov", ".mp4", ".avi", ".mkv", ".webm"}
FRAME_SAMPLE_RATE = 5  # Process every Nth frame (30fps / 5 = 6 frames/sec)

# Detection settings
CONFIDENCE_THRESHOLD = 0.20
IOU_THRESHOLD = 0.45
MIN_DETECTION_AREA_PX = 600  # Ignore tiny detections (noise); ~25x25px minimum

# YOLO model - FathomNet Megalodon (YOLOv8x trained on marine data)
YOLO_MODEL_NAME = "mbari-megalodon-yolov8x.pt"
YOLO_MODEL_FALLBACK = "yolov8n.pt"  # Fallback if Megalodon not downloaded

# CLIP model for species classification
CLIP_MODEL_NAME = "ViT-B-32"
CLIP_PRETRAINED = "openai"
CLIP_CLASSIFICATION_THRESHOLD = 0.15  # Minimum CLIP similarity score

# --- Anilao Reef Species Catalog ---
# Based on marine biodiversity surveys of Anilao, Batangas (Coral Triangle)
# Each species includes: common name, scientific name, trophic group,
# conservation status, and visual description for CLIP matching.

ANILAO_SPECIES = {
    # --- Reef Fish (Pomacentridae - Damselfish/Clownfish) ---
    # CLIP prompts rewritten for small-crop robustness: use simple visual
    # descriptions that work at 50-200px crop sizes, not detailed features
    # only visible in macro photography.
    "clarks_anemonefish": {
        "common_name": "Clark's Anemonefish",
        "scientific_name": "Amphiprion clarkii",
        "family": "Pomacentridae",
        "trophic_group": "omnivore",
        "trophic_level": 2.5,
        "conservation_status": "LC",
        "color": (255, 140, 0),
        "clip_labels": [
            "an orange and black clownfish underwater",
            "a small orange anemonefish near an anemone",
            "underwater photo of a clownfish on a tropical reef",
        ],
    },
    "false_clown_anemonefish": {
        "common_name": "False Clown Anemonefish",
        "scientific_name": "Amphiprion ocellaris",
        "family": "Pomacentridae",
        "trophic_group": "omnivore",
        "trophic_level": 2.5,
        "conservation_status": "LC",
        "color": (255, 100, 0),
        "clip_labels": [
            "a bright orange clownfish on a coral reef",
            "a small orange and white tropical fish underwater",
            "underwater photo of a Nemo clownfish",
        ],
    },
    "threespot_dascyllus": {
        "common_name": "Threespot Dascyllus",
        "scientific_name": "Dascyllus trimaculatus",
        "family": "Pomacentridae",
        "trophic_group": "omnivore",
        "trophic_level": 2.7,
        "conservation_status": "LC",
        "color": (80, 80, 80),
        "clip_labels": [
            "a small dark damselfish on a coral reef",
            "a small black and white reef fish underwater",
            "underwater photo of a dark damselfish near coral",
        ],
    },
    "bluegreen_chromis": {
        "common_name": "Bluegreen Chromis",
        "scientific_name": "Chromis viridis",
        "family": "Pomacentridae",
        "trophic_group": "planktivore",
        "trophic_level": 2.2,
        "conservation_status": "LC",
        "color": (0, 200, 150),
        "clip_labels": [
            "a small green fish on a coral reef",
            "a tiny blue-green reef fish underwater",
            "underwater photo of small green chromis fish",
        ],
    },
    "sergeant_major": {
        "common_name": "Sergeant Major",
        "scientific_name": "Abudefduf saxatilis",
        "family": "Pomacentridae",
        "trophic_group": "omnivore",
        "trophic_level": 2.5,
        "conservation_status": "LC",
        "color": (255, 255, 100),
        "clip_labels": [
            "a yellow fish with dark vertical bars underwater",
            "a small striped damselfish on a coral reef",
            "underwater photo of a sergeant major fish",
        ],
    },
    # --- Wrasses (Labridae) ---
    "sixbar_wrasse": {
        "common_name": "Six-bar Wrasse",
        "scientific_name": "Thalassoma hardwicke",
        "family": "Labridae",
        "trophic_group": "carnivore",
        "trophic_level": 3.4,
        "conservation_status": "LC",
        "color": (0, 180, 220),
        "clip_labels": [
            "a colorful wrasse fish on a coral reef",
            "a blue and green tropical wrasse underwater",
            "underwater photo of a wrasse swimming over coral",
        ],
    },
    # --- Butterflyfish (Chaetodontidae) ---
    "bannerfish": {
        "common_name": "Longfin Bannerfish",
        "scientific_name": "Heniochus acuminatus",
        "family": "Chaetodontidae",
        "trophic_group": "omnivore",
        "trophic_level": 3.0,
        "conservation_status": "LC",
        "color": (255, 255, 255),
        "clip_labels": [
            "a black and white bannerfish underwater",
            "a tall tropical fish with a long dorsal fin",
            "underwater photo of a bannerfish on coral reef",
        ],
    },
    "butterflyfish": {
        "common_name": "Butterflyfish",
        "scientific_name": "Chaetodon spp.",
        "family": "Chaetodontidae",
        "trophic_group": "omnivore",
        "trophic_level": 3.0,
        "conservation_status": "LC",
        "color": (255, 230, 0),
        "clip_labels": [
            "a small yellow butterflyfish underwater",
            "a flat round yellow tropical fish on a reef",
            "underwater photo of a butterflyfish near coral",
        ],
    },
    # --- Moorish Idol ---
    "moorish_idol": {
        "common_name": "Moorish Idol",
        "scientific_name": "Zanclus cornutus",
        "family": "Zanclidae",
        "trophic_group": "omnivore",
        "trophic_level": 2.8,
        "conservation_status": "LC",
        "color": (255, 215, 0),
        "clip_labels": [
            "a Moorish idol fish underwater on a reef",
            "a black white and yellow striped tropical fish",
            "underwater photo of a Moorish idol",
        ],
    },
    # --- Parrotfish (Scaridae) ---
    "parrotfish": {
        "common_name": "Parrotfish",
        "scientific_name": "Scarus spp.",
        "family": "Scaridae",
        "trophic_group": "herbivore",
        "trophic_level": 2.0,
        "conservation_status": "LC",
        "color": (0, 200, 100),
        "clip_labels": [
            "a large colorful parrotfish on a coral reef",
            "a green or blue parrotfish underwater",
            "underwater photo of a parrotfish near coral",
        ],
    },
    # --- Fusiliers (Caesionidae) ---
    "fusilier": {
        "common_name": "Yellowtail Fusilier",
        "scientific_name": "Caesio cuning",
        "family": "Caesionidae",
        "trophic_group": "planktivore",
        "trophic_level": 3.4,
        "conservation_status": "LC",
        "color": (100, 150, 255),
        "clip_labels": [
            "blue and yellow fusilier fish underwater",
            "a sleek blue schooling fish on a reef",
            "underwater photo of fusilier fish swimming",
        ],
    },
    # --- Lionfish (Scorpaenidae) ---
    "lionfish": {
        "common_name": "Lionfish",
        "scientific_name": "Pterois volitans",
        "family": "Scorpaenidae",
        "trophic_group": "carnivore",
        "trophic_level": 4.0,
        "conservation_status": "LC",
        "color": (200, 50, 50),
        "clip_labels": [
            "a lionfish with fan-like fins underwater",
            "a red and white striped lionfish on a reef",
            "underwater photo of a venomous lionfish",
        ],
    },
    # --- Triggerfish (Balistidae) ---
    "triggerfish": {
        "common_name": "Triggerfish",
        "scientific_name": "Balistoides viridescens",
        "family": "Balistidae",
        "trophic_group": "carnivore",
        "trophic_level": 3.3,
        "conservation_status": "LC",
        "color": (100, 130, 80),
        "clip_labels": [
            "a large triggerfish on a coral reef",
            "a stocky patterned triggerfish underwater",
            "underwater photo of a titan triggerfish",
        ],
    },
    # --- Groupers (Serranidae) ---
    "grouper": {
        "common_name": "Grouper",
        "scientific_name": "Epinephelus spp.",
        "family": "Serranidae",
        "trophic_group": "carnivore",
        "trophic_level": 3.8,
        "conservation_status": "VU",
        "color": (139, 90, 43),
        "clip_labels": [
            "a large brown grouper fish on a reef",
            "a spotted grouper resting near coral underwater",
            "underwater photo of a grouper fish",
        ],
    },
    # --- Sweetlips (Haemulidae) ---
    "sweetlips": {
        "common_name": "Sweetlips",
        "scientific_name": "Plectorhinchus spp.",
        "family": "Haemulidae",
        "trophic_group": "carnivore",
        "trophic_level": 3.5,
        "conservation_status": "LC",
        "color": (180, 180, 100),
        "clip_labels": [
            "a spotted sweetlips fish on a coral reef",
            "a large thick-lipped spotted fish underwater",
            "underwater photo of a sweetlips reef fish",
        ],
    },
    # --- Rays ---
    "bluespotted_ray": {
        "common_name": "Blue-spotted Stingray",
        "scientific_name": "Neotrygon kuhlii",
        "family": "Dasyatidae",
        "trophic_group": "carnivore",
        "trophic_level": 3.5,
        "conservation_status": "NT",
        "color": (70, 130, 180),
        "clip_labels": [
            "a flat stingray on the ocean floor",
            "a blue-spotted ray resting on sand underwater",
            "underwater photo of a stingray near coral",
        ],
    },
    # --- Sea Turtles ---
    "sea_turtle": {
        "common_name": "Hawksbill Sea Turtle",
        "scientific_name": "Eretmochelys imbricata",
        "family": "Cheloniidae",
        "trophic_group": "omnivore",
        "trophic_level": 2.5,
        "conservation_status": "CR",
        "color": (0, 128, 128),
        "clip_labels": [
            "a sea turtle swimming underwater",
            "a turtle on a coral reef underwater",
            "underwater photo of a sea turtle",
        ],
    },
    # --- Nudibranchs ---
    "nudibranch": {
        "common_name": "Nudibranch",
        "scientific_name": "Nudibranchia spp.",
        "family": "Nudibranchia",
        "trophic_group": "carnivore",
        "trophic_level": 2.5,
        "conservation_status": "LC",
        "color": (255, 0, 255),
        "clip_labels": [
            "a colorful nudibranch sea slug underwater",
            "a bright small slug on a coral reef",
            "underwater macro photo of a nudibranch",
        ],
    },
    # --- Non-Fish: Coral and Substrate ---
    "hard_coral": {
        "common_name": "Hard Coral",
        "scientific_name": "Scleractinia spp.",
        "family": "Scleractinia",
        "trophic_group": "autotroph",
        "trophic_level": 1.0,
        "conservation_status": "VU",
        "color": (255, 180, 100),
        "clip_labels": [
            "hard coral formation on tropical reef underwater",
            "branching or massive stony coral colony",
            "Scleractinia reef-building coral structure",
        ],
    },
    "soft_coral": {
        "common_name": "Soft Coral",
        "scientific_name": "Alcyonacea spp.",
        "family": "Alcyonacea",
        "trophic_group": "autotroph",
        "trophic_level": 1.0,
        "conservation_status": "LC",
        "color": (200, 100, 200),
        "clip_labels": [
            "soft coral swaying in ocean current underwater",
            "colorful soft coral with polyps extended on reef",
            "Alcyonacea gorgonian soft coral colony",
        ],
    },
    "sea_anemone": {
        "common_name": "Sea Anemone",
        "scientific_name": "Actiniaria spp.",
        "family": "Actiniaria",
        "trophic_group": "carnivore",
        "trophic_level": 2.0,
        "conservation_status": "LC",
        "color": (180, 80, 180),
        "clip_labels": [
            "a sea anemone with tentacles on coral reef",
            "large carpet anemone with clownfish underwater",
            "Actiniaria sea anemone tentacles extended",
        ],
    },
    # --- Catch-all for unidentified organisms ---
    "unidentified_fish": {
        "common_name": "Unidentified Fish",
        "scientific_name": "Actinopterygii",
        "family": "Unknown",
        "trophic_group": "unknown",
        "trophic_level": 2.5,
        "conservation_status": "NE",
        "color": (180, 180, 180),
        "clip_labels": [
            "a fish swimming on a coral reef underwater",
            "a tropical reef fish in the ocean",
            "underwater photo of a fish near coral",
            "a marine fish on an underwater reef",
            "fish visible in underwater reef footage",
        ],
    },
    "unidentified_invertebrate": {
        "common_name": "Unidentified Invertebrate",
        "scientific_name": "Invertebrata",
        "family": "Unknown",
        "trophic_group": "unknown",
        "trophic_level": 2.0,
        "conservation_status": "NE",
        "color": (150, 150, 150),
        "clip_labels": [
            "a marine invertebrate on an underwater reef",
            "a sea creature on coral underwater",
            "underwater photo of a reef invertebrate",
        ],
    },
}

# Background/non-organism labels for CLIP to filter out false positives.
# Kept conservative -- removed "open water" and "blurry background" labels
# that were too aggressively matching small fish crops in blue water.
BACKGROUND_LABELS = [
    "a scuba diver or snorkeler underwater",
    "underwater camera equipment or housing",
    "sandy ocean bottom with no animals or fish",
    "water surface seen from below with waves and light",
]

# Population estimation settings
ESTIMATED_FOV_AREA_SQ_METERS = 4.0  # ~2m x 2m visible area at typical snorkel depth

# IUCN conservation status labels
IUCN_STATUS = {
    "CR": "Critically Endangered",
    "EN": "Endangered",
    "VU": "Vulnerable",
    "NT": "Near Threatened",
    "LC": "Least Concern",
    "NE": "Not Evaluated",
}

# Trophic group colors for visualization
TROPHIC_COLORS = {
    "autotroph": (50, 200, 50),
    "herbivore": (100, 255, 100),
    "planktivore": (100, 200, 255),
    "omnivore": (255, 200, 50),
    "carnivore": (255, 80, 80),
    "unknown": (180, 180, 180),
}
