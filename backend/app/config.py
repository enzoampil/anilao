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
MIN_DETECTION_AREA_PX = 400  # Ignore tiny detections (noise)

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
    "clarks_anemonefish": {
        "common_name": "Clark's Anemonefish",
        "scientific_name": "Amphiprion clarkii",
        "family": "Pomacentridae",
        "trophic_group": "omnivore",
        "trophic_level": 2.5,
        "conservation_status": "LC",  # IUCN Least Concern
        "color": (255, 140, 0),  # Orange
        "clip_labels": [
            "a clownfish with orange and black stripes on a coral reef",
            "an anemonefish with yellow tail near sea anemone",
            "Clark's anemonefish orange black striped tropical fish",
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
            "a bright orange clownfish with white stripes underwater",
            "Nemo fish orange with three white bands on coral reef",
            "Amphiprion ocellaris clownfish anemonefish",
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
            "a small black and white damselfish with spots underwater",
            "dark damselfish with three white spots on coral reef",
            "Dascyllus trimaculatus threespot damselfish",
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
            "a small bright green fish in a school on coral reef",
            "school of small blue-green chromis fish underwater",
            "Chromis viridis green reef fish schooling",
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
            "a yellow and black striped sergeant major fish",
            "damselfish with vertical black bars on yellow body",
            "Abudefduf saxatilis sergeant major reef fish",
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
            "a colorful wrasse with blue and green bars underwater",
            "tropical wrasse fish with vertical bars on coral reef",
            "Thalassoma hardwicke sixbar wrasse",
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
            "a black and white butterflyfish with long dorsal fin",
            "bannerfish with elongated white dorsal pennant underwater",
            "Heniochus acuminatus Moorish idol shaped fish",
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
            "a yellow butterflyfish with black eye stripe underwater",
            "small flat disc-shaped yellow tropical fish on coral",
            "Chaetodon butterflyfish coral reef",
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
            "a Moorish idol with black white and yellow stripes",
            "elongated snout fish with trailing dorsal filament",
            "Zanclus cornutus Moorish idol tropical reef fish",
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
            "a colorful parrotfish with beak-like mouth on reef",
            "large green or blue parrotfish grazing on coral",
            "Scarus parrotfish tropical reef herbivore",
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
            "a school of blue fusilier fish with yellow tails",
            "streamlined blue and yellow schooling fish underwater",
            "Caesio cuning yellowtail fusilier school",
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
            "a lionfish with striped fan-like pectoral fins underwater",
            "venomous lionfish with red and white stripes on reef",
            "Pterois volitans lionfish ornate spiny fins",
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
            "a large triggerfish with bold markings on coral reef",
            "titan triggerfish with patterned body underwater",
            "Balistoides viridescens titan triggerfish",
        ],
    },
    # --- Groupers (Serranidae) ---
    "grouper": {
        "common_name": "Grouper",
        "scientific_name": "Epinephelus spp.",
        "family": "Serranidae",
        "trophic_group": "carnivore",
        "trophic_level": 3.8,
        "conservation_status": "VU",  # Many species vulnerable
        "color": (139, 90, 43),
        "clip_labels": [
            "a large grouper fish resting near coral reef",
            "brown or spotted grouper with large mouth underwater",
            "Epinephelus grouper reef predator",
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
            "a sweetlips fish with spotted pattern on coral reef",
            "large thick-lipped fish with polka dots underwater",
            "Plectorhinchus sweetlips spotted reef fish",
        ],
    },
    # --- Rays ---
    "bluespotted_ray": {
        "common_name": "Blue-spotted Stingray",
        "scientific_name": "Neotrygon kuhlii",
        "family": "Dasyatidae",
        "trophic_group": "carnivore",
        "trophic_level": 3.5,
        "conservation_status": "NT",  # Near Threatened
        "color": (70, 130, 180),
        "clip_labels": [
            "a flat stingray with blue spots on sandy bottom",
            "blue-spotted ray resting on ocean floor near coral",
            "Neotrygon kuhlii blue-spotted stingray",
        ],
    },
    # --- Sea Turtles ---
    "sea_turtle": {
        "common_name": "Hawksbill Sea Turtle",
        "scientific_name": "Eretmochelys imbricata",
        "family": "Cheloniidae",
        "trophic_group": "omnivore",
        "trophic_level": 2.5,
        "conservation_status": "CR",  # Critically Endangered
        "color": (0, 128, 128),
        "clip_labels": [
            "a sea turtle swimming over coral reef underwater",
            "hawksbill turtle with patterned shell on reef",
            "Eretmochelys imbricata sea turtle diving",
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
            "a colorful nudibranch sea slug on coral reef",
            "bright colored small sea slug with gills on reef",
            "nudibranch chromodoris underwater macro",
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
            "a small fish swimming on a coral reef underwater",
            "tropical reef fish underwater in the ocean",
            "fish on underwater coral reef",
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
            "a marine invertebrate on underwater reef",
            "sea creature without backbone on coral",
            "underwater invertebrate organism",
        ],
    },
}

# Background/non-organism labels for CLIP to filter out false positives
BACKGROUND_LABELS = [
    "open water with nothing in it",
    "sandy ocean bottom with no animals",
    "blurry underwater background out of focus",
    "a scuba diver or snorkeler underwater",
    "underwater camera equipment or housing",
    "sunlight rays filtering through ocean water",
    "rocky reef substrate with no visible organisms",
    "water surface with waves from below",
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
