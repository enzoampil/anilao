"""Application configuration."""

from pathlib import Path

# Base paths
PROJECT_ROOT = Path(__file__).parent.parent.parent
DATA_DIR = PROJECT_ROOT / "data"
UPLOAD_DIR = DATA_DIR / "uploads"
OUTPUT_DIR = DATA_DIR / "outputs"
MODEL_DIR = DATA_DIR / "models"
REFERENCE_DIR = DATA_DIR / "reference_images"

# Ensure directories exist
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)
REFERENCE_DIR.mkdir(parents=True, exist_ok=True)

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

# --- BioCLIP 2 for species classification ---
# BioCLIP 2 (ViT-L/14) trained on TreeOfLife-200M (214M biology images, 952K taxa).
# Outperforms standard CLIP by ~18% absolute on species classification.
# FishNet benchmark: 39.8% vs CLIP's 27.9%.
CLIP_MODEL_NAME = "hf-hub:imageomics/bioclip-2"
CLIP_PRETRAINED = None  # weights included in HF hub model
CLIP_CLASSIFICATION_THRESHOLD = 0.15  # Minimum similarity score

# k-NN reference image classifier settings
KNN_K = 5  # Number of nearest neighbors for voting
KNN_MIN_SIMILARITY = 0.55  # Minimum cosine similarity to accept a classification
EMBEDDINGS_CACHE_FILE = REFERENCE_DIR / "embeddings_cache.pt"
REFERENCE_IMAGES_PER_SPECIES = 20  # Target number of reference images per species

# --- Anilao Reef Species Catalog ---
# Comprehensive catalog of 31 species based on marine biodiversity surveys of
# Anilao, Batangas (Verde Island Passage, Coral Triangle). Validated against
# dive reports, species checklists, and marine survey literature.
#
# Each species includes:
#   - Taxonomy: common name, scientific name, family
#   - Ecology: trophic group, trophic level, IUCN conservation status
#   - Classification: CLIP text labels (fallback), iNaturalist taxon ID
#   - Display: annotation color
#   - Rarity: "common", "uncommon", or "rare" at Vivere Azure shore reef
#
# Rarity tiers control classification confidence thresholds:
#   common   -> standard threshold (KNN_MIN_SIMILARITY)
#   uncommon -> +0.05 above standard
#   rare     -> +0.10 above standard (reduces false positives)

ANILAO_SPECIES = {
    # =========================================================================
    # REEF FISH - Pomacentridae (Damselfish/Clownfish)
    # =========================================================================
    "clarks_anemonefish": {
        "common_name": "Clark's Anemonefish",
        "scientific_name": "Amphiprion clarkii",
        "family": "Pomacentridae",
        "trophic_group": "omnivore",
        "trophic_level": 2.5,
        "conservation_status": "LC",
        "rarity": "common",
        "color": (255, 140, 0),
        "inat_taxon_id": 48367,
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
        "rarity": "common",
        "color": (255, 100, 0),
        "inat_taxon_id": 48366,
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
        "rarity": "common",
        "color": (80, 80, 80),
        "inat_taxon_id": 97093,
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
        "rarity": "common",
        "color": (0, 200, 150),
        "inat_taxon_id": 97079,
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
        "rarity": "common",
        "color": (255, 255, 100),
        "inat_taxon_id": 48343,
        "clip_labels": [
            "a yellow fish with dark vertical bars underwater",
            "a small striped damselfish on a coral reef",
            "underwater photo of a sergeant major fish",
        ],
    },
    # =========================================================================
    # REEF FISH - Labridae (Wrasses)
    # =========================================================================
    "sixbar_wrasse": {
        "common_name": "Six-bar Wrasse",
        "scientific_name": "Thalassoma hardwicke",
        "family": "Labridae",
        "trophic_group": "carnivore",
        "trophic_level": 3.4,
        "conservation_status": "LC",
        "rarity": "common",
        "color": (0, 180, 220),
        "inat_taxon_id": 97474,
        "clip_labels": [
            "a colorful wrasse fish on a coral reef",
            "a blue and green tropical wrasse underwater",
            "underwater photo of a wrasse swimming over coral",
        ],
    },
    # =========================================================================
    # REEF FISH - Chaetodontidae (Butterflyfish/Bannerfish)
    # =========================================================================
    "bannerfish": {
        "common_name": "Longfin Bannerfish",
        "scientific_name": "Heniochus acuminatus",
        "family": "Chaetodontidae",
        "trophic_group": "omnivore",
        "trophic_level": 3.0,
        "conservation_status": "LC",
        "rarity": "common",
        "color": (255, 255, 255),
        "inat_taxon_id": 97032,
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
        "rarity": "common",
        "color": (255, 230, 0),
        "inat_taxon_id": 47680,  # genus Chaetodon
        "clip_labels": [
            "a small yellow butterflyfish underwater",
            "a flat round yellow tropical fish on a reef",
            "underwater photo of a butterflyfish near coral",
        ],
    },
    # =========================================================================
    # REEF FISH - Zanclidae (Moorish Idol)
    # =========================================================================
    "moorish_idol": {
        "common_name": "Moorish Idol",
        "scientific_name": "Zanclus cornutus",
        "family": "Zanclidae",
        "trophic_group": "omnivore",
        "trophic_level": 2.8,
        "conservation_status": "LC",
        "rarity": "common",
        "color": (255, 215, 0),
        "inat_taxon_id": 48327,
        "clip_labels": [
            "a Moorish idol fish underwater on a reef",
            "a black white and yellow striped tropical fish",
            "underwater photo of a Moorish idol",
        ],
    },
    # =========================================================================
    # REEF FISH - Scaridae (Parrotfish)
    # =========================================================================
    "parrotfish": {
        "common_name": "Parrotfish",
        "scientific_name": "Scarus spp.",
        "family": "Scaridae",
        "trophic_group": "herbivore",
        "trophic_level": 2.0,
        "conservation_status": "LC",
        "rarity": "common",
        "color": (0, 200, 100),
        "inat_taxon_id": 47691,  # family Scaridae
        "clip_labels": [
            "a large colorful parrotfish on a coral reef",
            "a green or blue parrotfish underwater",
            "underwater photo of a parrotfish near coral",
        ],
    },
    # =========================================================================
    # REEF FISH - Caesionidae (Fusiliers)
    # =========================================================================
    "fusilier": {
        "common_name": "Yellowtail Fusilier",
        "scientific_name": "Caesio cuning",
        "family": "Caesionidae",
        "trophic_group": "planktivore",
        "trophic_level": 3.4,
        "conservation_status": "LC",
        "rarity": "common",
        "color": (100, 150, 255),
        "inat_taxon_id": 310958,
        "clip_labels": [
            "blue and yellow fusilier fish underwater",
            "a sleek blue schooling fish on a reef",
            "underwater photo of fusilier fish swimming",
        ],
    },
    # =========================================================================
    # REEF FISH - Scorpaenidae (Lionfish/Scorpionfish)
    # =========================================================================
    "lionfish": {
        "common_name": "Lionfish",
        "scientific_name": "Pterois volitans",
        "family": "Scorpaenidae",
        "trophic_group": "carnivore",
        "trophic_level": 4.0,
        "conservation_status": "LC",
        "rarity": "common",
        "color": (200, 50, 50),
        "inat_taxon_id": 97247,
        "clip_labels": [
            "a lionfish with fan-like fins underwater",
            "a red and white striped lionfish on a reef",
            "underwater photo of a venomous lionfish",
        ],
    },
    "scorpionfish": {
        "common_name": "Scorpionfish",
        "scientific_name": "Scorpaenopsis spp.",
        "family": "Scorpaenidae",
        "trophic_group": "carnivore",
        "trophic_level": 4.0,
        "conservation_status": "LC",
        "rarity": "common",
        "color": (160, 60, 60),
        "inat_taxon_id": 47651,  # family Scorpaenidae
        "clip_labels": [
            "a camouflaged scorpionfish on coral reef",
            "a bumpy textured scorpionfish resting on rocks",
            "underwater photo of a well-camouflaged scorpionfish",
        ],
    },
    # =========================================================================
    # REEF FISH - Balistidae (Triggerfish)
    # =========================================================================
    "triggerfish": {
        "common_name": "Triggerfish",
        "scientific_name": "Balistoides viridescens",
        "family": "Balistidae",
        "trophic_group": "carnivore",
        "trophic_level": 3.3,
        "conservation_status": "LC",
        "rarity": "uncommon",
        "color": (100, 130, 80),
        "inat_taxon_id": 48318,
        "clip_labels": [
            "a large triggerfish on a coral reef",
            "a stocky patterned triggerfish underwater",
            "underwater photo of a titan triggerfish",
        ],
    },
    # =========================================================================
    # REEF FISH - Serranidae (Groupers)
    # =========================================================================
    "grouper": {
        "common_name": "Grouper",
        "scientific_name": "Epinephelus spp.",
        "family": "Serranidae",
        "trophic_group": "carnivore",
        "trophic_level": 3.8,
        "conservation_status": "VU",
        "rarity": "uncommon",
        "color": (139, 90, 43),
        "inat_taxon_id": 47693,  # genus Epinephelus
        "clip_labels": [
            "a large brown grouper fish on a reef",
            "a spotted grouper resting near coral underwater",
            "underwater photo of a grouper fish",
        ],
    },
    # =========================================================================
    # REEF FISH - Haemulidae (Sweetlips)
    # =========================================================================
    "sweetlips": {
        "common_name": "Sweetlips",
        "scientific_name": "Plectorhinchus spp.",
        "family": "Haemulidae",
        "trophic_group": "carnivore",
        "trophic_level": 3.5,
        "conservation_status": "LC",
        "rarity": "uncommon",
        "color": (180, 180, 100),
        "inat_taxon_id": 48282,  # genus Plectorhinchus
        "clip_labels": [
            "a spotted sweetlips fish on a coral reef",
            "a large thick-lipped spotted fish underwater",
            "underwater photo of a sweetlips reef fish",
        ],
    },
    # =========================================================================
    # REEF FISH - Acanthuridae (Surgeonfish/Tang)  [NEW]
    # =========================================================================
    "surgeonfish": {
        "common_name": "Surgeonfish",
        "scientific_name": "Acanthurus spp.",
        "family": "Acanthuridae",
        "trophic_group": "herbivore",
        "trophic_level": 2.0,
        "conservation_status": "LC",
        "rarity": "common",
        "color": (50, 100, 200),
        "inat_taxon_id": 47690,  # family Acanthuridae
        "clip_labels": [
            "a surgeonfish or tang on a coral reef",
            "a blue or brown surgeonfish underwater",
            "underwater photo of a tropical surgeonfish",
        ],
    },
    # =========================================================================
    # REEF FISH - Lutjanidae (Snappers)  [NEW]
    # =========================================================================
    "snapper": {
        "common_name": "Snapper",
        "scientific_name": "Lutjanus spp.",
        "family": "Lutjanidae",
        "trophic_group": "carnivore",
        "trophic_level": 3.5,
        "conservation_status": "LC",
        "rarity": "common",
        "color": (220, 100, 100),
        "inat_taxon_id": 47696,  # family Lutjanidae
        "clip_labels": [
            "a snapper fish on a coral reef",
            "a red or yellow snapper underwater",
            "underwater photo of a tropical snapper fish",
        ],
    },
    # =========================================================================
    # REEF FISH - Siganidae (Rabbitfish)  [NEW]
    # =========================================================================
    "rabbitfish": {
        "common_name": "Rabbitfish",
        "scientific_name": "Siganus spp.",
        "family": "Siganidae",
        "trophic_group": "herbivore",
        "trophic_level": 2.0,
        "conservation_status": "LC",
        "rarity": "common",
        "color": (180, 200, 80),
        "inat_taxon_id": 48310,  # genus Siganus
        "clip_labels": [
            "a rabbitfish swimming on a coral reef",
            "a spotted or striped rabbitfish underwater",
            "underwater photo of a rabbitfish near coral",
        ],
    },
    # =========================================================================
    # REEF FISH - Apogonidae (Cardinalfish)  [NEW]
    # =========================================================================
    "cardinalfish": {
        "common_name": "Cardinalfish",
        "scientific_name": "Apogon spp.",
        "family": "Apogonidae",
        "trophic_group": "planktivore",
        "trophic_level": 3.0,
        "conservation_status": "LC",
        "rarity": "common",
        "color": (230, 120, 120),
        "inat_taxon_id": 47725,  # family Apogonidae
        "clip_labels": [
            "a small cardinalfish on a coral reef",
            "a small red or orange cardinalfish underwater",
            "underwater photo of cardinalfish near coral",
        ],
    },
    # =========================================================================
    # REEF FISH - Carangidae (Trevally/Jacks)  [NEW]
    # =========================================================================
    "trevally": {
        "common_name": "Trevally",
        "scientific_name": "Caranx spp.",
        "family": "Carangidae",
        "trophic_group": "carnivore",
        "trophic_level": 4.0,
        "conservation_status": "LC",
        "rarity": "common",
        "color": (150, 200, 200),
        "inat_taxon_id": 47656,  # family Carangidae
        "clip_labels": [
            "a large silvery trevally or jack fish underwater",
            "a fast-moving silver fish on a coral reef",
            "underwater photo of a trevally near coral reef",
        ],
    },
    # =========================================================================
    # REEF FISH - Antennariidae (Frogfish)  [NEW]
    # =========================================================================
    "frogfish": {
        "common_name": "Frogfish",
        "scientific_name": "Antennarius spp.",
        "family": "Antennariidae",
        "trophic_group": "carnivore",
        "trophic_level": 4.0,
        "conservation_status": "LC",
        "rarity": "uncommon",
        "color": (200, 150, 50),
        "inat_taxon_id": 47652,  # family Antennariidae
        "clip_labels": [
            "a frogfish camouflaged on coral reef",
            "a lumpy round frogfish sitting on the bottom",
            "underwater photo of a frogfish on reef",
        ],
    },
    # =========================================================================
    # REEF FISH - Tetraodontidae (Pufferfish)  [NEW]
    # =========================================================================
    "pufferfish": {
        "common_name": "Pufferfish",
        "scientific_name": "Arothron spp.",
        "family": "Tetraodontidae",
        "trophic_group": "omnivore",
        "trophic_level": 3.0,
        "conservation_status": "LC",
        "rarity": "common",
        "color": (200, 200, 120),
        "inat_taxon_id": 48296,  # family Tetraodontidae
        "clip_labels": [
            "a round pufferfish on a coral reef",
            "a spotted pufferfish swimming underwater",
            "underwater photo of a pufferfish near coral",
        ],
    },
    # =========================================================================
    # REEF FISH - Muraenidae (Moray Eels)  [NEW]
    # =========================================================================
    "moray_eel": {
        "common_name": "Moray Eel",
        "scientific_name": "Gymnothorax spp.",
        "family": "Muraenidae",
        "trophic_group": "carnivore",
        "trophic_level": 4.0,
        "conservation_status": "LC",
        "rarity": "common",
        "color": (100, 80, 50),
        "inat_taxon_id": 47612,  # family Muraenidae
        "clip_labels": [
            "a moray eel peeking out of a reef crevice",
            "a moray eel with open mouth on coral reef",
            "underwater photo of a moray eel",
        ],
    },
    # =========================================================================
    # CEPHALOPODS - Sepiida (Cuttlefish)  [NEW]
    # =========================================================================
    "cuttlefish": {
        "common_name": "Cuttlefish",
        "scientific_name": "Sepiida spp.",
        "family": "Sepiidae",
        "trophic_group": "carnivore",
        "trophic_level": 3.5,
        "conservation_status": "LC",
        "rarity": "common",
        "color": (150, 120, 180),
        "inat_taxon_id": 47459,  # order Sepiida
        "clip_labels": [
            "a cuttlefish hovering over a coral reef",
            "a cuttlefish changing color underwater",
            "underwater photo of a cuttlefish on reef",
        ],
    },
    # =========================================================================
    # RAYS - Dasyatidae
    # =========================================================================
    "bluespotted_ray": {
        "common_name": "Blue-spotted Stingray",
        "scientific_name": "Neotrygon kuhlii",
        "family": "Dasyatidae",
        "trophic_group": "carnivore",
        "trophic_level": 3.5,
        "conservation_status": "NT",
        "rarity": "uncommon",
        "color": (70, 130, 180),
        "inat_taxon_id": 327264,
        "clip_labels": [
            "a flat stingray on the ocean floor",
            "a blue-spotted ray resting on sand underwater",
            "underwater photo of a stingray near coral",
        ],
    },
    # =========================================================================
    # SEA TURTLES - Cheloniidae
    # =========================================================================
    "sea_turtle": {
        "common_name": "Hawksbill Sea Turtle",
        "scientific_name": "Eretmochelys imbricata",
        "family": "Cheloniidae",
        "trophic_group": "omnivore",
        "trophic_level": 2.5,
        "conservation_status": "CR",
        "rarity": "rare",
        "color": (0, 128, 128),
        "inat_taxon_id": 73885,
        "clip_labels": [
            "a sea turtle swimming underwater",
            "a turtle on a coral reef underwater",
            "underwater photo of a sea turtle",
        ],
    },
    # =========================================================================
    # NUDIBRANCHS
    # =========================================================================
    "nudibranch": {
        "common_name": "Nudibranch",
        "scientific_name": "Nudibranchia spp.",
        "family": "Nudibranchia",
        "trophic_group": "carnivore",
        "trophic_level": 2.5,
        "conservation_status": "LC",
        "rarity": "common",
        "color": (255, 0, 255),
        "inat_taxon_id": 47113,  # order Nudibranchia
        "clip_labels": [
            "a colorful nudibranch sea slug underwater",
            "a bright small slug on a coral reef",
            "underwater macro photo of a nudibranch",
        ],
    },
    # =========================================================================
    # CORAL AND SUBSTRATE
    # =========================================================================
    "hard_coral": {
        "common_name": "Hard Coral",
        "scientific_name": "Scleractinia spp.",
        "family": "Scleractinia",
        "trophic_group": "autotroph",
        "trophic_level": 1.0,
        "conservation_status": "VU",
        "rarity": "common",
        "color": (255, 180, 100),
        "inat_taxon_id": 47532,  # order Scleractinia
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
        "rarity": "common",
        "color": (200, 100, 200),
        "inat_taxon_id": 47533,  # order Alcyonacea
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
        "rarity": "common",
        "color": (180, 80, 180),
        "inat_taxon_id": 47754,  # order Actiniaria
        "clip_labels": [
            "a sea anemone with tentacles on coral reef",
            "large carpet anemone with clownfish underwater",
            "Actiniaria sea anemone tentacles extended",
        ],
    },
    # =========================================================================
    # CATCH-ALL CATEGORIES
    # =========================================================================
    "unidentified_fish": {
        "common_name": "Unidentified Fish",
        "scientific_name": "Actinopterygii",
        "family": "Unknown",
        "trophic_group": "unknown",
        "trophic_level": 2.5,
        "conservation_status": "NE",
        "rarity": "common",
        "color": (180, 180, 180),
        "inat_taxon_id": None,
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
        "rarity": "common",
        "color": (150, 150, 150),
        "inat_taxon_id": None,
        "clip_labels": [
            "a marine invertebrate on an underwater reef",
            "a sea creature on coral underwater",
            "underwater photo of a reef invertebrate",
        ],
    },
}

# Rarity threshold adjustments (added to base KNN_MIN_SIMILARITY)
RARITY_THRESHOLD_BOOST = {
    "common": 0.0,
    "uncommon": 0.05,
    "rare": 0.10,
}

# Background/non-organism labels for CLIP text-based fallback classification.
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
