"""Central configuration. Every business number here is an ASSUMPTION for the
demonstration and can be edited (or overridden from the UI)."""
from pathlib import Path

BASE = Path(__file__).resolve().parent
ARTIFACTS = BASE / "artifacts"
DATA = BASE / "data"
UPLOADS = BASE / "uploads"
DATASET_ROOT = BASE.parent            # Roboflow folders train/ valid/ test/

SEVERITY_LABELS = ["minor", "moderate", "severe"]
TRACKS = ["fast_track", "assessor", "total_loss"]
TRACK_NAMES = {"fast_track": "Fast-track settlement", "assessor": "Assessor visit",
               "total_loss": "Total-loss review"}

DEPLOYED_IMAGE_MODEL = "auto"          # "auto" = best VALIDATION macro-F1 among trained CNNs (never chosen on test)
DEPLOYED_ROUTING_MODEL = "xgboost"
MODEL_VERSION = "severity-cnn 1.0 / routing-xgb 1.0"

FAST_TRACK_LIMIT_INR = 50_000           # IRDAI no-survey threshold cited in the paper
TOTAL_LOSS_RATIO = 0.75                 # constructive total loss at 75% of IDV (assumption)
HIGH_VALUE_CLAIM_INR = 3_00_000
DEFAULT_CONFIDENCE_THRESHOLD = 0.60

# C(t, k): extra cost (INR) of routing to t when k was correct. ILLUSTRATIVE.
COST_TABLE = {
    "fast_track": {"fast_track": 0, "assessor": 18_000, "total_loss": 60_000},
    "assessor":   {"fast_track": 4_000, "assessor": 0, "total_loss": 8_000},   # visit fee + handling + delay
    "total_loss": {"fast_track": 12_000, "assessor": 10_000, "total_loss": 0},
}
# typical cycle time (days) on each track, and handling cost per claim. ILLUSTRATIVE.
CYCLE_DAYS = {"fast_track": 2.0, "assessor": 12.0, "total_loss": 25.0}
MISROUTE_EXTRA_DAYS = 7.0
HANDLING_COST = {"fast_track": 600, "assessor": 3_100, "total_loss": 5_500}

QUALITY = {"min_side": 224, "blur_var_min": 40.0, "dark_max": 0.55, "glare_max": 0.25,
           "max_bytes": 10 * 1024 * 1024, "dup_hamming": 6}
