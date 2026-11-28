"""Runtime configuration, read from environment variables."""
import os
from pathlib import Path

DATA_DIR = Path(os.environ.get("DATA_DIR", "./data")).resolve()
IMAGES_DIR = DATA_DIR / "images"
DATA_DIR.mkdir(parents=True, exist_ok=True)
IMAGES_DIR.mkdir(parents=True, exist_ok=True)

DATABASE_URL = os.environ.get("DATABASE_URL", f"sqlite:///{DATA_DIR / 'labelloop.db'}")
MODEL_SERVICE_URL = os.environ.get("MODEL_SERVICE_URL", "http://localhost:8001").rstrip("/")
MODEL_SERVICE_TIMEOUT_S = float(os.environ.get("MODEL_SERVICE_TIMEOUT_S", "120"))
CORS_ORIGINS = [o for o in os.environ.get("CORS_ORIGINS", "http://localhost:5173").split(",") if o]

# Label assistance (class suggestion, auto-annotate, missed-object check)
SUGGEST_CONFIDENT_P = float(os.environ.get("SUGGEST_CONFIDENT_P", "0.7"))  # pre-select only above this...
SUGGEST_CONFIDENT_MARGIN = float(os.environ.get("SUGGEST_CONFIDENT_MARGIN", "0.25"))  # ...and this lead over #2
EXEMPLARS_PER_LABEL = int(os.environ.get("EXEMPLARS_PER_LABEL", "40"))  # most recent confirmed objects per label
EMBED_BACKFILL_PER_REQUEST = int(os.environ.get("EMBED_BACKFILL_PER_REQUEST", "48"))
# Open-set guard: a suggestion is not used automatically when the top label's name fits poorly (SigLIP sigmoid below
# this) AND the object is not close to the user's own examples of that label. Set from eval/eval_assist.py.
SUGGEST_MIN_MATCH = float(os.environ.get("SUGGEST_MIN_MATCH", "0.0008"))  # keeps 95% of in-set (COCO dev)
SUGGEST_MIN_EXEMPLAR_SIM = float(os.environ.get("SUGGEST_MIN_EXEMPLAR_SIM", "0.78"))  # in-set median
# Missed-object check: "labels" = look for the project's labels only; "objectness" = anything object-like.
MISSED_MODE = os.environ.get("MISSED_MODE", "labels")
MISSED_THRESHOLD = float(os.environ.get("MISSED_THRESHOLD", "0.15"))  # COCO dev: 78% found, ~1 false flag/image
