"""Repository-local model cache; training datasets remain outside Git."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS = Path(os.environ.get("LIPLARK_MODELS", ROOT / ".models"))
