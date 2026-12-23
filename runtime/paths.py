"""Repository-local model cache; training datasets remain outside Git."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / ".models"
