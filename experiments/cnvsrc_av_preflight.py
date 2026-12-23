"""Compatibility launcher for the archived preflight command."""
from pathlib import Path
import runpy

if __name__ == "__main__":
    runpy.run_path(str(Path(__file__).resolve().parents[1] / "training/experiments/cnvsrc_av_preflight.py"), run_name="__main__")
