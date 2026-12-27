"""Project-local artifact layout for training; legacy checkpoint names remain readable."""
import os
from pathlib import Path
import tempfile

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
LOGS = DATA / "logs"
MODELS = DATA / "models"
WORKSPACE = DATA / "workspace" / "Chinese-LiPS"

def model_destination(path: Path) -> tuple[Path, Path]:
    """Map a logical checkpoint in the run tree to its actual model location."""
    path = Path(path)
    logical = path.parent.resolve() / path.name
    try:
        rel = logical.relative_to(LOGS.resolve())
    except ValueError:
        return logical, logical.resolve() if logical.is_symlink() else logical
    target = MODELS / rel
    if logical.is_symlink() and logical.resolve() != target.resolve():
        raise ValueError(f"checkpoint link targets a different artifact: {logical}")
    if logical.exists() and not logical.is_symlink():
        if target.exists():
            raise FileExistsError(f"duplicate checkpoint locations: {logical}, {target}")
        target.parent.mkdir(parents=True, exist_ok=True)
        logical.rename(target)
    return logical, target

def save_checkpoint(obj, path: Path):
    """Publish a weight atomically in data/models and leave a run-log alias."""
    import torch
    logical, target = model_destination(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=target.name+".", suffix=".tmp", dir=target.parent)
    os.close(fd)
    tmp = Path(name)
    try:
        torch.save(obj, tmp)
        tmp.replace(target)
        if logical != target and not logical.is_symlink():
            logical.parent.mkdir(parents=True, exist_ok=True)
            logical.symlink_to(os.path.relpath(target, logical.parent))
    finally:
        tmp.unlink(missing_ok=True)
