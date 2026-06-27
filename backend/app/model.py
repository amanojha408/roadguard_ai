from functools import lru_cache
from pathlib import Path
import os

from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_PATH = PROJECT_ROOT / "weights" / "best.pt"


class ModelNotFoundError(FileNotFoundError):
    pass


def resolve_model_path() -> Path:
    configured_path = os.getenv("ROADGUARD_MODEL_PATH")
    if configured_path:
        return Path(configured_path).expanduser().resolve()
    return DEFAULT_MODEL_PATH


@lru_cache(maxsize=1)
def get_model() -> YOLO:
    model_path = resolve_model_path()
    if not model_path.exists():
        raise ModelNotFoundError(
            f"YOLO weights not found at {model_path}. Set ROADGUARD_MODEL_PATH or place best.pt there."
        )
    return YOLO(str(model_path))
