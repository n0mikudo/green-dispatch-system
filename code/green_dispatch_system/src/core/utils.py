from __future__ import annotations

import json
import math
import os
import random
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any


def ensure_dir(path: str | Path) -> Path:
    target = Path(path)
    target.mkdir(parents=True, exist_ok=True)
    return target


def dump_json(path: str | Path, payload: Any) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if is_dataclass(payload):
        serializable = asdict(payload)
    else:
        serializable = payload
    target.write_text(json.dumps(serializable, ensure_ascii=False, indent=2), encoding="utf-8")


def safe_mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def euclidean_distance(x1: float, y1: float, x2: float, y2: float) -> float:
    return math.hypot(x1 - x2, y1 - y2)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass


def relative_path_str(path: str | Path, base_dir: str | Path) -> str:
    target = Path(path).resolve()
    base = Path(base_dir).resolve()
    return os.path.relpath(target, base).replace("\\", "/")
