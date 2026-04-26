from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def load_config(path: str = "configs/default.yaml") -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def ensure_dirs(config: dict[str, Any]) -> None:
    for key in ("processed_dir", "models_dir", "reports_dir"):
        Path(config["paths"][key]).mkdir(parents=True, exist_ok=True)
