from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


REQUIRED_SECTIONS = {"experiment", "data", "model", "training"}


def load_config(path: str | Path) -> dict[str, Any]:
    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)

    if not isinstance(config, dict):
        raise ValueError(f"Config must contain a YAML mapping: {config_path}")

    missing = REQUIRED_SECTIONS - config.keys()
    if missing:
        raise ValueError(f"Missing config sections: {sorted(missing)}")

    fractions = (
        float(config["data"]["train_fraction"]),
        float(config["data"]["validation_fraction"]),
        float(config["data"]["test_fraction"]),
    )
    if abs(sum(fractions) - 1.0) > 1e-8:
        raise ValueError("Train, validation, and test fractions must sum to 1.0")

    image_size = int(config["data"]["image_size"])
    if image_size % 16 != 0:
        raise ValueError("DINOv3 ViT-B/16 image_size must be a multiple of 16")

    if not config["model"].get("freeze_backbone", False):
        raise ValueError("Architecture 0 requires model.freeze_backbone: true")

    return config
