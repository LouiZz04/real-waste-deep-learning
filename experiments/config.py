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
    if image_size <= 0:
        raise ValueError("data.image_size must be a positive integer")

    patch_size = config["model"].get("patch_size") or config["data"].get("patch_size")
    if patch_size is not None:
        patch_size = int(patch_size)
        if patch_size <= 0 or image_size % patch_size != 0:
            raise ValueError(
                f"image_size ({image_size}) must be a multiple of patch_size ({patch_size})"
            )

    lora_config = config["model"].get("lora")
    if lora_config is not None:
        if not isinstance(lora_config, dict):
            raise ValueError("model.lora must be a mapping when provided")
        if lora_config.get("enabled", True):
            if int(lora_config.get("r", 0)) <= 0:
                raise ValueError("model.lora.r must be a positive integer")
            if float(lora_config.get("lora_alpha", 0)) <= 0:
                raise ValueError("model.lora.lora_alpha must be positive")
            target_modules = lora_config.get("target_modules", [])
            if not target_modules:
                raise ValueError("model.lora.target_modules must be a non-empty list")

    return config
