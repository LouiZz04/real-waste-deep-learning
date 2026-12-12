from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path
import random
from typing import Any, Iterable

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter
import torch
from torch.utils.data import DataLoader, Dataset


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


@dataclass(frozen=True)
class Sample:
    path: Path
    class_name: str
    method: str = "original"
    seed: int = -1


def discover_samples(root: str | Path) -> tuple[list[Sample], list[str]]:
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {root.resolve()}")

    samples = [
        Sample(path=path, class_name=path.relative_to(root).parts[0])
        for path in sorted(root.rglob("*"))
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    ]
    if not samples:
        raise ValueError(f"No images found under {root.resolve()}")
    return samples, sorted({sample.class_name for sample in samples})


def stratified_split(
    samples: Iterable[Sample],
    train_fraction: float,
    validation_fraction: float,
    test_fraction: float,
    seed: int,
) -> dict[str, list[Sample]]:
    grouped: dict[str, list[Sample]] = {}
    for sample in samples:
        grouped.setdefault(sample.class_name, []).append(sample)

    splits = {"train": [], "validation": [], "test": []}
    for class_index, class_name in enumerate(sorted(grouped)):
        class_samples = list(grouped[class_name])
        random.Random(seed + class_index).shuffle(class_samples)
        total = len(class_samples)
        validation_count = max(1, round(total * validation_fraction))
        test_count = max(1, round(total * test_fraction))
        train_count = total - validation_count - test_count
        if train_count < 1:
            raise ValueError(f"Not enough samples to split class {class_name!r}")

        splits["train"].extend(class_samples[:train_count])
        splits["validation"].extend(
            class_samples[train_count : train_count + validation_count]
        )
        splits["test"].extend(class_samples[train_count + validation_count :])
    return splits


def balance_training_samples(
    samples: list[Sample],
    target_per_class: int,
    methods: list[str],
    seed: int,
) -> list[Sample]:
    if not methods:
        raise ValueError("At least one augmentation method is required")

    grouped: dict[str, list[Sample]] = {}
    for sample in samples:
        grouped.setdefault(sample.class_name, []).append(sample)

    largest_class = max(len(class_samples) for class_samples in grouped.values())
    if target_per_class < largest_class:
        raise ValueError(
            f"balance_target_per_class={target_per_class} is below the largest "
            f"training class ({largest_class})"
        )

    balanced = list(samples)
    for class_index, class_name in enumerate(sorted(grouped)):
        source_samples = grouped[class_name]
        class_rng = random.Random(seed + 10_000 + class_index)
        deficit = target_per_class - len(source_samples)
        for augmentation_index in range(deficit):
            source = class_rng.choice(source_samples)
            balanced.append(
                Sample(
                    path=source.path,
                    class_name=class_name,
                    method=methods[augmentation_index % len(methods)],
                    seed=class_rng.randrange(1_000_000_000),
                )
            )
    return balanced


def augment_image(image: Image.Image, method: str, seed: int) -> Image.Image:
    rng = random.Random(int(seed))
    original = image.convert("RGB")
    pixels = np.asarray(original)

    border_width = max(1, min(original.size) // 20)
    border_pixels = np.concatenate(
        [
            pixels[:border_width].reshape(-1, 3),
            pixels[-border_width:].reshape(-1, 3),
            pixels[:, :border_width].reshape(-1, 3),
            pixels[:, -border_width:].reshape(-1, 3),
        ]
    )
    background_color = tuple(np.median(border_pixels, axis=0).astype(np.uint8))
    augmented = original.rotate(
        rng.uniform(-20, 20),
        resample=Image.Resampling.BILINEAR,
        fillcolor=background_color,
    )

    if method == "color":
        augmented = ImageEnhance.Brightness(augmented).enhance(rng.uniform(0.85, 1.15))
        augmented = ImageEnhance.Contrast(augmented).enhance(rng.uniform(0.85, 1.15))
        augmented = ImageEnhance.Color(augmented).enhance(rng.uniform(0.85, 1.15))
    elif method == "noise":
        noise_rng = np.random.default_rng(seed)
        noisy = np.asarray(augmented, dtype=np.float32)
        noisy += noise_rng.normal(0, rng.uniform(4, 12), noisy.shape)
        augmented = Image.fromarray(np.clip(noisy, 0, 255).astype(np.uint8))
    elif method == "blur":
        augmented = augmented.filter(
            ImageFilter.GaussianBlur(radius=rng.uniform(0.5, 1.5))
        )
    elif method == "horizontal_flip":
        augmented = augmented.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    elif method == "random_resized_crop":
        width, height = augmented.size
        target_area = width * height * rng.uniform(0.70, 0.95)
        aspect_ratio = rng.uniform(0.90, 1.10)
        crop_width = min(width, max(1, round(np.sqrt(target_area * aspect_ratio))))
        crop_height = min(height, max(1, round(np.sqrt(target_area / aspect_ratio))))
        left = rng.randint(0, width - crop_width)
        top = rng.randint(0, height - crop_height)
        augmented = augmented.crop((left, top, left + crop_width, top + crop_height))
        augmented = augmented.resize((width, height), Image.Resampling.BILINEAR)
    else:
        raise ValueError(f"Unknown augmentation method: {method}")
    return augmented


class DINOv3ImageDataset(Dataset):
    def __init__(
        self,
        samples: list[Sample],
        class_to_id: dict[str, int],
        processor: Any,
        image_size: int,
        on_the_fly_methods: list[str] | None = None,
        on_the_fly_seed: int = 42,
    ) -> None:
        self.samples = samples
        self.class_to_id = class_to_id
        self.processor = processor
        self.image_size = image_size
        self.on_the_fly_methods = on_the_fly_methods or []
        self.on_the_fly_seed = on_the_fly_seed
        self.epoch = 0

    def __len__(self) -> int:
        return len(self.samples)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        sample = self.samples[index]
        with Image.open(sample.path) as source:
            image = source.convert("RGB")
        if sample.method != "original":
            image = augment_image(
                image, sample.method, sample.seed + self.epoch * 1_000_003
            )
        elif self.on_the_fly_methods:
            aug_seed = self.on_the_fly_seed + self.epoch * 1_000_003 + index * 97
            rng = random.Random(aug_seed)
            method = rng.choice(self.on_the_fly_methods)
            image = augment_image(image, method, aug_seed)
        image = image.resize(
            (self.image_size, self.image_size), Image.Resampling.BICUBIC
        )
        pixel_values = self.processor(
            images=image,
            return_tensors="pt",
            do_resize=False,
            do_center_crop=False,
        )["pixel_values"].squeeze(0)
        return {
            "pixel_values": pixel_values,
            "labels": torch.tensor(self.class_to_id[sample.class_name], dtype=torch.long),
        }


def build_dataloaders(
    data_config: dict[str, Any], processor: Any, seed: int
) -> tuple[dict[str, DataLoader], dict[str, Any]]:
    samples, class_names = discover_samples(data_config["root"])
    class_to_id = {name: index for index, name in enumerate(class_names)}
    splits = stratified_split(
        samples,
        train_fraction=float(data_config["train_fraction"]),
        validation_fraction=float(data_config["validation_fraction"]),
        test_fraction=float(data_config["test_fraction"]),
        seed=seed,
    )
    balance_target = data_config.get("balance_target_per_class")
    methods = list(data_config.get("augmentation_methods", []))
    on_the_fly = bool(data_config.get("on_the_fly_augmentation", False))
    if balance_target is not None and int(balance_target) > 0:
        splits["train"] = balance_training_samples(
            splits["train"],
            target_per_class=int(balance_target),
            methods=methods,
            seed=seed,
        )

    datasets = {
        name: DINOv3ImageDataset(
            split_samples,
            class_to_id=class_to_id,
            processor=processor,
            image_size=int(data_config["image_size"]),
            on_the_fly_methods=methods if (name == "train" and on_the_fly) else None,
            on_the_fly_seed=seed,
        )
        for name, split_samples in splits.items()
    }
    generator = torch.Generator().manual_seed(seed)
    loaders = {
        name: DataLoader(
            dataset,
            batch_size=int(data_config["batch_size"]),
            shuffle=name == "train",
            num_workers=int(data_config["num_workers"]),
            pin_memory=torch.cuda.is_available(),
            generator=generator if name == "train" else None,
        )
        for name, dataset in datasets.items()
    }
    metadata = {
        "class_names": class_names,
        "class_to_id": class_to_id,
        "split_sizes": {name: len(dataset) for name, dataset in datasets.items()},
        "train_class_counts": dict(
            sorted(Counter(sample.class_name for sample in splits["train"]).items())
        ),
    }
    return loaders, metadata
