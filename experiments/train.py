from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import random
from typing import Any

import numpy as np
import torch
import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from torch import nn
from transformers import AutoImageProcessor

from experiments.config import load_config
from experiments.data import (
    balance_training_samples,
    build_dataloaders,
    discover_samples,
    stratified_split,
)
from experiments.model import FrozenDINOv3Projector, LoRADINOv3Projector


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a DINOv3 waste classifier")
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Validate the config and dataset split without downloading DINOv3",
    )
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def choose_device(requested: str) -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def validate_without_model(config: dict[str, Any]) -> None:
    samples, class_names = discover_samples(config["data"]["root"])
    splits = stratified_split(
        samples,
        float(config["data"]["train_fraction"]),
        float(config["data"]["validation_fraction"]),
        float(config["data"]["test_fraction"]),
        int(config["experiment"]["seed"]),
    )
    summary = {name: len(items) for name, items in splits.items()}
    print(f"Classes ({len(class_names)}): {class_names}")
    print(f"Original split sizes: {summary}")
    balance_target = config["data"].get("balance_target_per_class")
    if balance_target is not None and int(balance_target) > 0:
        balanced_train = balance_training_samples(
            splits["train"],
            int(balance_target),
            list(config["data"]["augmentation_methods"]),
            int(config["experiment"]["seed"]),
        )
        balanced_counts = Counter(sample.class_name for sample in balanced_train)
        print(f"Training balance target: {balance_target}")
        print(f"Balanced training size: {len(balanced_train):,}")
        print(f"Balanced training counts: {dict(sorted(balanced_counts.items()))}")
    else:
        print(f"Training size (unbalanced, on-the-fly aug={config['data'].get('on_the_fly_augmentation', False)}): {len(splits['train']):,}")
    print("Configuration and dataset validation passed.")


def make_scheduler(
    optimizer: torch.optim.Optimizer, total_steps: int, warmup_steps: int
) -> torch.optim.lr_scheduler.LambdaLR:
    def multiplier(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, multiplier)


def save_training_curves(
    history: list[dict[str, float | int]], output_dir: Path
) -> None:
    """Save presentation-ready loss, accuracy, and combined training curves."""
    if not history:
        return

    epochs = [int(row["epoch"]) for row in history]
    train_loss = [float(row["train_loss"]) for row in history]
    validation_loss = [float(row["validation_loss"]) for row in history]
    train_accuracy = [100.0 * float(row["train_accuracy"]) for row in history]
    validation_accuracy = [
        100.0 * float(row["validation_accuracy"]) for row in history
    ]
    best_index = max(range(len(history)), key=validation_accuracy.__getitem__)
    best_epoch = epochs[best_index]
    best_accuracy = validation_accuracy[best_index]

    def style_axis(axis: plt.Axes, title: str, ylabel: str) -> None:
        axis.set_title(title)
        axis.set_xlabel("Epoch")
        axis.set_ylabel(ylabel)
        axis.grid(alpha=0.25)
        axis.legend()

    figure, axis = plt.subplots(figsize=(8, 5))
    axis.plot(epochs, train_loss, marker="o", markersize=3, label="Training loss")
    axis.plot(
        epochs,
        validation_loss,
        marker="o",
        markersize=3,
        label="Validation loss",
    )
    style_axis(axis, "DINOv3 loss curves", "Cross-entropy loss")
    figure.tight_layout()
    figure.savefig(output_dir / "loss_curve.png", dpi=200, bbox_inches="tight")
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(8, 5))
    axis.plot(
        epochs, train_accuracy, marker="o", markersize=3, label="Training accuracy"
    )
    axis.plot(
        epochs,
        validation_accuracy,
        marker="o",
        markersize=3,
        label="Validation accuracy",
    )
    axis.scatter([best_epoch], [best_accuracy], color="tab:red", zorder=3)
    axis.annotate(
        f"Best: {best_accuracy:.2f}% (epoch {best_epoch})",
        (best_epoch, best_accuracy),
        xytext=(-8, -22),
        textcoords="offset points",
        ha="right",
    )
    style_axis(axis, "DINOv3 accuracy curves", "Accuracy (%)")
    figure.tight_layout()
    figure.savefig(output_dir / "accuracy_curve.png", dpi=200, bbox_inches="tight")
    plt.close(figure)

    figure, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].plot(epochs, train_loss, marker="o", markersize=3, label="Training")
    axes[0].plot(
        epochs, validation_loss, marker="o", markersize=3, label="Validation"
    )
    style_axis(axes[0], "Loss", "Cross-entropy loss")

    axes[1].plot(epochs, train_accuracy, marker="o", markersize=3, label="Training")
    axes[1].plot(
        epochs,
        validation_accuracy,
        marker="o",
        markersize=3,
        label="Validation",
    )
    axes[1].scatter([best_epoch], [best_accuracy], color="tab:red", zorder=3)
    axes[1].annotate(
        f"Best: {best_accuracy:.2f}%\nEpoch {best_epoch}",
        (best_epoch, best_accuracy),
        xytext=(-8, -30),
        textcoords="offset points",
        ha="right",
    )
    style_axis(axes[1], "Accuracy", "Accuracy (%)")
    figure.suptitle("Frozen DINOv3 training history")
    figure.tight_layout()
    figure.savefig(output_dir / "training_curves.png", dpi=200, bbox_inches="tight")
    plt.close(figure)


def run_epoch(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: torch.optim.lr_scheduler.LambdaLR | None = None,
    scaler: torch.amp.GradScaler | None = None,
    gradient_clip_norm: float = 1.0,
    use_amp: bool = False,
) -> dict[str, float]:
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    total_correct = 0
    total_examples = 0
    amp_enabled = (use_amp or (scaler is not None and scaler.is_enabled())) and (
        device.type == "cuda"
    )
    autocast_device = device.type if device.type in ("cuda", "cpu") else "cpu"

    for batch in loader:
        pixel_values = batch["pixel_values"].to(device, non_blocking=True)
        labels = batch["labels"].to(device, non_blocking=True)
        if training:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(training):
            with torch.autocast(
                device_type=autocast_device, dtype=torch.float16, enabled=amp_enabled
            ):
                logits, _ = model(pixel_values)
                loss = criterion(logits, labels)

            if training:
                assert optimizer is not None
                if scaler is not None and scaler.is_enabled():
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    nn.utils.clip_grad_norm_(
                        model.trainable_parameters(), gradient_clip_norm
                    )
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    nn.utils.clip_grad_norm_(
                        model.trainable_parameters(), gradient_clip_norm
                    )
                    optimizer.step()
                if scheduler is not None:
                    scheduler.step()

        total_loss += loss.item() * labels.size(0)
        total_correct += (logits.argmax(dim=1) == labels).sum().item()
        total_examples += labels.size(0)

    return {
        "loss": total_loss / total_examples,
        "accuracy": total_correct / total_examples,
    }


def build_model_from_config(
    model_config: dict[str, Any], num_classes: int
) -> FrozenDINOv3Projector | LoRADINOv3Projector:
    lora_config = model_config.get("lora") or {}
    use_lora = bool(lora_config.get("enabled", False))
    if use_lora:
        return LoRADINOv3Projector(
            model_id=model_config["hf_model_id"],
            projection_hidden_dim=int(model_config["projection_hidden_dim"]),
            projection_dim=int(model_config["projection_dim"]),
            num_classes=num_classes,
            dropout=float(model_config["dropout"]),
            lora_r=int(lora_config.get("r", 8)),
            lora_alpha=int(lora_config.get("lora_alpha", 16)),
            lora_dropout=float(lora_config.get("lora_dropout", 0.1)),
            target_modules=tuple(lora_config.get("target_modules", ("q_proj", "v_proj"))),
        )
    return FrozenDINOv3Projector(
        model_id=model_config["hf_model_id"],
        projection_hidden_dim=int(model_config["projection_hidden_dim"]),
        projection_dim=int(model_config["projection_dim"]),
        num_classes=num_classes,
        dropout=float(model_config["dropout"]),
    )


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    seed = int(config["experiment"]["seed"])
    set_seed(seed)

    if args.validate_only:
        validate_without_model(config)
        return

    output_dir = Path(config["experiment"]["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "resolved_config.json").open("w", encoding="utf-8") as handle:
        json.dump(config, handle, indent=2)

    device = choose_device(config["training"]["device"])
    processor = AutoImageProcessor.from_pretrained(config["model"]["hf_model_id"])
    loaders, metadata = build_dataloaders(config["data"], processor, seed)
    model = build_model_from_config(config["model"], len(metadata["class_names"])).to(
        device
    )

    training_config = config["training"]
    weight_decay = float(training_config["weight_decay"])
    head_lr = float(training_config["learning_rate"])
    if isinstance(model, LoRADINOv3Projector):
        lora_lr = float(training_config.get("lora_learning_rate", head_lr * 0.2))
        optimizer = torch.optim.AdamW(
            model.parameter_groups(
                lora_lr=lora_lr, head_lr=head_lr, weight_decay=weight_decay
            )
        )
    else:
        optimizer = torch.optim.AdamW(
            model.trainable_parameters(),
            lr=head_lr,
            weight_decay=weight_decay,
        )

    epochs = int(training_config["epochs"])
    total_steps = epochs * len(loaders["train"])
    warmup_steps = int(training_config["warmup_epochs"]) * len(loaders["train"])
    scheduler = make_scheduler(optimizer, total_steps, warmup_steps)
    criterion = nn.CrossEntropyLoss(
        label_smoothing=float(training_config["label_smoothing"])
    )
    use_amp = bool(training_config["mixed_precision"]) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    print(f"Device: {device}")
    print(f"Split sizes: {metadata['split_sizes']}")
    print(f"Trainable parameters: {model.trainable_parameter_count():,} / {model.total_parameter_count():,}")
    print(f"Backbone: {config['model']['hf_model_id']} (LoRA={isinstance(model, LoRADINOv3Projector)})")

    history: list[dict[str, float | int]] = []
    best_validation_accuracy = -1.0
    best_epoch = 0
    epochs_without_improvement = 0
    patience = int(training_config["early_stopping_patience"])

    for epoch in range(1, epochs + 1):
        loaders["train"].dataset.set_epoch(epoch)
        train_metrics = run_epoch(
            model,
            loaders["train"],
            criterion,
            device,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            gradient_clip_norm=float(training_config["gradient_clip_norm"]),
            use_amp=use_amp,
        )
        validation_metrics = run_epoch(
            model, loaders["validation"], criterion, device, use_amp=use_amp
        )
        row = {
            "epoch": epoch,
            "train_loss": train_metrics["loss"],
            "train_accuracy": train_metrics["accuracy"],
            "validation_loss": validation_metrics["loss"],
            "validation_accuracy": validation_metrics["accuracy"],
        }
        history.append(row)
        print(
            f"Epoch {epoch:02d} | train loss {train_metrics['loss']:.4f} "
            f"acc {train_metrics['accuracy']:.3f} | val loss "
            f"{validation_metrics['loss']:.4f} acc {validation_metrics['accuracy']:.3f}"
        )

        if validation_metrics["accuracy"] > best_validation_accuracy:
            best_validation_accuracy = validation_metrics["accuracy"]
            best_epoch = epoch
            epochs_without_improvement = 0
            torch.save(
                {
                    "head": model.head_state_dict(),
                    "class_names": metadata["class_names"],
                    "model_id": config["model"]["hf_model_id"],
                    "projection_dim": config["model"]["projection_dim"],
                    "best_epoch": best_epoch,
                    "validation_accuracy": best_validation_accuracy,
                },
                output_dir / "best_head.pt",
            )
            if isinstance(model, LoRADINOv3Projector):
                model.save_lora_adapter(output_dir / "lora_adapter")
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= patience:
                print(f"Early stopping after {epoch} epochs.")
                break

    with (output_dir / "history.json").open("w", encoding="utf-8") as handle:
        json.dump(history, handle, indent=2)
    save_training_curves(history, output_dir)
    print(
        f"Best checkpoint: epoch {best_epoch} | "
        f"validation accuracy {best_validation_accuracy:.3f}"
    )
    with (output_dir / "metadata.json").open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2)

    checkpoint = torch.load(
        output_dir / "best_head.pt", map_location=device, weights_only=True
    )
    model.projector.load_state_dict(checkpoint["head"]["projector"])
    model.classifier.load_state_dict(checkpoint["head"]["classifier"])
    if isinstance(model, LoRADINOv3Projector):
        from peft import PeftModel

        base_backbone = model.backbone.get_base_model()
        model.backbone = PeftModel.from_pretrained(
            base_backbone, str(output_dir / "lora_adapter")
        ).to(device)
    test_metrics = run_epoch(
        model, loaders["test"], criterion, device, use_amp=use_amp
    )
    print(
        f"Test loss {test_metrics['loss']:.4f} | "
        f"test accuracy {test_metrics['accuracy']:.3f}"
    )
    with (output_dir / "test_metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(test_metrics, handle, indent=2)


if __name__ == "__main__":
    main()
