from __future__ import annotations

import json
import math
from pathlib import Path
import random

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np
from sklearn.metrics import accuracy_score, f1_score
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoImageProcessor, AutoModel

from experiments.data import DINOv3ImageDataset, discover_samples, stratified_split
from experiments.model import _extract_pooled_features
from experiments.train import choose_device, set_seed

MODEL_ID = "facebook/dinov3-vitb16-pretrain-lvd1689m"
DATASET_ROOT = Path("realwaste-main/RealWaste")
OUTPUT_DIR = Path("experiments/outputs")
FRACTIONS = [0.01, 0.05, 0.10, 0.25, 0.50, 1.00]


@torch.no_grad()
def extract_features(
    backbone: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    backbone.eval()
    feats_list: list[torch.Tensor] = []
    labels_list: list[torch.Tensor] = []
    amp_enabled = device.type == "cuda"
    autocast_device = device.type if device.type in ("cuda", "cpu") else "cpu"

    for batch in loader:
        pixel_values = batch["pixel_values"].to(device, non_blocking=True)
        with torch.autocast(
            device_type=autocast_device, dtype=torch.float16, enabled=amp_enabled
        ):
            output = backbone(pixel_values=pixel_values)
            pooled = _extract_pooled_features(output).float()
        feats_list.append(pooled.cpu())
        labels_list.append(batch["labels"])

    return torch.cat(feats_list, dim=0), torch.cat(labels_list, dim=0)


def stratified_subset_indices(
    labels: np.ndarray, fraction: float, seed: int
) -> np.ndarray:
    if fraction >= 1.0:
        return np.arange(len(labels))
    rng = random.Random(seed)
    chosen: list[int] = []
    for cls_id in sorted(set(labels.tolist())):
        cls_indices = np.where(labels == cls_id)[0].tolist()
        rng.shuffle(cls_indices)
        k = max(1, round(len(cls_indices) * fraction))
        chosen.extend(cls_indices[:k])
    return np.array(sorted(chosen), dtype=np.int64)


class MLPHead(nn.Module):
    def __init__(
        self,
        in_dim: int = 768,
        hidden_dim: int = 512,
        proj_dim: int = 256,
        num_classes: int = 9,
        dropout: float = 0.20,
    ) -> None:
        super().__init__()
        self.projector = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, proj_dim),
            nn.LayerNorm(proj_dim),
        )
        self.classifier = nn.Linear(proj_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.projector(x))


def train_head_on_cached(
    train_x: torch.Tensor,
    train_y: torch.Tensor,
    val_x: torch.Tensor,
    val_y: torch.Tensor,
    test_x: torch.Tensor,
    test_y: torch.Tensor,
    num_classes: int,
    device: torch.device,
    seed: int = 42,
    epochs: int = 40,
) -> dict[str, float]:
    set_seed(seed)
    head = MLPHead(in_dim=train_x.shape[1], num_classes=num_classes).to(device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.10)

    batch_size = min(64, max(8, len(train_x) // 4))
    loader = DataLoader(
        TensorDataset(train_x, train_y), batch_size=batch_size, shuffle=True
    )
    total_steps = max(1, epochs * len(loader))
    warmup_steps = max(1, int(0.1 * total_steps))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda step: (step + 1) / warmup_steps
        if step < warmup_steps
        else 0.5 * (1.0 + math.cos(math.pi * (step - warmup_steps) / max(1, total_steps - warmup_steps))),
    )

    val_x_dev = val_x.to(device)
    val_y_np = val_y.numpy()
    best_val_acc = -1.0
    best_state = None

    for _ in range(epochs):
        head.train()
        for bx, by in loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(head(bx), by)
            loss.backward()
            nn.utils.clip_grad_norm_(head.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

        head.eval()
        with torch.no_grad():
            val_preds = head(val_x_dev).argmax(dim=1).cpu().numpy()
        val_acc = float(accuracy_score(val_y_np, val_preds))
        if val_acc >= best_val_acc:
            best_val_acc = val_acc
            best_state = {k: v.cpu().clone() for k, v in head.state_dict().items()}

    assert best_state is not None
    head.load_state_dict(best_state)
    head.eval()
    with torch.no_grad():
        test_preds = head(test_x.to(device)).argmax(dim=1).cpu().numpy()
    test_y_np = test_y.numpy()

    return {
        "val_accuracy": round(best_val_acc, 4),
        "test_accuracy": round(float(accuracy_score(test_y_np, test_preds)), 4),
        "macro_f1": round(
            float(f1_score(test_y_np, test_preds, average="macro", zero_division=0)), 4
        ),
        "weighted_f1": round(
            float(f1_score(test_y_np, test_preds, average="weighted", zero_division=0)), 4
        ),
    }


def plot_few_shot_curve(results: list[dict], save_path: Path) -> None:
    counts = [r["num_train_images"] for r in results]
    fracs = [f"{int(round(r['fraction'] * 100))}%\n({r['num_train_images']})" for r in results]
    accs = [100.0 * r["test_accuracy"] for r in results]
    f1s = [100.0 * r["macro_f1"] for r in results]

    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.plot(counts, accs, marker="o", linewidth=2.4, markersize=8, label="DINOv3 ViT-B/16 — Test Accuracy", color="#1f77b4")
    ax.plot(counts, f1s, marker="s", linewidth=2.4, markersize=7, label="DINOv3 ViT-B/16 — Macro-F1", color="#ff7f0e")
    ax.axhline(
        89.2,
        color="crimson",
        linestyle="--",
        linewidth=1.5,
        label="RealWaste MDPI 2023 InceptionV3 (100% data, 89.2%)",
    )

    for x, a, f in zip(counts, accs, f1s):
        ax.annotate(f"{a:.1f}%", (x, a), textcoords="offset points", xytext=(0, 9), ha="center", fontsize=9, fontweight="bold", color="#1f77b4")

    ax.set_xscale("log")
    ax.set_xticks(counts)
    ax.set_xticklabels(fracs, fontsize=9)
    ax.set_ylim(55, 102)
    ax.set_xlabel("Labeled Training Samples (% of 3,800 train split)", fontsize=11)
    ax.set_ylabel("Score (%)", fontsize=11)
    ax.set_title("Few-Shot Data Efficiency — Frozen DINOv3 ViT-B/16 on RealWaste", fontsize=13, fontweight="bold")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    set_seed(42)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    device = choose_device("auto")

    samples, class_names = discover_samples(DATASET_ROOT)
    class_to_id = {name: i for i, name in enumerate(class_names)}
    splits = stratified_split(samples, 0.80, 0.10, 0.10, seed=42)

    processor = AutoImageProcessor.from_pretrained(MODEL_ID)
    backbone = AutoModel.from_pretrained(MODEL_ID).to(device)
    for p in backbone.parameters():
        p.requires_grad = False

    def make_loader(split_samples):
        ds = DINOv3ImageDataset(split_samples, class_to_id, processor, image_size=224)
        return DataLoader(
            ds,
            batch_size=64,
            shuffle=False,
            num_workers=4,
            pin_memory=torch.cuda.is_available(),
        )

    print("Extracting frozen DINOv3 ViT-B/16 768-D features once...")
    train_x, train_y = extract_features(backbone, make_loader(splits["train"]), device)
    val_x, val_y = extract_features(backbone, make_loader(splits["validation"]), device)
    test_x, test_y = extract_features(backbone, make_loader(splits["test"]), device)
    del backbone
    if device.type == "cuda":
        torch.cuda.empty_cache()

    results = []
    train_y_np = train_y.numpy()
    for frac in FRACTIONS:
        idx = stratified_subset_indices(train_y_np, frac, seed=42)
        metrics = train_head_on_cached(
            train_x[idx],
            train_y[idx],
            val_x,
            val_y,
            test_x,
            test_y,
            num_classes=len(class_names),
            device=device,
            seed=42,
            epochs=40,
        )
        row = {
            "fraction": frac,
            "num_train_images": int(len(idx)),
            "images_per_class_avg": round(len(idx) / len(class_names), 1),
            **metrics,
        }
        results.append(row)
        print(
            f"Fraction {frac*100:5.1f}% ({len(idx):4d} imgs) | "
            f"Test Acc={100*metrics['test_accuracy']:.2f}% | "
            f"Macro-F1={100*metrics['macro_f1']:.2f}%"
        )

    payload = {
        "model_id": MODEL_ID,
        "feature_dim": int(train_x.shape[1]),
        "total_train_pool": int(len(train_x)),
        "val_size": int(len(val_x)),
        "test_size": int(len(test_x)),
        "results": results,
    }
    with (OUTPUT_DIR / "few_shot_results.json").open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    plot_few_shot_curve(results, OUTPUT_DIR / "few_shot_curve.png")
    print(f"Saved few_shot_results.json and few_shot_curve.png to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
