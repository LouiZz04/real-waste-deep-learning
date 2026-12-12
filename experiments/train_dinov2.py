from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoImageProcessor, AutoModel

from experiments.data import (
    DINOv3ImageDataset,
    balance_training_samples,
    discover_samples,
    stratified_split,
)
from experiments.evaluate import (
    compute_eval_metrics,
    measure_single_image_latency_ms,
    plot_confusion_matrix,
    plot_embeddings_tsne,
    plot_per_class_f1,
    to_repo_relative,
)
from experiments.model import FrozenDINOv3Projector, _extract_pooled_features
from experiments.train import choose_device, save_training_curves, set_seed

MODEL_ID = "facebook/dinov2-base"
EXP_NAME = "exp_002_frozen_dinov2_base"
DATASET_ROOT = Path("realwaste-main/RealWaste")
OUTPUT_DIR = Path("experiments/outputs/exp_002_frozen_dinov2_base")
AUG_METHODS = ["color", "noise", "blur", "horizontal_flip", "random_resized_crop"]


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


def main() -> None:
    seed = 42
    set_seed(seed)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    device = choose_device("auto")

    samples, class_names = discover_samples(DATASET_ROOT)
    class_to_id = {name: i for i, name in enumerate(class_names)}
    splits = stratified_split(samples, 0.80, 0.10, 0.10, seed=seed)
    balanced_train = balance_training_samples(
        splits["train"], target_per_class=1200, methods=AUG_METHODS, seed=seed
    )

    processor = AutoImageProcessor.from_pretrained(MODEL_ID)
    model = FrozenDINOv3Projector(
        model_id=MODEL_ID,
        projection_hidden_dim=512,
        projection_dim=256,
        num_classes=len(class_names),
        dropout=0.20,
    ).to(device)

    def make_loader(split_samples):
        ds = DINOv3ImageDataset(split_samples, class_to_id, processor, image_size=224)
        return DataLoader(
            ds,
            batch_size=64,
            shuffle=False,
            num_workers=4,
            pin_memory=torch.cuda.is_available(),
        ), ds

    train_loader, _ = make_loader(balanced_train)
    val_loader, _ = make_loader(splits["validation"])
    test_loader, test_ds = make_loader(splits["test"])

    print(f"Extracting frozen {MODEL_ID} features (10,800 balanced train / 476 val / 476 test)...")
    train_x, train_y = extract_features(model.backbone, train_loader, device)
    val_x, val_y = extract_features(model.backbone, val_loader, device)
    test_x, test_y = extract_features(model.backbone, test_loader, device)

    epochs = 25
    batch_size = 64
    feat_loader = DataLoader(
        TensorDataset(train_x, train_y),
        batch_size=batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )
    optimizer = torch.optim.AdamW(
        model.trainable_parameters(), lr=1e-3, weight_decay=1e-4
    )
    total_steps = epochs * len(feat_loader)
    warmup_steps = len(feat_loader)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda step: (step + 1) / max(1, warmup_steps)
        if step < warmup_steps
        else 0.5 * (1.0 + math.cos(math.pi * (step - warmup_steps) / max(1, total_steps - warmup_steps))),
    )
    criterion = nn.CrossEntropyLoss(label_smoothing=0.10)

    val_x_dev, val_y_dev = val_x.to(device), val_y.to(device)
    history = []
    best_val_acc = -1.0
    best_epoch = 0
    patience = 5
    no_improve = 0

    for epoch in range(1, epochs + 1):
        model.projector.train()
        model.classifier.train()
        t_loss, t_corr, t_n = 0.0, 0, 0
        for bx, by in feat_loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad(set_to_none=True)
            emb = model.projector(bx)
            logits = model.classifier(emb)
            loss = criterion(logits, by)
            loss.backward()
            nn.utils.clip_grad_norm_(model.trainable_parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            t_loss += loss.item() * by.size(0)
            t_corr += (logits.argmax(dim=1) == by).sum().item()
            t_n += by.size(0)

        model.projector.eval()
        model.classifier.eval()
        with torch.no_grad():
            v_logits = model.classifier(model.projector(val_x_dev))
            v_loss = criterion(v_logits, val_y_dev).item()
            v_acc = float((v_logits.argmax(dim=1) == val_y_dev).float().mean().item())

        row = {
            "epoch": epoch,
            "train_loss": t_loss / t_n,
            "train_accuracy": t_corr / t_n,
            "validation_loss": v_loss,
            "validation_accuracy": v_acc,
        }
        history.append(row)
        print(
            f"Epoch {epoch:02d} | train loss {row['train_loss']:.4f} acc {row['train_accuracy']:.3f} | "
            f"val loss {v_loss:.4f} acc {v_acc:.3f}"
        )

        if v_acc > best_val_acc:
            best_val_acc = v_acc
            best_epoch = epoch
            no_improve = 0
            torch.save(
                {
                    "head": model.head_state_dict(),
                    "class_names": class_names,
                    "model_id": MODEL_ID,
                    "projection_dim": 256,
                    "best_epoch": best_epoch,
                    "validation_accuracy": best_val_acc,
                },
                OUTPUT_DIR / "best_head.pt",
            )
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"Early stopping at epoch {epoch}.")
                break

    with (OUTPUT_DIR / "history.json").open("w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)
    save_training_curves(history, OUTPUT_DIR)

    ckpt = torch.load(OUTPUT_DIR / "best_head.pt", map_location=device, weights_only=True)
    model.projector.load_state_dict(ckpt["head"]["projector"])
    model.classifier.load_state_dict(ckpt["head"]["classifier"])
    model.eval()

    with torch.no_grad():
        test_embs = model.projector(test_x.to(device))
        test_logits = model.classifier(test_embs)
        probs = torch.softmax(test_logits.float(), dim=1).cpu().numpy()
        test_embs_np = test_embs.float().cpu().numpy()

    avg_ms = measure_single_image_latency_ms(
        model, test_ds[0]["pixel_values"], device, use_amp=True
    )
    test_paths = [to_repo_relative(s.path) for s in splits["test"]]

    metrics = compute_eval_metrics(
        experiment_name=EXP_NAME,
        model_id=MODEL_ID,
        strategy="Frozen DINOv2 ViT-B/14 + MLP head (balanced 10,800 cached features)",
        trainable_params=model.trainable_parameter_count(),
        total_params=model.total_parameter_count(),
        y_true=test_y.numpy(),
        probs=probs,
        paths=test_paths,
        class_names=class_names,
        avg_inference_ms=avg_ms,
    )

    with (OUTPUT_DIR / "eval_metrics.json").open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    plot_confusion_matrix(
        metrics["confusion_matrix"],
        class_names,
        title=f"Confusion Matrix — DINOv2 ViT-B/14 Frozen (Acc: {100.0 * metrics['test_accuracy']:.2f}%)",
        save_path=OUTPUT_DIR / "confusion_matrix.png",
    )
    plot_per_class_f1(
        metrics["per_class"],
        metrics["macro_f1"],
        title="Per-Class F1 Score — DINOv2 ViT-B/14 Frozen",
        save_path=OUTPUT_DIR / "per_class_f1.png",
    )
    plot_embeddings_tsne(
        test_embs_np,
        test_y.numpy(),
        class_names,
        title="2D t-SNE of 256-D Embeddings — DINOv2 ViT-B/14 Frozen",
        save_path=OUTPUT_DIR / "embeddings_tsne.png",
        seed=seed,
    )

    print(
        f"[{EXP_NAME}] Acc={100.0 * metrics['test_accuracy']:.2f}% | "
        f"Macro-F1={100.0 * metrics['macro_f1']:.2f}% | "
        f"Top-2={100.0 * metrics['top2_accuracy']:.2f}% | "
        f"Latency={metrics['avg_inference_ms']:.2f} ms/img"
    )


if __name__ == "__main__":
    main()
