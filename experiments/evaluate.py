from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from typing import Any

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np
from peft import PeftModel
import seaborn as sns
from sklearn.manifold import TSNE
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
import torch
from torch.utils.data import DataLoader
from transformers import AutoImageProcessor

from experiments.config import load_config
from experiments.data import (
    DINOv3ImageDataset,
    Sample,
    discover_samples,
    stratified_split,
)
from experiments.model import FrozenDINOv3Projector, LoRADINOv3Projector
from experiments.train import choose_device, set_seed

REPO_ROOT = Path(__file__).resolve().parent.parent


def to_repo_relative(path: Path) -> str:
    try:
        return path.resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return path.as_posix()


def compute_eval_metrics(
    *,
    experiment_name: str,
    model_id: str,
    strategy: str,
    trainable_params: int,
    total_params: int,
    y_true: np.ndarray,
    probs: np.ndarray,
    paths: list[str],
    class_names: list[str],
    avg_inference_ms: float,
) -> dict[str, Any]:
    y_pred = probs.argmax(axis=1)
    top2_preds = np.argsort(probs, axis=1)[:, -2:]
    top2_acc = float(
        np.mean([true_id in top2 for true_id, top2 in zip(y_true, top2_preds)])
    )
    acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))

    precision, recall, f1, support = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=list(range(len(class_names))),
        zero_division=0,
    )
    per_class = {
        cls: {
            "precision": round(float(precision[i]), 4),
            "recall": round(float(recall[i]), 4),
            "f1": round(float(f1[i]), 4),
            "support": int(support[i]),
        }
        for i, cls in enumerate(class_names)
    }

    cm = confusion_matrix(
        y_true, y_pred, labels=list(range(len(class_names)))
    ).tolist()

    misclassified: list[dict[str, Any]] = []
    for idx, (true_id, pred_id) in enumerate(zip(y_true, y_pred)):
        if true_id != pred_id:
            misclassified.append(
                {
                    "path": paths[idx],
                    "true_label": class_names[int(true_id)],
                    "pred_label": class_names[int(pred_id)],
                    "confidence": round(float(probs[idx, pred_id]), 4),
                    "true_prob": round(float(probs[idx, true_id]), 4),
                }
            )
    misclassified.sort(key=lambda item: item["confidence"], reverse=True)

    return {
        "experiment_name": experiment_name,
        "model_id": model_id,
        "strategy": strategy,
        "trainable_params": int(trainable_params),
        "total_params": int(total_params),
        "test_accuracy": round(acc, 4),
        "macro_f1": round(macro_f1, 4),
        "weighted_f1": round(weighted_f1, 4),
        "top2_accuracy": round(top2_acc, 4),
        "avg_inference_ms": round(float(avg_inference_ms), 2),
        "class_names": list(class_names),
        "per_class": per_class,
        "confusion_matrix": cm,
        "misclassified": misclassified,
    }


def plot_confusion_matrix(
    cm: list[list[int]] | np.ndarray,
    class_names: list[str],
    title: str,
    save_path: Path,
) -> None:
    cm_arr = np.asarray(cm, dtype=np.float64)
    row_sums = cm_arr.sum(axis=1, keepdims=True)
    cm_norm = np.divide(cm_arr, row_sums, out=np.zeros_like(cm_arr), where=row_sums != 0)

    annot = np.empty_like(cm_arr, dtype=object)
    for i in range(cm_arr.shape[0]):
        for j in range(cm_arr.shape[1]):
            count = int(cm_arr[i, j])
            pct = 100.0 * cm_norm[i, j]
            annot[i, j] = f"{count}\n({pct:.0f}%)" if count > 0 else "0"

    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(
        cm_norm,
        annot=annot,
        fmt="",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        vmin=0.0,
        vmax=1.0,
        cbar_kws={"label": "Recall (row-normalized)"},
        ax=ax,
    )
    ax.set_xlabel("Predicted Class", fontsize=11)
    ax.set_ylabel("True Class", fontsize=11)
    ax.set_title(title, fontsize=13, fontweight="bold")
    plt.xticks(rotation=35, ha="right")
    plt.yticks(rotation=0)
    fig.tight_layout()
    fig.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_per_class_f1(
    per_class: dict[str, dict[str, Any]],
    macro_f1: float,
    title: str,
    save_path: Path,
) -> None:
    items = sorted(per_class.items(), key=lambda kv: kv[1]["f1"])
    names = [k for k, _ in items]
    f1s = [100.0 * v["f1"] for _, v in items]
    supports = [v["support"] for _, v in items]

    fig, ax = plt.subplots(figsize=(9, 5.5))
    colors = sns.color_palette("viridis", len(names))
    bars = ax.barh(names, f1s, color=colors)
    ax.axvline(
        100.0 * macro_f1,
        color="crimson",
        linestyle="--",
        linewidth=1.5,
        label=f"Macro-F1: {100.0 * macro_f1:.2f}%",
    )
    for bar, f1_val, sup in zip(bars, f1s, supports):
        ax.text(
            min(f1_val + 0.8, 102.0),
            bar.get_y() + bar.get_height() / 2,
            f"{f1_val:.1f}% (n={sup})",
            va="center",
            fontsize=9,
        )
    ax.set_xlim(0, 112)
    ax.set_xlabel("F1 Score (%)", fontsize=11)
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.grid(axis="x", alpha=0.25)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_embeddings_tsne(
    embeddings: np.ndarray,
    labels: np.ndarray,
    class_names: list[str],
    title: str,
    save_path: Path,
    seed: int = 42,
) -> None:
    perplexity = min(30, max(5, len(embeddings) // 10))
    tsne = TSNE(
        n_components=2,
        perplexity=perplexity,
        random_state=seed,
        init="pca",
        learning_rate="auto",
    )
    coords = tsne.fit_transform(embeddings)

    fig, ax = plt.subplots(figsize=(10, 8))
    palette = sns.color_palette("tab10", len(class_names))
    for class_id, class_name in enumerate(class_names):
        mask = labels == class_id
        ax.scatter(
            coords[mask, 0],
            coords[mask, 1],
            label=class_name,
            color=palette[class_id],
            s=32,
            alpha=0.82,
            edgecolors="white",
            linewidths=0.4,
        )
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.set_xlabel("t-SNE Dimension 1")
    ax.set_ylabel("t-SNE Dimension 2")
    ax.grid(alpha=0.2)
    ax.legend(title="Waste Class", bbox_to_anchor=(1.02, 1), loc="upper left")
    fig.tight_layout()
    fig.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


@torch.no_grad()
def run_inference(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    use_amp: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    all_probs: list[np.ndarray] = []
    all_embs: list[np.ndarray] = []
    all_labels: list[np.ndarray] = []
    autocast_device = device.type if device.type in ("cuda", "cpu") else "cpu"
    amp_enabled = use_amp and device.type == "cuda"

    for batch in loader:
        pixel_values = batch["pixel_values"].to(device, non_blocking=True)
        labels = batch["labels"]
        with torch.autocast(
            device_type=autocast_device, dtype=torch.float16, enabled=amp_enabled
        ):
            logits, embeddings = model(pixel_values)
            probs = torch.softmax(logits.float(), dim=1)
        all_probs.append(probs.cpu().numpy())
        all_embs.append(embeddings.float().cpu().numpy())
        all_labels.append(labels.numpy())

    return (
        np.concatenate(all_probs, axis=0),
        np.concatenate(all_embs, axis=0),
        np.concatenate(all_labels, axis=0),
    )


@torch.no_grad()
def measure_single_image_latency_ms(
    model: torch.nn.Module,
    sample_tensor: torch.Tensor,
    device: torch.device,
    use_amp: bool = True,
    warmup: int = 10,
    iters: int = 50,
) -> float:
    model.eval()
    x = sample_tensor.unsqueeze(0).to(device)
    autocast_device = device.type if device.type in ("cuda", "cpu") else "cpu"
    amp_enabled = use_amp and device.type == "cuda"

    for _ in range(warmup):
        with torch.autocast(
            device_type=autocast_device, dtype=torch.float16, enabled=amp_enabled
        ):
            _ = model(x)
    if device.type == "cuda":
        torch.cuda.synchronize()

    start = time.perf_counter()
    for _ in range(iters):
        with torch.autocast(
            device_type=autocast_device, dtype=torch.float16, enabled=amp_enabled
        ):
            _ = model(x)
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    return elapsed_ms / iters


def l2_normalize(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return (x / np.clip(norms, 1e-12, None)).astype(np.float32)


def evaluate_experiment(
    config_path: Path,
    output_dir: Path | None = None,
    strategy: str | None = None,
    build_index: bool = False,
) -> dict[str, Any]:
    config = load_config(config_path)
    seed = int(config["experiment"]["seed"])
    set_seed(seed)

    out_dir = output_dir or Path(config["experiment"]["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    device = choose_device(config["training"].get("device", "auto"))

    samples, class_names = discover_samples(config["data"]["root"])
    class_to_id = {name: idx for idx, name in enumerate(class_names)}
    splits = stratified_split(
        samples,
        float(config["data"]["train_fraction"]),
        float(config["data"]["validation_fraction"]),
        float(config["data"]["test_fraction"]),
        seed,
    )

    model_id = config["model"]["hf_model_id"]
    processor = AutoImageProcessor.from_pretrained(model_id)
    image_size = int(config["data"]["image_size"])
    batch_size = int(config["data"].get("batch_size", 32))
    num_workers = int(config["data"].get("num_workers", 4))

    test_ds = DINOv3ImageDataset(
        splits["test"], class_to_id=class_to_id, processor=processor, image_size=image_size
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    lora_dir = out_dir / "lora_adapter"
    is_lora = lora_dir.is_dir()
    if is_lora:
        base_model = FrozenDINOv3Projector(
            model_id=model_id,
            projection_hidden_dim=int(config["model"]["projection_hidden_dim"]),
            projection_dim=int(config["model"]["projection_dim"]),
            num_classes=len(class_names),
            dropout=float(config["model"]["dropout"]),
        )
        base_model.backbone = PeftModel.from_pretrained(
            base_model.backbone, str(lora_dir)
        )
        # Re-enable requires_grad on LoRA params for accurate trainable_params count
        for name, param in base_model.backbone.named_parameters():
            param.requires_grad = "lora_" in name
        model = base_model.to(device)
        inferred_strategy = strategy or "PEFT LoRA + MLP head"
    else:
        model = FrozenDINOv3Projector(
            model_id=model_id,
            projection_hidden_dim=int(config["model"]["projection_hidden_dim"]),
            projection_dim=int(config["model"]["projection_dim"]),
            num_classes=len(class_names),
            dropout=float(config["model"]["dropout"]),
        ).to(device)
        inferred_strategy = strategy or "Frozen backbone + MLP head"

    ckpt = torch.load(out_dir / "best_head.pt", map_location=device, weights_only=True)
    model.projector.load_state_dict(ckpt["head"]["projector"])
    model.classifier.load_state_dict(ckpt["head"]["classifier"])

    probs, test_embs, y_true = run_inference(model, test_loader, device, use_amp=True)
    sample_tensor = test_ds[0]["pixel_values"]
    avg_ms = measure_single_image_latency_ms(model, sample_tensor, device, use_amp=True)

    test_paths = [to_repo_relative(s.path) for s in splits["test"]]
    exp_name = config["experiment"]["name"]

    metrics = compute_eval_metrics(
        experiment_name=exp_name,
        model_id=model_id,
        strategy=inferred_strategy,
        trainable_params=model.trainable_parameter_count(),
        total_params=model.total_parameter_count(),
        y_true=y_true,
        probs=probs,
        paths=test_paths,
        class_names=class_names,
        avg_inference_ms=avg_ms,
    )

    with (out_dir / "eval_metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2)

    plot_confusion_matrix(
        metrics["confusion_matrix"],
        class_names,
        title=f"Confusion Matrix — {exp_name} (Acc: {100.0 * metrics['test_accuracy']:.2f}%)",
        save_path=out_dir / "confusion_matrix.png",
    )
    plot_per_class_f1(
        metrics["per_class"],
        metrics["macro_f1"],
        title=f"Per-Class F1 Score — {exp_name}",
        save_path=out_dir / "per_class_f1.png",
    )
    plot_embeddings_tsne(
        test_embs,
        y_true,
        class_names,
        title=f"2D t-SNE of 256-D Embeddings — {exp_name}",
        save_path=out_dir / "embeddings_tsne.png",
        seed=seed,
    )

    if build_index:
        train_ds = DINOv3ImageDataset(
            splits["train"],
            class_to_id=class_to_id,
            processor=processor,
            image_size=image_size,
        )
        train_loader = DataLoader(
            train_ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),
        )
        _, train_embs, train_labels = run_inference(
            model, train_loader, device, use_amp=True
        )
        train_paths = [to_repo_relative(s.path) for s in splits["train"]]
        np.savez_compressed(
            out_dir / "embeddings_index.npz",
            train_embeddings=l2_normalize(train_embs),
            train_paths=np.array(train_paths),
            train_labels=train_labels.astype(np.int64),
            test_embeddings=l2_normalize(test_embs),
            test_paths=np.array(test_paths),
            test_labels=y_true.astype(np.int64),
            test_preds=probs.argmax(axis=1).astype(np.int64),
            class_names=np.array(class_names),
        )
        print(f"Saved embeddings_index.npz ({len(train_paths)} train, {len(test_paths)} test)")

    print(
        f"[{exp_name}] Acc={100.0 * metrics['test_accuracy']:.2f}% | "
        f"Macro-F1={100.0 * metrics['macro_f1']:.2f}% | "
        f"Top-2={100.0 * metrics['top2_accuracy']:.2f}% | "
        f"Latency={metrics['avg_inference_ms']:.2f} ms/img | "
        f"Errors={len(metrics['misclassified'])}/{len(y_true)}"
    )
    return metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a trained waste classifier")
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--strategy", type=str, default=None)
    parser.add_argument("--build-index", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    evaluate_experiment(
        config_path=args.config,
        output_dir=args.output_dir,
        strategy=args.strategy,
        build_index=args.build_index,
    )


if __name__ == "__main__":
    main()
