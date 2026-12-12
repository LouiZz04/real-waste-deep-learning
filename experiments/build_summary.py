from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np
import seaborn as sns

OUTPUTS_ROOT = Path("experiments/outputs")

EXPERIMENT_DIRS = [
    ("exp_001_clip_zeroshot", "CLIP ViT-B/16\n(Zero-Shot)"),
    ("exp_002_frozen_dinov2_base", "DINOv2 ViT-B/14\n(Frozen + MLP)"),
    ("exp_000_frozen_dinov3_base", "DINOv3 ViT-B/16\n(Frozen + MLP)"),
    ("exp_003_lora_dinov3_base", "DINOv3 ViT-B/16\n(LoRA + MLP)"),
]

MDPI_BASELINE = {
    "experiment_name": "realwaste_mdpi_2023_inceptionv3",
    "model_id": "InceptionV3 (Supervised CNN, Single et al. 2023)",
    "strategy": "Supervised CNN fine-tuning (RealWaste MDPI 2023 paper baseline)",
    "trainable_params": 21800000,
    "total_params": 21800000,
    "test_accuracy": 0.8919,
    "macro_f1": None,
    "weighted_f1": None,
    "top2_accuracy": None,
    "avg_inference_ms": None,
    "reference": "Single, S., Iranmanesh, S., & Raad, R. (2023). RealWaste. Information (MDPI), 14(12), 633. DOI: 10.3390/info14120633",
}


def plot_benchmark_comparison(
    models: list[dict[str, Any]], labels: list[str], save_path: Path
) -> None:
    accs = [100.0 * m["test_accuracy"] for m in models]
    f1s = [100.0 * m["macro_f1"] for m in models]
    top2s = [100.0 * m["top2_accuracy"] for m in models]
    latencies = [m["avg_inference_ms"] for m in models]
    trainable_m = [m["trainable_params"] / 1e6 for m in models]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    # Left panel: Accuracy, Macro-F1, Top-2 Accuracy
    x = np.arange(len(models))
    width = 0.25
    b1 = axes[0].bar(x - width, accs, width, label="Test Accuracy", color="#2563eb")
    b2 = axes[0].bar(x, f1s, width, label="Macro-F1", color="#f59e0b")
    b3 = axes[0].bar(x + width, top2s, width, label="Top-2 Accuracy", color="#10b981")

    axes[0].axhline(
        100.0 * MDPI_BASELINE["test_accuracy"],
        color="crimson",
        linestyle="--",
        linewidth=1.5,
        label=f"MDPI 2023 InceptionV3 ({100.0 * MDPI_BASELINE['test_accuracy']:.1f}%)",
    )
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            axes[0].text(
                bar.get_x() + bar.get_width() / 2,
                h + 0.8,
                f"{h:.1f}%",
                ha="center",
                va="bottom",
                fontsize=8,
                fontweight="bold",
            )
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, fontsize=9.5)
    axes[0].set_ylim(0, 108)
    axes[0].set_ylabel("Score (%)", fontsize=11)
    axes[0].set_title("Classification Performance on RealWaste Test Set (n=476)", fontsize=12, fontweight="bold")
    axes[0].grid(axis="y", alpha=0.25)
    axes[0].legend(loc="lower right", fontsize=8.5)

    # Right panel: Accuracy vs Trainable Parameters (bubble size = latency)
    colors = ["#64748b", "#0ea5e9", "#2563eb", "#7c3aed"]
    for i, (m, lbl) in enumerate(zip(models, labels)):
        clean_lbl = lbl.replace("\n", " ")
        axes[1].scatter(
            trainable_m[i],
            accs[i],
            s=max(120, latencies[i] * 28),
            color=colors[i % len(colors)],
            alpha=0.85,
            edgecolors="black",
            linewidths=1.0,
            zorder=4,
            label=f"{clean_lbl} ({latencies[i]:.1f} ms)",
        )
        offset_y = 10 if i != 2 else -18
        axes[1].annotate(
            f"{clean_lbl}\n{accs[i]:.2f}% ({trainable_m[i]:.2f}M)",
            (trainable_m[i], accs[i]),
            textcoords="offset points",
            xytext=(8, offset_y),
            fontsize=8.5,
            fontweight="bold",
        )

    axes[1].axhline(
        100.0 * MDPI_BASELINE["test_accuracy"],
        color="crimson",
        linestyle="--",
        linewidth=1.3,
        label="MDPI 2023 InceptionV3 (21.8M params)",
    )
    axes[1].set_xlabel("Trainable Parameters (Millions)", fontsize=11)
    axes[1].set_ylabel("Test Accuracy (%)", fontsize=11)
    axes[1].set_title("Parameter Efficiency (Bubble size = Latency ms/img)", fontsize=12, fontweight="bold")
    axes[1].set_xlim(-0.15, max(trainable_m) + 0.55)
    axes[1].set_ylim(min(accs) - 8, 103)
    axes[1].grid(alpha=0.25)
    axes[1].legend(loc="lower right", fontsize=8.5)

    fig.suptitle("Foundation Model Benchmark on RealWaste (ENSTA Bretagne SOIA Group 8)", fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    models: list[dict[str, Any]] = []
    labels: list[str] = []

    for exp_dir, short_label in EXPERIMENT_DIRS:
        metrics_path = OUTPUTS_ROOT / exp_dir / "eval_metrics.json"
        if not metrics_path.is_file():
            raise FileNotFoundError(f"Missing eval_metrics.json: {metrics_path}")
        with metrics_path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        models.append(
            {
                "experiment_name": data["experiment_name"],
                "model_id": data["model_id"],
                "strategy": data["strategy"],
                "trainable_params": data["trainable_params"],
                "total_params": data["total_params"],
                "test_accuracy": data["test_accuracy"],
                "macro_f1": data["macro_f1"],
                "weighted_f1": data["weighted_f1"],
                "top2_accuracy": data["top2_accuracy"],
                "avg_inference_ms": data["avg_inference_ms"],
                "num_errors": len(data.get("misclassified", [])),
                "eval_metrics_path": str(metrics_path.as_posix()),
            }
        )
        labels.append(short_label)

    best_model = max(models, key=lambda m: (m["test_accuracy"], m["macro_f1"]))
    summary = {
        "dataset": "RealWaste (4,752 images, 9 classes, 80/10/10 stratified split, seed=42)",
        "test_set_size": 476,
        "best_experiment": best_model["experiment_name"],
        "models": models,
        "literature_baseline": MDPI_BASELINE,
    }

    summary_path = OUTPUTS_ROOT / "benchmark_summary.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    plot_benchmark_comparison(
        models, labels, OUTPUTS_ROOT / "benchmark_comparison.png"
    )
    print(f"Saved {summary_path} and benchmark_comparison.png")


if __name__ == "__main__":
    main()
