from __future__ import annotations

import json
from pathlib import Path
import time

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import CLIPModel, CLIPProcessor

from experiments.data import Sample, discover_samples, stratified_split
from experiments.evaluate import (
    compute_eval_metrics,
    plot_confusion_matrix,
    plot_per_class_f1,
    to_repo_relative,
)
from experiments.train import choose_device, set_seed

MODEL_ID = "openai/clip-vit-base-patch16"
OUTPUT_DIR = Path("experiments/outputs/exp_001_clip_zeroshot")
DATASET_ROOT = Path("realwaste-main/RealWaste")

CLASS_DESCRIPTIONS: dict[str, list[str]] = {
    "Cardboard": [
        "corrugated cardboard box waste",
        "brown cardboard packaging trash",
    ],
    "Food Organics": [
        "food scraps and organic kitchen waste",
        "fruit and vegetable peel food waste",
    ],
    "Glass": [
        "glass bottle or jar waste",
        "broken or empty glass container trash",
    ],
    "Metal": [
        "metal can, aluminum foil, or scrap metal waste",
        "tin can or metallic trash",
    ],
    "Miscellaneous Trash": [
        "miscellaneous mixed landfill trash and general garbage",
        "unrecyclable household waste item",
    ],
    "Paper": [
        "paper sheets, newspaper, or paper waste",
        "crumpled white or printed paper trash",
    ],
    "Plastic": [
        "plastic bottle, plastic bag, or plastic packaging waste",
        "disposable plastic container trash",
    ],
    "Textile Trash": [
        "old fabric, cloth, rag, or textile clothing waste",
        "discarded garment or fabric trash",
    ],
    "Vegetation": [
        "green leaves, branches, grass, or garden vegetation waste",
        "plant clippings and yard waste",
    ],
}

PROMPT_TEMPLATES = [
    "a photo of {}",
    "a close-up photo of {} in a waste sorting facility",
    "a top-down photo of {} on a conveyor or surface",
    "an image of discarded {}",
]


class RawImageDataset(Dataset):
    def __init__(self, samples: list[Sample], class_to_id: dict[str, int]) -> None:
        self.samples = samples
        self.class_to_id = class_to_id

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[Image.Image, int]:
        s = self.samples[idx]
        with Image.open(s.path) as img:
            return img.convert("RGB"), self.class_to_id[s.class_name]


def collate_pil(batch: list[tuple[Image.Image, int]]) -> tuple[list[Image.Image], torch.Tensor]:
    images = [item[0] for item in batch]
    labels = torch.tensor([item[1] for item in batch], dtype=torch.long)
    return images, labels


@torch.no_grad()
def main() -> None:
    set_seed(42)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    device = choose_device("auto")

    samples, class_names = discover_samples(DATASET_ROOT)
    class_to_id = {name: i for i, name in enumerate(class_names)}
    splits = stratified_split(samples, 0.80, 0.10, 0.10, seed=42)
    test_samples = splits["test"]

    processor = CLIPProcessor.from_pretrained(MODEL_ID)
    model = CLIPModel.from_pretrained(MODEL_ID).to(device)
    model.eval()

    # Build normalized text prototype per class via prompt ensembling
    text_prototypes: list[torch.Tensor] = []
    for cls in class_names:
        prompts = [
            tmpl.format(desc)
            for desc in CLASS_DESCRIPTIONS[cls]
            for tmpl in PROMPT_TEMPLATES
        ]
        inputs = processor(text=prompts, return_tensors="pt", padding=True).to(device)
        text_feats = model.get_text_features(**inputs)
        if not isinstance(text_feats, torch.Tensor):
            text_feats = text_feats.pooler_output
        text_feats = text_feats / text_feats.norm(dim=-1, keepdim=True)
        proto = text_feats.mean(dim=0)
        proto = proto / proto.norm()
        text_prototypes.append(proto)
    text_matrix = torch.stack(text_prototypes, dim=0)  # [C, D]
    logit_scale = model.logit_scale.exp()

    ds = RawImageDataset(test_samples, class_to_id)
    loader = DataLoader(ds, batch_size=32, shuffle=False, collate_fn=collate_pil)

    all_probs: list[np.ndarray] = []
    all_labels: list[np.ndarray] = []
    amp_enabled = device.type == "cuda"
    autocast_device = device.type if device.type in ("cuda", "cpu") else "cpu"

    for images, labels in loader:
        inputs = processor(images=images, return_tensors="pt").to(device)
        with torch.autocast(
            device_type=autocast_device, dtype=torch.float16, enabled=amp_enabled
        ):
            img_feats = model.get_image_features(**inputs)
            if not isinstance(img_feats, torch.Tensor):
                img_feats = img_feats.pooler_output
            img_feats = img_feats / img_feats.norm(dim=-1, keepdim=True)
            logits = logit_scale * (img_feats @ text_matrix.T)
            probs = torch.softmax(logits.float(), dim=1)
        all_probs.append(probs.cpu().numpy())
        all_labels.append(labels.numpy())

    probs_arr = np.concatenate(all_probs, axis=0)
    y_true = np.concatenate(all_labels, axis=0)

    # Measure single-image inference latency (image encoder + dot product)
    first_img, _ = ds[0]
    single_inputs = processor(images=first_img, return_tensors="pt").to(device)
    for _ in range(10):
        with torch.autocast(
            device_type=autocast_device, dtype=torch.float16, enabled=amp_enabled
        ):
            feat = model.get_image_features(**single_inputs)
            if not isinstance(feat, torch.Tensor):
                feat = feat.pooler_output
            feat = feat / feat.norm(dim=-1, keepdim=True)
            _ = logit_scale * (feat @ text_matrix.T)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    iters = 50
    for _ in range(iters):
        with torch.autocast(
            device_type=autocast_device, dtype=torch.float16, enabled=amp_enabled
        ):
            feat = model.get_image_features(**single_inputs)
            if not isinstance(feat, torch.Tensor):
                feat = feat.pooler_output
            feat = feat / feat.norm(dim=-1, keepdim=True)
            _ = logit_scale * (feat @ text_matrix.T)
    if device.type == "cuda":
        torch.cuda.synchronize()
    avg_ms = (time.perf_counter() - t0) * 1000.0 / iters

    total_params = sum(p.numel() for p in model.parameters())
    test_paths = [to_repo_relative(s.path) for s in test_samples]

    metrics = compute_eval_metrics(
        experiment_name="exp_001_clip_zeroshot",
        model_id=MODEL_ID,
        strategy="Zero-shot CLIP (prompt ensembling, 0 training images)",
        trainable_params=0,
        total_params=total_params,
        y_true=y_true,
        probs=probs_arr,
        paths=test_paths,
        class_names=class_names,
        avg_inference_ms=avg_ms,
    )

    with (OUTPUT_DIR / "eval_metrics.json").open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    plot_confusion_matrix(
        metrics["confusion_matrix"],
        class_names,
        title=f"Confusion Matrix — CLIP ViT-B/16 Zero-Shot (Acc: {100.0 * metrics['test_accuracy']:.2f}%)",
        save_path=OUTPUT_DIR / "confusion_matrix.png",
    )
    plot_per_class_f1(
        metrics["per_class"],
        metrics["macro_f1"],
        title="Per-Class F1 Score — CLIP ViT-B/16 Zero-Shot",
        save_path=OUTPUT_DIR / "per_class_f1.png",
    )

    print(
        f"[exp_001_clip_zeroshot] Acc={100.0 * metrics['test_accuracy']:.2f}% | "
        f"Macro-F1={100.0 * metrics['macro_f1']:.2f}% | "
        f"Top-2={100.0 * metrics['top2_accuracy']:.2f}% | "
        f"Latency={metrics['avg_inference_ms']:.2f} ms/img"
    )


if __name__ == "__main__":
    main()
