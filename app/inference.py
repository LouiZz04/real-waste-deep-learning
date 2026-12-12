"""Model loading, inference, recycling bin mapping, and uncertainty estimation.

Supports:
- DINOv3 ViT-B/16 Frozen MLP (`exp_000_frozen_dinov3_base`)
- DINOv3 ViT-B/16 + LoRA (`exp_003_lora_dinov3_base`)
- DINOv2 ViT-B/14 Frozen MLP (`exp_002_frozen_dinov2_base`)
- CLIP Zero-Shot (`openai/clip-vit-base-patch32` or model_id from `exp_001_clip_zeroshot`)
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import time
from typing import Any

import numpy as np
from PIL import Image
import torch
from torch import nn
from transformers import AutoImageProcessor, AutoModel, CLIPModel, CLIPProcessor

from app.explainability import (
    compute_cls_saliency_map,
    compute_patch_pca_rgb,
    extract_patch_tokens,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUTS_DIR = PROJECT_ROOT / "experiments" / "outputs"
DATASET_DIR = PROJECT_ROOT / "realwaste-main" / "RealWaste"

REALWASTE_CLASSES: list[str] = [
    "Cardboard",
    "Food Organics",
    "Glass",
    "Metal",
    "Miscellaneous Trash",
    "Paper",
    "Plastic",
    "Textile Trash",
    "Vegetation",
]

CLASS_LABELS_FR: dict[str, str] = {
    "Cardboard": "Carton",
    "Food Organics": "Déchets alimentaires",
    "Glass": "Verre",
    "Metal": "Métal",
    "Miscellaneous Trash": "Déchets divers",
    "Paper": "Papier",
    "Plastic": "Plastique",
    "Textile Trash": "Textiles",
    "Vegetation": "Végétaux",
}

RECYCLING_BINS: dict[str, dict[str, str]] = {
    "Cardboard": {
        "bin": "Bac jaune — Recyclage",
        "short_bin": "Bac jaune",
        "icon": "♻️",
        "color": "#B45309",
        "bg": "#FEF3C7",
        "border": "#F59E0B",
        "instruction": "Plier les cartons propres et les déposer en vrac dans le bac jaune.",
    },
    "Paper": {
        "bin": "Bac jaune — Recyclage",
        "short_bin": "Bac jaune",
        "icon": "♻️",
        "color": "#B45309",
        "bg": "#FEF3C7",
        "border": "#F59E0B",
        "instruction": "Déposer les papiers, journaux et emballages papier secs dans le bac jaune.",
    },
    "Plastic": {
        "bin": "Bac jaune — Recyclage",
        "short_bin": "Bac jaune",
        "icon": "♻️",
        "color": "#B45309",
        "bg": "#FEF3C7",
        "border": "#F59E0B",
        "instruction": "Vider sans laver puis déposer les emballages plastiques en vrac dans le bac jaune.",
    },
    "Metal": {
        "bin": "Bac jaune — Recyclage",
        "short_bin": "Bac jaune",
        "icon": "♻️",
        "color": "#B45309",
        "bg": "#FEF3C7",
        "border": "#F59E0B",
        "instruction": "Déposer canettes, boîtes de conserve et emballages métalliques dans le bac jaune.",
    },
    "Glass": {
        "bin": "Conteneur à verre",
        "short_bin": "Conteneur verre",
        "icon": "🍾",
        "color": "#047857",
        "bg": "#D1FAE5",
        "border": "#10B981",
        "instruction": "Déposer bouteilles, pots et bocaux en verre (sans bouchon) dans la colonne à verre.",
    },
    "Food Organics": {
        "bin": "Compost / Biodéchets",
        "short_bin": "Compost",
        "icon": "🌱",
        "color": "#3F6212",
        "bg": "#ECFCCB",
        "border": "#84CC16",
        "instruction": "Valoriser en composteur ou dans le bac dédié aux biodéchets alimentaires.",
    },
    "Vegetation": {
        "bin": "Compost / Déchets verts",
        "short_bin": "Compost",
        "icon": "🌿",
        "color": "#3F6212",
        "bg": "#ECFCCB",
        "border": "#84CC16",
        "instruction": "Déposer au compost ou en déchèterie dans la filière déchets verts.",
    },
    "Textile Trash": {
        "bin": "Borne textile (Le Relais)",
        "short_bin": "Borne textile",
        "icon": "👕",
        "color": "#6D28D9",
        "bg": "#EDE9FE",
        "border": "#8B5CF6",
        "instruction": "Déposer propres et secs en sac fermé dans une borne de collecte textile.",
    },
    "Miscellaneous Trash": {
        "bin": "Ordures ménagères (Bac gris)",
        "short_bin": "Ordures ménagères",
        "icon": "🗑️",
        "color": "#334155",
        "bg": "#F1F5F9",
        "border": "#64748B",
        "instruction": "Déchets non recyclables : déposer dans le bac des ordures ménagères résiduelles.",
    },
}

DEFAULT_CLIP_PROMPTS: dict[str, str] = {
    "Cardboard": "a photo of cardboard waste and brown packaging boxes",
    "Food Organics": "a photo of organic food waste and kitchen scraps",
    "Glass": "a photo of glass bottles, jars, or broken glass waste",
    "Metal": "a photo of metal waste, aluminum cans, or scrap metal",
    "Miscellaneous Trash": "a photo of miscellaneous mixed landfill trash and non-recyclable waste",
    "Paper": "a photo of paper waste, sheets, or newspapers",
    "Plastic": "a photo of plastic waste, plastic bottles, containers, or bags",
    "Textile Trash": "a photo of textile waste, old clothes, fabric, or rags",
    "Vegetation": "a photo of vegetation waste, leaves, branches, or garden trimmings",
}


def get_recycling_info(class_name: str) -> dict[str, str]:
    """Return French recycling bin metadata for a RealWaste class."""
    return RECYCLING_BINS.get(
        class_name,
        {
            "bin": "Tri à vérifier",
            "short_bin": "À vérifier",
            "icon": "❓",
            "color": "#334155",
            "bg": "#F1F5F9",
            "border": "#94A3B8",
            "instruction": "Vérifier les consignes locales de tri.",
        },
    )


def get_device() -> torch.device:
    """Return CUDA device when available, otherwise CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def get_hardware_info() -> dict[str, Any]:
    """Return hardware summary for display in the Streamlit sidebar."""
    info: dict[str, Any] = {
        "device": "cuda" if torch.cuda.is_available() else "cpu",
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "gpu_name": None,
        "vram_total_gb": None,
        "vram_free_gb": None,
    }
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        info["gpu_name"] = props.name
        info["vram_total_gb"] = round(props.total_memory / (1024**3), 2)
        try:
            free_bytes, _ = torch.cuda.mem_get_info(0)
            info["vram_free_gb"] = round(free_bytes / (1024**3), 2)
        except Exception:
            pass
    return info


def compute_uncertainty(
    probabilities: np.ndarray,
    confidence_threshold: float = 0.70,
) -> dict[str, Any]:
    """Compute top confidence, normalized Shannon entropy, and manual-sort flag."""
    probs = np.asarray(probabilities, dtype=np.float64)
    probs = np.clip(probs, 1e-12, 1.0)
    probs = probs / probs.sum()

    max_prob = float(probs.max())
    max_entropy = float(np.log(len(probs))) if len(probs) > 1 else 1.0
    entropy = float(-np.sum(probs * np.log(probs)) / max_entropy)
    return {
        "confidence": max_prob,
        "normalized_entropy": float(np.clip(entropy, 0.0, 1.0)),
        "needs_manual_sort": max_prob < confidence_threshold,
    }


def _load_pretrained_with_local_fallback(loader_fn: Any, model_id: str, **kwargs: Any) -> Any:
    """Try loading from local Hugging Face cache first for instant startup."""
    try:
        return loader_fn(model_id, local_files_only=True, **kwargs)
    except Exception:
        return loader_fn(model_id, **kwargs)


def _read_json_if_exists(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def discover_available_models(outputs_dir: Path = OUTPUTS_DIR) -> dict[str, dict[str, Any]]:
    """Inspect ``experiments/outputs`` and report which models are ready for inference."""
    exp0 = outputs_dir / "exp_000_frozen_dinov3_base"
    exp1 = outputs_dir / "exp_001_clip_zeroshot"
    exp2 = outputs_dir / "exp_002_frozen_dinov2_base"
    exp3 = outputs_dir / "exp_003_lora_dinov3_base"

    clip_metrics = _read_json_if_exists(exp1 / "eval_metrics.json") or {}
    clip_model_id = str(clip_metrics.get("model_id", "openai/clip-vit-base-patch32"))

    lora_adapter_dir = exp3 / "lora_adapter"
    lora_ready = lora_adapter_dir.is_dir() and (exp3 / "best_head.pt").is_file()

    return {
        "dinov3_frozen": {
            "key": "dinov3_frozen",
            "label": "DINOv3 ViT-B/16 (Gelé + MLP 256-D)",
            "short_label": "DINOv3 Frozen",
            "available": (exp0 / "best_head.pt").is_file(),
            "exp_dir": exp0,
            "checkpoint": exp0 / "best_head.pt",
            "supports_explainability": True,
            "supports_knn": (exp0 / "embeddings_index.npz").is_file(),
        },
        "dinov3_lora": {
            "key": "dinov3_lora",
            "label": "DINOv3 ViT-B/16 + LoRA (Fine-tuné)",
            "short_label": "DINOv3 + LoRA",
            "available": lora_ready,
            "exp_dir": exp3,
            "checkpoint": exp3 / "best_head.pt",
            "lora_adapter": lora_adapter_dir,
            "supports_explainability": True,
            "supports_knn": False,
        },
        "dinov2_frozen": {
            "key": "dinov2_frozen",
            "label": "DINOv2 ViT-B/14 (Gelé + MLP 256-D)",
            "short_label": "DINOv2 Frozen",
            "available": (exp2 / "best_head.pt").is_file(),
            "exp_dir": exp2,
            "checkpoint": exp2 / "best_head.pt",
            "supports_explainability": True,
            "supports_knn": False,
        },
        "clip_zeroshot": {
            "key": "clip_zeroshot",
            "label": f"CLIP Zero-Shot ({clip_model_id.split('/')[-1]})",
            "short_label": "CLIP Zero-Shot",
            "available": True,
            "exp_dir": exp1,
            "model_id": clip_model_id,
            "supports_explainability": False,
            "supports_knn": False,
        },
    }


@dataclass
class PredictionResult:
    """Structured inference result returned by vision classifiers."""

    model_key: str
    model_label: str
    predicted_class: str
    predicted_class_fr: str
    predicted_index: int
    confidence: float
    normalized_entropy: float
    needs_manual_sort: bool
    probabilities: dict[str, float]
    class_names: list[str]
    recycling_info: dict[str, str]
    latency_ms: float
    embedding_256d: np.ndarray | None = None
    saliency_overlay: Image.Image | None = None
    saliency_grid: np.ndarray | None = None
    pca_rgb: Image.Image | None = None


class VisionHeadClassifier:
    """Unified inference wrapper for DINOv3 Frozen, DINOv3 LoRA, and DINOv2 Frozen."""

    def __init__(
        self,
        model_key: str,
        model_label: str,
        model_id: str,
        backbone: nn.Module,
        projector: nn.Module,
        classifier: nn.Module,
        processor: Any,
        class_names: list[str],
        image_size: int = 224,
        device: torch.device | None = None,
    ) -> None:
        self.model_key = model_key
        self.model_label = model_label
        self.model_id = model_id
        self.device = device or get_device()
        self.backbone = backbone.to(self.device).eval()
        self.projector = projector.to(self.device).eval()
        self.classifier = classifier.to(self.device).eval()
        self.processor = processor
        self.class_names = list(class_names)
        self.image_size = int(image_size)

    def preprocess(self, image: Image.Image) -> torch.Tensor:
        rgb = image.convert("RGB").resize(
            (self.image_size, self.image_size), Image.Resampling.BICUBIC
        )
        encoded = self.processor(
            images=rgb,
            return_tensors="pt",
            do_resize=False,
            do_center_crop=False,
        )
        return encoded["pixel_values"].to(self.device)

    @torch.inference_mode()
    def predict(
        self,
        image: Image.Image,
        confidence_threshold: float = 0.70,
        return_explainability: bool = True,
        saliency_alpha: float = 0.50,
    ) -> PredictionResult:
        t0 = time.perf_counter()
        pixel_values = self.preprocess(image)

        output = self.backbone(pixel_values=pixel_values)
        pooled = getattr(output, "pooler_output", None)
        if pooled is None:
            pooled = output.last_hidden_state[:, 0]

        embedding = self.projector(pooled)
        logits = self.classifier(embedding)
        probs = torch.softmax(logits, dim=-1)[0].detach().cpu().numpy()
        emb_np = embedding[0].detach().cpu().numpy().astype(np.float32)

        latency_ms = (time.perf_counter() - t0) * 1000.0

        pred_idx = int(np.argmax(probs))
        pred_class = self.class_names[pred_idx]
        uncertainty = compute_uncertainty(probs, confidence_threshold=confidence_threshold)

        saliency_overlay: Image.Image | None = None
        saliency_grid: np.ndarray | None = None
        pca_rgb: Image.Image | None = None

        if return_explainability and getattr(output, "last_hidden_state", None) is not None:
            hidden_np = output.last_hidden_state[0].detach().cpu().numpy()
            backbone_cfg = getattr(self.backbone, "config", None)
            cls_token, patch_grid = extract_patch_tokens(
                hidden_np, config=backbone_cfg, image_size=self.image_size
            )
            saliency_overlay, saliency_grid = compute_cls_saliency_map(
                cls_token=cls_token,
                patch_tokens=patch_grid,
                original_image=image,
                alpha=saliency_alpha,
                colormap="inferno",
            )
            pca_rgb = compute_patch_pca_rgb(
                patch_tokens=patch_grid,
                target_size=image.convert("RGB").size,
            )

        return PredictionResult(
            model_key=self.model_key,
            model_label=self.model_label,
            predicted_class=pred_class,
            predicted_class_fr=CLASS_LABELS_FR.get(pred_class, pred_class),
            predicted_index=pred_idx,
            confidence=uncertainty["confidence"],
            normalized_entropy=uncertainty["normalized_entropy"],
            needs_manual_sort=uncertainty["needs_manual_sort"],
            probabilities={
                name: float(probs[i]) for i, name in enumerate(self.class_names)
            },
            class_names=self.class_names,
            recycling_info=get_recycling_info(pred_class),
            latency_ms=latency_ms,
            embedding_256d=emb_np,
            saliency_overlay=saliency_overlay,
            saliency_grid=saliency_grid,
            pca_rgb=pca_rgb,
        )


def _build_mlp_head_from_checkpoint(
    head_state: dict[str, Any],
    hidden_size: int,
    num_classes: int,
    projection_dim: int = 256,
) -> tuple[nn.Module, nn.Module]:
    """Reconstruct projector + classifier matching ``FrozenDINOv3Projector``."""
    proj_state = head_state.get("projector", {})
    clf_state = head_state.get("classifier", {})

    if "0.weight" in proj_state:
        projection_hidden_dim = int(proj_state["0.weight"].shape[0])
        in_dim = int(proj_state["0.weight"].shape[1])
    else:
        projection_hidden_dim = 512
        in_dim = hidden_size

    if "3.weight" in proj_state:
        projection_dim = int(proj_state["3.weight"].shape[0])

    if "weight" in clf_state:
        num_classes = int(clf_state["weight"].shape[0])

    projector = nn.Sequential(
        nn.Linear(in_dim, projection_hidden_dim),
        nn.GELU(),
        nn.Dropout(0.0),
        nn.Linear(projection_hidden_dim, projection_dim),
        nn.LayerNorm(projection_dim),
    )
    classifier = nn.Linear(projection_dim, num_classes)

    projector.load_state_dict(proj_state)
    classifier.load_state_dict(clf_state)
    return projector, classifier


def load_vision_classifier(
    model_key: str,
    outputs_dir: Path = OUTPUTS_DIR,
    device: torch.device | None = None,
) -> VisionHeadClassifier:
    """Load DINOv3 Frozen, DINOv3 + LoRA, or DINOv2 Frozen from disk."""
    registry = discover_available_models(outputs_dir)
    if model_key not in registry:
        raise ValueError(f"Unknown model_key: {model_key!r}")
    entry = registry[model_key]
    if not entry["available"]:
        raise FileNotFoundError(
            f"Model artifacts for {model_key!r} are not available yet in {entry['exp_dir']}"
        )

    checkpoint_path: Path = entry["checkpoint"]
    try:
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    except Exception:
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)

    exp_dir: Path = entry["exp_dir"]
    resolved_cfg = _read_json_if_exists(exp_dir / "resolved_config.json") or {}
    eval_metrics = _read_json_if_exists(exp_dir / "eval_metrics.json") or {}

    default_model_id = (
        "facebook/dinov2-base"
        if model_key == "dinov2_frozen"
        else "facebook/dinov3-vitb16-pretrain-lvd1689m"
    )
    model_id = str(
        checkpoint.get("model_id")
        or resolved_cfg.get("model", {}).get("hf_model_id")
        or eval_metrics.get("model_id")
        or default_model_id
    )
    class_names = list(checkpoint.get("class_names") or REALWASTE_CLASSES)
    image_size = int(resolved_cfg.get("data", {}).get("image_size", 224))
    projection_dim = int(checkpoint.get("projection_dim", 256))

    backbone = _load_pretrained_with_local_fallback(AutoModel.from_pretrained, model_id)
    processor = _load_pretrained_with_local_fallback(
        AutoImageProcessor.from_pretrained, model_id
    )

    if model_key == "dinov3_lora":
        from peft import PeftModel

        backbone = PeftModel.from_pretrained(backbone, str(entry["lora_adapter"]))

    hidden_size = int(getattr(backbone.config, "hidden_size", 768))
    head_state = checkpoint.get("head", checkpoint)
    projector, classifier = _build_mlp_head_from_checkpoint(
        head_state=head_state,
        hidden_size=hidden_size,
        num_classes=len(class_names),
        projection_dim=projection_dim,
    )

    return VisionHeadClassifier(
        model_key=model_key,
        model_label=entry["label"],
        model_id=model_id,
        backbone=backbone,
        projector=projector,
        classifier=classifier,
        processor=processor,
        class_names=class_names,
        image_size=image_size,
        device=device,
    )


class CLIPZeroShotClassifier:
    """Zero-shot open-vocabulary waste classifier powered by CLIP."""

    def __init__(
        self,
        model_id: str = "openai/clip-vit-base-patch32",
        device: torch.device | None = None,
    ) -> None:
        self.model_key = "clip_zeroshot"
        self.model_id = model_id
        self.model_label = f"CLIP Zero-Shot ({model_id.split('/')[-1]})"
        self.device = device or get_device()
        self.model = _load_pretrained_with_local_fallback(
            CLIPModel.from_pretrained, model_id
        ).to(self.device)
        self.model.eval()
        self.processor = _load_pretrained_with_local_fallback(
            CLIPProcessor.from_pretrained, model_id
        )

    @torch.inference_mode()
    def predict(
        self,
        image: Image.Image,
        prompts: dict[str, str] | list[str] | None = None,
        confidence_threshold: float = 0.70,
    ) -> PredictionResult:
        t0 = time.perf_counter()

        if prompts is None:
            label_names = list(DEFAULT_CLIP_PROMPTS.keys())
            prompt_texts = [DEFAULT_CLIP_PROMPTS[k] for k in label_names]
        elif isinstance(prompts, dict):
            label_names = list(prompts.keys())
            prompt_texts = [prompts[k] for k in label_names]
        else:
            cleaned = [p.strip() for p in prompts if p.strip()]
            if not cleaned:
                label_names = list(DEFAULT_CLIP_PROMPTS.keys())
                prompt_texts = [DEFAULT_CLIP_PROMPTS[k] for k in label_names]
            else:
                label_names = cleaned
                prompt_texts = cleaned

        rgb = image.convert("RGB")
        inputs = self.processor(
            text=prompt_texts,
            images=rgb,
            return_tensors="pt",
            padding=True,
            truncation=True,
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        outputs = self.model(**inputs)
        logits = outputs.logits_per_image[0]
        probs = torch.softmax(logits, dim=-1).detach().cpu().numpy()
        latency_ms = (time.perf_counter() - t0) * 1000.0

        pred_idx = int(np.argmax(probs))
        pred_class = label_names[pred_idx]
        uncertainty = compute_uncertainty(probs, confidence_threshold=confidence_threshold)

        return PredictionResult(
            model_key=self.model_key,
            model_label=self.model_label,
            predicted_class=pred_class,
            predicted_class_fr=CLASS_LABELS_FR.get(pred_class, pred_class),
            predicted_index=pred_idx,
            confidence=uncertainty["confidence"],
            normalized_entropy=uncertainty["normalized_entropy"],
            needs_manual_sort=uncertainty["needs_manual_sort"],
            probabilities={
                name: float(probs[i]) for i, name in enumerate(label_names)
            },
            class_names=label_names,
            recycling_info=get_recycling_info(pred_class),
            latency_ms=latency_ms,
        )


def load_clip_classifier(
    outputs_dir: Path = OUTPUTS_DIR,
    device: torch.device | None = None,
) -> CLIPZeroShotClassifier:
    """Load CLIP zero-shot classifier matching exp_001 model_id when available."""
    registry = discover_available_models(outputs_dir)
    model_id = str(registry["clip_zeroshot"]["model_id"])
    return CLIPZeroShotClassifier(model_id=model_id, device=device)
