from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

from peft import LoraConfig, get_peft_model
import torch
from torch import nn
from transformers import AutoModel


def _extract_pooled_features(output: Any) -> torch.Tensor:
    pooled = getattr(output, "pooler_output", None)
    if pooled is None:
        pooled = output.last_hidden_state[:, 0]
    return pooled


class FrozenDINOv3Projector(nn.Module):
    """Frozen ViT backbone (DINOv3 or DINOv2) plus trainable 256-D MLP head."""

    def __init__(
        self,
        model_id: str,
        projection_hidden_dim: int,
        projection_dim: int,
        num_classes: int,
        dropout: float,
        backbone: nn.Module | None = None,
    ) -> None:
        super().__init__()
        self.model_id = model_id
        self.backbone = backbone or AutoModel.from_pretrained(model_id)
        for parameter in self.backbone.parameters():
            parameter.requires_grad = False
        self.backbone.eval()

        hidden_size = int(self.backbone.config.hidden_size)
        self.projector = nn.Sequential(
            nn.Linear(hidden_size, projection_hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(projection_hidden_dim, projection_dim),
            nn.LayerNorm(projection_dim),
        )
        self.classifier = nn.Linear(projection_dim, num_classes)

    def train(self, mode: bool = True) -> "FrozenDINOv3Projector":
        super().train(mode)
        self.backbone.eval()
        return self

    def forward(self, pixel_values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        with torch.no_grad():
            output = self.backbone(pixel_values=pixel_values)
            pooled = _extract_pooled_features(output)
        embedding = self.projector(pooled)
        logits = self.classifier(embedding)
        return logits, embedding

    def trainable_parameters(self) -> list[nn.Parameter]:
        return [parameter for parameter in self.parameters() if parameter.requires_grad]

    def trainable_parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.trainable_parameters())

    def total_parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())

    def head_state_dict(self) -> dict[str, Any]:
        return {
            "projector": self.projector.state_dict(),
            "classifier": self.classifier.state_dict(),
        }


FrozenVisionProjector = FrozenDINOv3Projector


class LoRADINOv3Projector(nn.Module):
    """DINOv3/ViT backbone adapted with PEFT LoRA plus trainable 256-D MLP head."""

    def __init__(
        self,
        model_id: str,
        projection_hidden_dim: int,
        projection_dim: int,
        num_classes: int,
        dropout: float,
        lora_r: int = 8,
        lora_alpha: int = 16,
        lora_dropout: float = 0.1,
        target_modules: Sequence[str] = ("q_proj", "v_proj"),
        backbone: nn.Module | None = None,
    ) -> None:
        super().__init__()
        self.model_id = model_id
        base_backbone = backbone or AutoModel.from_pretrained(model_id)
        lora_config = LoraConfig(
            r=int(lora_r),
            lora_alpha=int(lora_alpha),
            lora_dropout=float(lora_dropout),
            target_modules=list(target_modules),
            bias="none",
        )
        self.backbone = get_peft_model(base_backbone, lora_config)

        hidden_size = int(self.backbone.config.hidden_size)
        self.projector = nn.Sequential(
            nn.Linear(hidden_size, projection_hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(projection_hidden_dim, projection_dim),
            nn.LayerNorm(projection_dim),
        )
        self.classifier = nn.Linear(projection_dim, num_classes)

    def forward(self, pixel_values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        output = self.backbone(pixel_values=pixel_values)
        pooled = _extract_pooled_features(output)
        embedding = self.projector(pooled)
        logits = self.classifier(embedding)
        return logits, embedding

    def trainable_parameters(self) -> list[nn.Parameter]:
        return [parameter for parameter in self.parameters() if parameter.requires_grad]

    def parameter_groups(
        self, lora_lr: float, head_lr: float, weight_decay: float
    ) -> list[dict[str, Any]]:
        lora_params = [p for p in self.backbone.parameters() if p.requires_grad]
        head_params = [
            *self.projector.parameters(),
            *self.classifier.parameters(),
        ]
        groups: list[dict[str, Any]] = []
        if lora_params:
            groups.append(
                {"params": lora_params, "lr": lora_lr, "weight_decay": weight_decay}
            )
        groups.append(
            {"params": head_params, "lr": head_lr, "weight_decay": weight_decay}
        )
        return groups

    def trainable_parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.trainable_parameters())

    def total_parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())

    def head_state_dict(self) -> dict[str, Any]:
        return {
            "projector": self.projector.state_dict(),
            "classifier": self.classifier.state_dict(),
        }

    def save_lora_adapter(self, save_directory: str | Path) -> None:
        self.backbone.save_pretrained(str(save_directory))
