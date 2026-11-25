from __future__ import annotations

from typing import Any

import torch
from torch import nn
from transformers import AutoModel


class FrozenDINOv3Projector(nn.Module):
    """Architecture 0: frozen DINOv3 backbone plus trainable 256-D MLP head."""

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
            pooled = output.pooler_output
            if pooled is None:
                pooled = output.last_hidden_state[:, 0]
        embedding = self.projector(pooled)
        logits = self.classifier(embedding)
        return logits, embedding

    def trainable_parameters(self) -> list[nn.Parameter]:
        return [parameter for parameter in self.parameters() if parameter.requires_grad]

    def trainable_parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.trainable_parameters())

    def head_state_dict(self) -> dict[str, Any]:
        return {
            "projector": self.projector.state_dict(),
            "classifier": self.classifier.state_dict(),
        }
