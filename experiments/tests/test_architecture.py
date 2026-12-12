from types import SimpleNamespace
import unittest

import torch
from torch import nn

from experiments.model import FrozenDINOv3Projector, LoRADINOv3Projector


class FakeDINOv3Backbone(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.config = SimpleNamespace(hidden_size=768)
        self.encoder = nn.Linear(3, 768)

    def forward(self, pixel_values: torch.Tensor) -> SimpleNamespace:
        channel_means = pixel_values.mean(dim=(2, 3))
        pooled = self.encoder(channel_means)
        return SimpleNamespace(pooler_output=pooled, last_hidden_state=None)


class FakeDINOv2Backbone(nn.Module):
    def __init__(self, hidden_size: int = 64) -> None:
        super().__init__()
        self.config = SimpleNamespace(hidden_size=hidden_size)
        self.proj = nn.Linear(3, hidden_size)

    def forward(self, pixel_values: torch.Tensor) -> SimpleNamespace:
        channel_means = pixel_values.mean(dim=(2, 3))
        cls_token = self.proj(channel_means).unsqueeze(1)
        tokens = cls_token.repeat(1, 5, 1)
        return SimpleNamespace(pooler_output=None, last_hidden_state=tokens)


class FakeAttentionBackbone(nn.Module):
    def __init__(self, hidden_size: int = 32) -> None:
        super().__init__()
        self.config = SimpleNamespace(hidden_size=hidden_size)
        self.embed = nn.Linear(3, hidden_size)
        self.q_proj = nn.Linear(hidden_size, hidden_size)
        self.v_proj = nn.Linear(hidden_size, hidden_size)

    def forward(self, pixel_values: torch.Tensor) -> SimpleNamespace:
        x = self.embed(pixel_values.mean(dim=(2, 3)))
        pooled = self.q_proj(x) + self.v_proj(x)
        return SimpleNamespace(pooler_output=pooled, last_hidden_state=None)


class ArchitectureZeroTest(unittest.TestCase):
    def test_frozen_backbone_and_output_shapes(self) -> None:
        backbone = FakeDINOv3Backbone()
        model = FrozenDINOv3Projector(
            model_id="synthetic-test-backbone",
            projection_hidden_dim=512,
            projection_dim=256,
            num_classes=9,
            dropout=0.2,
            backbone=backbone,
        )
        logits, embeddings = model(torch.randn(2, 3, 224, 224))

        self.assertEqual(logits.shape, (2, 9))
        self.assertEqual(embeddings.shape, (2, 256))
        self.assertTrue(
            all(not parameter.requires_grad for parameter in backbone.parameters())
        )
        self.assertTrue(
            all(parameter.requires_grad for parameter in model.projector.parameters())
        )
        self.assertTrue(
            all(parameter.requires_grad for parameter in model.classifier.parameters())
        )

    def test_dinov2_last_hidden_state_fallback(self) -> None:
        backbone = FakeDINOv2Backbone(hidden_size=64)
        model = FrozenDINOv3Projector(
            model_id="facebook/dinov2-base",
            projection_hidden_dim=128,
            projection_dim=64,
            num_classes=9,
            dropout=0.1,
            backbone=backbone,
        )
        logits, embeddings = model(torch.randn(3, 3, 224, 224))
        self.assertEqual(logits.shape, (3, 9))
        self.assertEqual(embeddings.shape, (3, 64))

    def test_lora_projector_shapes_and_trainable_params(self) -> None:
        backbone = FakeAttentionBackbone(hidden_size=32)
        model = LoRADINOv3Projector(
            model_id="synthetic-lora-backbone",
            projection_hidden_dim=64,
            projection_dim=32,
            num_classes=9,
            dropout=0.1,
            lora_r=4,
            lora_alpha=8,
            lora_dropout=0.05,
            target_modules=("q_proj", "v_proj"),
            backbone=backbone,
        )
        logits, embeddings = model(torch.randn(2, 3, 224, 224))
        self.assertEqual(logits.shape, (2, 9))
        self.assertEqual(embeddings.shape, (2, 32))

        lora_trainable = [
            name
            for name, param in model.backbone.named_parameters()
            if param.requires_grad
        ]
        self.assertTrue(len(lora_trainable) > 0)
        self.assertTrue(all("lora_" in name for name in lora_trainable))
        self.assertLess(model.trainable_parameter_count(), model.total_parameter_count())


if __name__ == "__main__":
    unittest.main()
