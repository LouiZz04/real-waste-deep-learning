from types import SimpleNamespace
import unittest

import torch
from torch import nn

from experiments.model import FrozenDINOv3Projector


class FakeDINOv3Backbone(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.config = SimpleNamespace(hidden_size=768)
        self.encoder = nn.Linear(3, 768)

    def forward(self, pixel_values: torch.Tensor) -> SimpleNamespace:
        channel_means = pixel_values.mean(dim=(2, 3))
        pooled = self.encoder(channel_means)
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
        self.assertTrue(all(not parameter.requires_grad for parameter in backbone.parameters()))
        self.assertTrue(all(parameter.requires_grad for parameter in model.projector.parameters()))
        self.assertTrue(all(parameter.requires_grad for parameter in model.classifier.parameters()))


if __name__ == "__main__":
    unittest.main()
