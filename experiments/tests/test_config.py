from pathlib import Path
import tempfile
import unittest
import yaml

from experiments.config import load_config


def _base_config() -> dict:
    return {
        "experiment": {"name": "test_exp", "seed": 42, "output_dir": "out"},
        "data": {
            "root": "realwaste-main/RealWaste",
            "image_size": 224,
            "train_fraction": 0.8,
            "validation_fraction": 0.1,
            "test_fraction": 0.1,
        },
        "model": {
            "hf_model_id": "facebook/dinov3-vitb16-pretrain-lvd1689m",
            "freeze_backbone": True,
            "projection_hidden_dim": 512,
            "projection_dim": 256,
            "dropout": 0.2,
        },
        "training": {"device": "auto", "epochs": 5},
    }


class ConfigValidationTest(unittest.TestCase):
    def _load_dict(self, payload: dict) -> dict:
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "cfg.yaml"
            path.write_text(yaml.safe_dump(payload), encoding="utf-8")
            return load_config(path)

    def test_dinov2_patch14_image_size_224_is_valid(self) -> None:
        cfg = _base_config()
        cfg["model"]["hf_model_id"] = "facebook/dinov2-base"
        cfg["model"]["patch_size"] = 14
        cfg["data"]["image_size"] = 224
        loaded = self._load_dict(cfg)
        self.assertEqual(loaded["model"]["patch_size"], 14)

    def test_invalid_patch_size_raises(self) -> None:
        cfg = _base_config()
        cfg["model"]["patch_size"] = 14
        cfg["data"]["image_size"] = 225
        with self.assertRaises(ValueError):
            self._load_dict(cfg)

    def test_lora_and_unfrozen_backbone_allowed(self) -> None:
        cfg = _base_config()
        cfg["model"]["freeze_backbone"] = False
        cfg["model"]["lora"] = {
            "enabled": True,
            "r": 8,
            "lora_alpha": 16,
            "lora_dropout": 0.1,
            "target_modules": ["q_proj", "v_proj"],
        }
        loaded = self._load_dict(cfg)
        self.assertFalse(loaded["model"]["freeze_backbone"])
        self.assertEqual(loaded["model"]["lora"]["r"], 8)

    def test_invalid_split_fractions_raise(self) -> None:
        cfg = _base_config()
        cfg["data"]["test_fraction"] = 0.25
        with self.assertRaises(ValueError):
            self._load_dict(cfg)


if __name__ == "__main__":
    unittest.main()
