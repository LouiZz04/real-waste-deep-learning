from pathlib import Path
import unittest

from PIL import Image

from experiments.data import Sample, augment_image, stratified_split


class AugmentationTest(unittest.TestCase):
    def test_all_methods_preserve_image_size(self) -> None:
        image = Image.new("RGB", (524, 524), color=(180, 185, 190))
        methods = [
            "color",
            "noise",
            "blur",
            "horizontal_flip",
            "random_resized_crop",
        ]
        for index, method in enumerate(methods):
            with self.subTest(method=method):
                augmented = augment_image(image, method, seed=100 + index)
                self.assertEqual(augmented.size, image.size)


class StratifiedSplitTest(unittest.TestCase):
    def _make_samples(self) -> list[Sample]:
        samples: list[Sample] = []
        for cls, count in [("Glass", 50), ("Metal", 80), ("Plastic", 100)]:
            for idx in range(count):
                samples.append(Sample(path=Path(f"root/{cls}/img_{idx}.jpg"), class_name=cls))
        return samples

    def test_disjoint_and_complete(self) -> None:
        samples = self._make_samples()
        splits = stratified_split(samples, 0.80, 0.10, 0.10, seed=42)
        train_paths = {s.path for s in splits["train"]}
        val_paths = {s.path for s in splits["validation"]}
        test_paths = {s.path for s in splits["test"]}

        self.assertEqual(len(train_paths & val_paths), 0)
        self.assertEqual(len(train_paths & test_paths), 0)
        self.assertEqual(len(val_paths & test_paths), 0)
        self.assertEqual(
            len(train_paths) + len(val_paths) + len(test_paths), len(samples)
        )

    def test_determinism(self) -> None:
        samples = self._make_samples()
        first = stratified_split(samples, 0.80, 0.10, 0.10, seed=42)
        second = stratified_split(samples, 0.80, 0.10, 0.10, seed=42)
        for key in ("train", "validation", "test"):
            self.assertEqual(
                [s.path for s in first[key]],
                [s.path for s in second[key]],
            )


if __name__ == "__main__":
    unittest.main()
