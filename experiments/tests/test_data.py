import unittest

from PIL import Image

from experiments.data import augment_image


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


if __name__ == "__main__":
    unittest.main()
