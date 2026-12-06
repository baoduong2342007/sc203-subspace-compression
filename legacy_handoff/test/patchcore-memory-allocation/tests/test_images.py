"""Optional real-image path smoke test; random weights are not benchmark results."""

import importlib.util
import tempfile
import unittest
from pathlib import Path

import numpy as np

from patchcore_budget.cache import FeatureCache
from patchcore_budget.datasets import prepare_mvtec
from patchcore_budget.selection import ExperimentConfig

HAS_IMAGES = all(
    importlib.util.find_spec(name) is not None for name in ("torch", "torchvision", "PIL")
)


@unittest.skipUnless(HAS_IMAGES, "Optional Torch/Torchvision/Pillow dependencies are not installed")
class ImageTests(unittest.TestCase):
    def test_extract_and_run_on_tiny_mvtec_layout(self):
        from PIL import Image

        from patchcore_budget.features import extract_mvtec
        from patchcore_budget.runner import run_experiment

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            rng = np.random.default_rng(0)
            for split, kind, count in (
                ("train", "good", 4),
                ("test", "good", 1),
                ("test", "crack", 1),
            ):
                folder = root / "bottle" / split / kind
                folder.mkdir(parents=True)
                for i in range(count):
                    image = rng.integers(0, 256, size=(48, 48, 3), dtype=np.uint8)
                    Image.fromarray(image).save(folder / f"{i:03d}.png")
            mask_folder = root / "bottle/ground_truth/crack"
            mask_folder.mkdir(parents=True)
            mask = np.zeros((48, 48), dtype=np.uint8)
            mask[20:28, 20:28] = 255
            Image.fromarray(mask).save(mask_folder / "000_mask.png")
            manifest = root / "manifest.json"
            prepare_mvtec(root, "bottle", manifest)
            cache = root / "cache"
            extract_mvtec(
                manifest,
                root,
                cache,
                backbone="resnet18",
                weights="none",
                image_size=32,
                resize_size=40,
                batch_size=2,
            )
            test = FeatureCache.load(cache / "test.npz", "test")
            self.assertEqual(test.features.shape[-1], 384)
            self.assertEqual(test.masks.shape, (2, 32, 32))
            self.assertFalse(test.metadata["benchmark_eligible_weights"])
            rows = run_experiment(
                cache / "build.npz",
                cache / "calibration.npz",
                cache / "test.npz",
                root / "run",
                ExperimentConfig(
                    dimensions=[2, 4],
                    fixed_dimension=4,
                    budgets_bytes=[8192],
                    methods=["raw", "fixed", "joint"],
                ),
            )
            self.assertTrue(rows)
