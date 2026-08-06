from __future__ import annotations

import contextlib
import io
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from shrike_tasks import vision


class VisionTests(unittest.TestCase):
    def test_model_shape(self) -> None:
        model = vision.PersonNet(vision.VisionModelConfig(stem_channels=4, channels=(4,), strides=(1,)))
        output = model(torch.zeros((2, 3, 32, 32)))
        self.assertEqual(tuple(output.shape), (2, 2))

    def test_prepare_and_train_smoke(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "VOC2012"
            (source / "JPEGImages").mkdir(parents=True)
            (source / "ImageSets/Main").mkdir(parents=True)
            for split in ("train", "val"):
                lines = []
                for index in range(4):
                    image_id = f"{split}_{index}"
                    array = np.full((40, 40, 3), 220 if index % 2 else 20, dtype=np.uint8)
                    Image.fromarray(array).save(source / "JPEGImages" / f"{image_id}.jpg")
                    lines.append(f"{image_id} {1 if index % 2 else -1}")
                (source / "ImageSets/Main" / f"person_{split}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
            config = {
                "recipe": "bumblebee-person",
                "_config_path": str(root / "configs/fixture.yaml"),
                "prepare": {"work_dir": "bumblebee_person", "source_dir": str(source)},
                "images": {"input_size": 32, "resize_size": 36},
                "model": {"stem_channels": 4, "channels": [4], "strides": [1], "classes": 2},
                "train": {"seed": 1, "output_dir": "bumblebee_person/runs/smoke", "epochs": 1, "batch_size": 2, "workers": 0, "require_cuda": False},
                "evaluate": {"split": "val", "batch_size": 2, "workers": 0, "output": "bumblebee_person/runs/smoke/test_metrics.json"},
            }
            with contextlib.redirect_stdout(io.StringIO()):
                vision.prepare(config)
                vision.train(config)
                metrics = vision.evaluate(config, root / "bumblebee_person/runs/smoke/best.pt")
            self.assertEqual(metrics["examples"], 4)
            self.assertTrue((root / "bumblebee_person/data/dataset.manifest.json").exists())


if __name__ == "__main__":
    unittest.main()
