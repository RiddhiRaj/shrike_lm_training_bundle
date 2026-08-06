from __future__ import annotations

import contextlib
import io
import unittest
import tempfile
import wave
from pathlib import Path

import numpy as np
import onnx
import torch

from shrike_tasks import kws
from shrike_tasks.kws import FeatureConfig, KWSNet, LogMel, ModelConfig, confusion_metrics


class KwsModelTests(unittest.TestCase):
    def test_feature_and_model_shapes(self) -> None:
        features = FeatureConfig()
        extractor = LogMel(features)
        waveform = torch.zeros((2, features.clip_samples))
        values = extractor(waveform)
        self.assertEqual(tuple(values.shape), (2, 1, features.n_mels, features.frames))
        logits = KWSNet(ModelConfig())(values)
        self.assertEqual(tuple(logits.shape), (2, 12))
        self.assertTrue(torch.isfinite(logits).all())

    def test_onnx_export(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "kws.onnx"
            kws.export_onnx_model(KWSNet(ModelConfig()), FeatureConfig(), output, torch.device("cpu"))
            model = onnx.load(output)
            onnx.checker.check_model(model)
            self.assertEqual(model.graph.input[0].name, "features")
            self.assertEqual(model.graph.output[0].name, "logits")

    def test_confusion_metrics(self) -> None:
        confusion = torch.eye(12, dtype=torch.int64)
        metrics = confusion_metrics(confusion)
        self.assertEqual(metrics["accuracy"], 1.0)
        self.assertEqual(metrics["macro_f1"], 1.0)

    @staticmethod
    def _write_tone(path: Path, frequency: float) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        time = np.arange(16000, dtype=np.float32) / 16000.0
        values = (np.sin(2 * np.pi * frequency * time) * 4000).astype("<i2")
        with wave.open(str(path), "wb") as handle:
            handle.setnchannels(1)
            handle.setsampwidth(2)
            handle.setframerate(16000)
            handle.writeframes(values.tobytes())

    def test_end_to_end_smoke_run(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "speech"
            validation: list[str] = []
            testing: list[str] = []
            for label_index, label in enumerate(kws.DEFAULT_LABELS[2:] + ["maybe"]):
                for split_index, split in enumerate(("train", "validation", "test")):
                    relative = f"{label}/{label}_{split}.wav"
                    self._write_tone(source / relative, 200 + label_index * 40 + split_index)
                    if split == "validation":
                        validation.append(relative)
                    elif split == "test":
                        testing.append(relative)
            self._write_tone(source / "_background_noise_/room.wav", 100)
            (source / "validation_list.txt").write_text("\n".join(validation) + "\n", encoding="utf-8")
            (source / "testing_list.txt").write_text("\n".join(testing) + "\n", encoding="utf-8")

            config = {
                "recipe": "bumblebee-kws",
                "_config_path": str(root / "configs/fixture.yaml"),
                "prepare": {"work_dir": "bumblebee_kws", "source_dir": str(source), "seed": 1},
                "features": {"n_mels": 8},
                "model": {"channels": 4, "blocks": 1, "classes": 12},
                "train": {
                    "seed": 1,
                    "output_dir": "bumblebee_kws/runs/smoke",
                    "epochs": 1,
                    "batch_size": 8,
                    "workers": 0,
                    "require_cuda": False,
                },
                "evaluate": {
                    "split": "test",
                    "batch_size": 8,
                    "workers": 0,
                    "output": "bumblebee_kws/runs/smoke/test_metrics.json",
                },
            }
            with contextlib.redirect_stdout(io.StringIO()):
                kws.prepare(config)
                kws.train(config)
            checkpoint = root / "bumblebee_kws/runs/smoke/best.pt"
            self.assertTrue(checkpoint.exists())
            with contextlib.redirect_stdout(io.StringIO()):
                metrics = kws.evaluate(config, checkpoint)
            self.assertEqual(metrics["examples"], 12)


if __name__ == "__main__":
    unittest.main()
