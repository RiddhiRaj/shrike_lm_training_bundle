from __future__ import annotations

import hashlib
import json
import math
import os
import random
import tarfile
import time
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageEnhance
from torch.utils.data import DataLoader, Dataset

from .config import resolve_path


VOC2012_URL = "https://thor.robots.ox.ac.uk/pascal/VOC/voc2012/VOCtrainval_11-May-2012.tar"
VOC2012_MD5 = "6cd6e144f989b92b3379bac3b3de84fd"
LABELS = ["no_person", "person"]


@dataclass
class ImageConfig:
    input_size: int = 96
    resize_size: int = 108
    mean: float | tuple[float, float, float] = 0.5
    std: float | tuple[float, float, float] = 0.5

    def __post_init__(self) -> None:
        if isinstance(self.mean, list):
            self.mean = tuple(self.mean)
        if isinstance(self.std, list):
            self.std = tuple(self.std)


@dataclass
class VisionModelConfig:
    architecture: str = "micro_dscnn"
    stem_channels: int = 24
    channels: tuple[int, ...] = (32, 48, 64, 96, 96)
    strides: tuple[int, ...] = (1, 2, 1, 2, 1)
    classes: int = 2

    def __post_init__(self) -> None:
        self.channels = tuple(self.channels)
        self.strides = tuple(self.strides)
        if len(self.channels) != len(self.strides):
            raise ValueError("model channels and strides must have equal length")


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def digest(path: Path, algorithm: str = "sha256") -> str:
    value = hashlib.new(algorithm)
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            value.update(chunk)
    return value.hexdigest()


def download(url: str, output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    request = urllib.request.Request(url, headers={"User-Agent": "shrike-training/1.0"})
    with urllib.request.urlopen(request) as response, temporary.open("wb") as handle:
        total = int(response.headers.get("Content-Length", 0))
        copied = 0
        while chunk := response.read(1024 * 1024):
            handle.write(chunk)
            copied += len(chunk)
            if total:
                print(f"\rDownloading {copied / 2**20:.1f}/{total / 2**20:.1f} MiB", end="", flush=True)
    print()
    os.replace(temporary, output)


def read_person_split(source_dir: Path, split: str) -> list[dict[str, Any]]:
    labels_path = source_dir / "ImageSets" / "Main" / f"person_{split}.txt"
    entries: list[dict[str, Any]] = []
    for line in labels_path.read_text(encoding="utf-8").splitlines():
        image_id, value = line.split()
        entries.append({"path": f"JPEGImages/{image_id}.jpg", "label": int(int(value) > 0)})
    return entries


def prepare(config: dict[str, Any]) -> None:
    values = config.get("prepare", {})
    work_dir = resolve_path(config, values.get("work_dir", "bumblebee_person"))
    archive = work_dir / "raw" / "VOCtrainval_11-May-2012.tar"
    source_override = values.get("source_dir")
    source_dir = resolve_path(config, source_override) if source_override else work_dir / "raw" / "VOCdevkit" / "VOC2012"
    if not (source_dir / "ImageSets/Main/person_train.txt").exists():
        if not archive.exists():
            download(str(values.get("url", VOC2012_URL)), archive)
        expected_md5 = str(values.get("md5", VOC2012_MD5))
        actual_md5 = digest(archive, "md5")
        if expected_md5 and actual_md5 != expected_md5:
            raise RuntimeError(f"VOC archive MD5 mismatch: expected {expected_md5}, got {actual_md5}")
        print(f"Extracting {archive}...", flush=True)
        with tarfile.open(archive) as bundle:
            bundle.extractall(work_dir / "raw", filter="data")

    data_dir = work_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    counts: dict[str, dict[str, int]] = {}
    for split in ("train", "val"):
        entries = read_person_split(source_dir, split)
        (data_dir / f"{split}.json").write_text(json.dumps(entries, indent=2) + "\n", encoding="utf-8")
        positives = sum(entry["label"] for entry in entries)
        counts[split] = {"examples": len(entries), "person": positives, "no_person": len(entries) - positives}
    manifest = {
        "dataset": "PASCAL VOC 2012 train/validation",
        "task": "whole-image person presence",
        "source": str(values.get("source_dir") or values.get("url", VOC2012_URL)),
        "archive_md5": digest(archive, "md5") if archive.exists() else None,
        "labels": LABELS,
        "splits": counts,
        "image_config": asdict(ImageConfig(**config.get("images", {}))),
    }
    (data_dir / "dataset.manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))


class PersonDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    def __init__(self, source_dir: Path, index_path: Path, image_config: ImageConfig, training: bool):
        self.source_dir = source_dir
        self.entries = json.loads(index_path.read_text(encoding="utf-8"))
        self.config = image_config
        self.training = training

    def __len__(self) -> int:
        return len(self.entries)

    def _transform(self, image: Image.Image) -> torch.Tensor:
        size = self.config.input_size
        if self.training:
            resized = self.config.resize_size
            image = image.resize((resized, resized), Image.Resampling.BILINEAR)
            left = random.randint(0, resized - size)
            top = random.randint(0, resized - size)
            image = image.crop((left, top, left + size, top + size))
            if random.random() < 0.5:
                image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            image = ImageEnhance.Brightness(image).enhance(random.uniform(0.8, 1.2))
            image = ImageEnhance.Contrast(image).enhance(random.uniform(0.8, 1.2))
        else:
            image = image.resize((size, size), Image.Resampling.BILINEAR)
        array = np.asarray(image, dtype=np.float32).copy() / 255.0
        tensor = torch.from_numpy(array).permute(2, 0, 1)
        mean = torch.tensor(self.config.mean if isinstance(self.config.mean, tuple) else (self.config.mean,) * 3).view(3, 1, 1)
        std = torch.tensor(self.config.std if isinstance(self.config.std, tuple) else (self.config.std,) * 3).view(3, 1, 1)
        return (tensor - mean) / std

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        entry = self.entries[index]
        with Image.open(self.source_dir / entry["path"]) as image:
            tensor = self._transform(image.convert("RGB"))
        return tensor, torch.tensor(entry["label"], dtype=torch.long)


class DepthwiseBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, 3, stride=stride, padding=1, groups=in_channels, bias=False),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=False),
            nn.Conv2d(in_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=False),
        )

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return self.layers(values)


class PersonNet(nn.Module):
    def __init__(self, config: VisionModelConfig):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, config.stem_channels, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(config.stem_channels),
            nn.ReLU(inplace=False),
        )
        blocks: list[nn.Module] = []
        current = config.stem_channels
        for channels, stride in zip(config.channels, config.strides):
            blocks.append(DepthwiseBlock(current, channels, stride))
            current = channels
        self.blocks = nn.Sequential(*blocks)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Linear(current, config.classes)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        values = self.blocks(self.stem(image))
        return self.classifier(self.pool(values).flatten(1))


class ConvBNReLU(nn.Sequential):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 3, stride: int = 1, groups: int = 1):
        padding = (kernel_size - 1) // 2
        super().__init__(
            nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, groups=groups, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU6(inplace=True),
        )


class InvertedResidual(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int, expand_ratio: int):
        super().__init__()
        hidden = int(round(in_channels * expand_ratio))
        self.use_res_connect = stride == 1 and in_channels == out_channels
        layers: list[nn.Module] = []
        if expand_ratio != 1:
            layers.append(ConvBNReLU(in_channels, hidden, kernel_size=1))
        layers.extend(
            [
                ConvBNReLU(hidden, hidden, stride=stride, groups=hidden),
                nn.Conv2d(hidden, out_channels, 1, bias=False),
                nn.BatchNorm2d(out_channels),
            ]
        )
        self.conv = nn.Sequential(*layers)
        self.out_channels = out_channels
        self._is_cn = stride > 1

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        output = self.conv(values)
        return values + output if self.use_res_connect else output


class MobileNetV2Person(nn.Module):
    def __init__(self, classes: int = 2):
        super().__init__()
        settings = ((1, 16, 1, 1), (6, 24, 2, 2), (6, 32, 3, 2), (6, 64, 4, 2), (6, 96, 3, 1), (6, 160, 3, 2), (6, 320, 1, 1))
        features: list[nn.Module] = [ConvBNReLU(3, 32, stride=2)]
        current = 32
        for expand, channels, repeats, stride in settings:
            for index in range(repeats):
                features.append(InvertedResidual(current, channels, stride if index == 0 else 1, expand))
                current = channels
        features.append(ConvBNReLU(current, 1280, kernel_size=1))
        self.features = nn.Sequential(*features)
        self.classifier = nn.Sequential(nn.Dropout(0.2), nn.Linear(1280, classes))

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        values = self.features(image)
        values = F.adaptive_avg_pool2d(values, (1, 1)).flatten(1)
        return self.classifier(values)


def build_model(config: VisionModelConfig) -> nn.Module:
    if config.architecture == "mobilenet_v2":
        return MobileNetV2Person(config.classes)
    if config.architecture == "micro_dscnn":
        return PersonNet(config)
    raise ValueError(f"Unknown vision architecture: {config.architecture}")


def source_dir(config: dict[str, Any]) -> Path:
    values = config.get("prepare", {})
    if values.get("source_dir"):
        return resolve_path(config, values["source_dir"])
    work_dir = resolve_path(config, values.get("work_dir", "bumblebee_person"))
    return work_dir / "raw" / "VOCdevkit" / "VOC2012"


def load_data(config: dict[str, Any], split: str, training: bool) -> PersonDataset:
    work_dir = resolve_path(config, config.get("prepare", {}).get("work_dir", "bumblebee_person"))
    return PersonDataset(source_dir(config), work_dir / "data" / f"{split}.json", ImageConfig(**config.get("images", {})), training)


def make_loader(dataset: PersonDataset, batch_size: int, workers: int, shuffle: bool) -> DataLoader:
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=workers, pin_memory=torch.cuda.is_available())


def confusion_metrics(confusion: torch.Tensor) -> dict[str, Any]:
    confusion = confusion.cpu().to(torch.float64)
    tp = confusion.diag()
    precision = tp / confusion.sum(0).clamp_min(1)
    recall = tp / confusion.sum(1).clamp_min(1)
    f1 = 2 * precision * recall / (precision + recall).clamp_min(1e-12)
    return {
        "accuracy": float(tp.sum() / confusion.sum().clamp_min(1)),
        "macro_f1": float(f1.mean()),
        "balanced_accuracy": float(recall.mean()),
        "per_class": {
            name: {"precision": float(precision[i]), "recall": float(recall[i]), "f1": float(f1[i])}
            for i, name in enumerate(LABELS)
        },
        "confusion": confusion.to(torch.int64).tolist(),
    }


@torch.no_grad()
def evaluate_loader(model: nn.Module, loader: DataLoader, device: torch.device) -> dict[str, Any]:
    model.eval()
    confusion = torch.zeros((2, 2), dtype=torch.int64)
    loss_sum = 0.0
    examples = 0
    for images, labels in loader:
        images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)
        logits = model(images)
        loss_sum += float(F.cross_entropy(logits, labels, reduction="sum"))
        predictions = logits.argmax(1).cpu()
        flat = labels.cpu() * 2 + predictions
        confusion += torch.bincount(flat, minlength=4).reshape(2, 2)
        examples += labels.numel()
    metrics = confusion_metrics(confusion)
    metrics.update({"loss": loss_sum / max(1, examples), "examples": examples})
    return metrics


def atomic_save(value: Any, path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, temporary)
    os.replace(temporary, path)


def train(config: dict[str, Any]) -> None:
    values = config.get("train", {})
    seed_all(int(values.get("seed", 2026)))
    if values.get("require_cuda", True) and not torch.cuda.is_available():
        raise RuntimeError("Bumblebee Person training requires CUDA, but no CUDA device is visible")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
    model_config = VisionModelConfig(**config.get("model", {}))
    model = build_model(model_config).to(device)
    pretrained_url = values.get("pretrained_url")
    if pretrained_url and not values.get("resume"):
        pretrained_dir = resolve_path(config, values.get("pretrained_dir", "bumblebee_person/pretrained"))
        state = torch.hub.load_state_dict_from_url(str(pretrained_url), model_dir=str(pretrained_dir), map_location="cpu", check_hash=True)
        state = {key: tensor for key, tensor in state.items() if not key.startswith("classifier.1.")}
        missing, unexpected = model.load_state_dict(state, strict=False)
        if set(missing) != {"classifier.1.weight", "classifier.1.bias"} or unexpected:
            raise RuntimeError(f"Unexpected pretrained key mismatch: missing={missing}, unexpected={unexpected}")
        print(f"Loaded ImageNet initialization from {pretrained_url}", flush=True)
    training = load_data(config, "train", True)
    validation = load_data(config, "val", False)
    batch_size = int(values.get("batch_size", 128))
    workers = int(values.get("workers", 4))
    train_loader = make_loader(training, batch_size, workers, True)
    val_loader = make_loader(validation, batch_size, workers, False)
    counts = torch.bincount(torch.tensor([entry["label"] for entry in training.entries]), minlength=2).float()
    class_weights = (counts.sum() / (2 * counts)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(values.get("lr", 2e-3)), weight_decay=float(values.get("weight_decay", 1e-4)))
    epochs = int(values.get("epochs", 60))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=float(values.get("min_lr", 2e-5)))
    output_dir = resolve_path(config, values.get("output_dir", "bumblebee_person/runs/final"))
    output_dir.mkdir(parents=True, exist_ok=True)
    history: list[dict[str, Any]] = []
    best_f1 = -1.0
    start_epoch = 1
    resume = values.get("resume")
    resume_path = output_dir / "last.pt" if resume == "auto" else resolve_path(config, resume) if resume else None
    if resume_path and resume_path.exists():
        saved = torch.load(resume_path, map_location=device, weights_only=False)
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        history = saved.get("history", [])
        best_f1 = max((row["validation"]["macro_f1"] for row in history), default=-1.0)
        start_epoch = saved["epoch"] + 1
    started = time.monotonic()
    amp_dtype = torch.bfloat16 if device.type == "cuda" and torch.cuda.is_bf16_supported() else torch.float16
    for epoch in range(start_epoch, epochs + 1):
        model.train()
        train_loss = 0.0
        examples = 0
        for images, labels in train_loader:
            images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=device.type == "cuda"):
                logits = model(images)
                loss = F.cross_entropy(logits, labels, weight=class_weights, label_smoothing=float(values.get("label_smoothing", 0.02)))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(values.get("grad_clip", 5.0)))
            optimizer.step()
            train_loss += float(loss.detach()) * labels.numel()
            examples += labels.numel()
        scheduler.step()
        metrics = evaluate_loader(model, val_loader, device)
        row = {"epoch": epoch, "train_loss": train_loss / examples, "validation": metrics, "lr": optimizer.param_groups[0]["lr"], "wall_seconds": time.monotonic() - started}
        history.append(row)
        print(json.dumps({"epoch": epoch, "train_loss": row["train_loss"], "val_loss": metrics["loss"], "accuracy": metrics["accuracy"], "macro_f1": metrics["macro_f1"], "lr": row["lr"], "wall_seconds": row["wall_seconds"]}), flush=True)
        checkpoint = {"recipe": config["recipe"], "model": model.state_dict(), "model_config": asdict(model_config), "image_config": asdict(training.config), "labels": LABELS, "epoch": epoch, "metrics": metrics, "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(), "history": history}
        atomic_save(checkpoint, output_dir / "last.pt")
        if metrics["macro_f1"] > best_f1:
            best_f1 = metrics["macro_f1"]
            atomic_save(checkpoint, output_dir / "best.pt")
        (output_dir / "metrics.json").write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")


def load_checkpoint(path: Path, device: torch.device) -> tuple[nn.Module, dict[str, Any]]:
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    model = build_model(VisionModelConfig(**checkpoint["model_config"])).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    return model, checkpoint


def evaluate(config: dict[str, Any], checkpoint_path: Path) -> dict[str, Any]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, _ = load_checkpoint(checkpoint_path, device)
    values = config.get("evaluate", {})
    split = str(values.get("split", "val"))
    loader = make_loader(load_data(config, split, False), int(values.get("batch_size", 128)), int(values.get("workers", 4)), False)
    metrics = evaluate_loader(model, loader, device)
    output = resolve_path(config, values.get("output", "bumblebee_person/runs/final/test_metrics.json"))
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metrics, indent=2))
    return metrics


def export_onnx(model: nn.Module, config: ImageConfig, path: Path, device: torch.device) -> torch.Tensor:
    example = torch.zeros((1, 3, config.input_size, config.input_size), device=device)
    torch.onnx.export(model, example, path, input_names=["image"], output_names=["logits"], opset_version=13, dynamo=False)
    return example


def calibration_images(config: dict[str, Any], count: int) -> list[torch.Tensor]:
    dataset = load_data(config, "train", False)
    generator = torch.Generator().manual_seed(int(config.get("train", {}).get("seed", 2026)))
    loader = DataLoader(dataset, batch_size=1, shuffle=True, num_workers=0, generator=generator)
    values: list[torch.Tensor] = []
    for image, _ in loader:
        values.append(image)
        if len(values) >= count:
            break
    return values


@torch.no_grad()
def evaluate_quantized(graph: Any, dataset: PersonDataset, device: torch.device) -> dict[str, Any]:
    from esp_ppq import TorchExecutor

    executor = TorchExecutor(graph=graph, device=str(device))
    loader = DataLoader(dataset, batch_size=128, shuffle=False, num_workers=0)
    confusion = torch.zeros((2, 2), dtype=torch.int64)
    loss_sum = 0.0
    examples = 0
    for images, labels in loader:
        logits = torch.cat([executor(image.unsqueeze(0).to(device))[0] for image in images], 0)
        loss_sum += float(F.cross_entropy(logits, labels.to(device), reduction="sum"))
        predictions = logits.argmax(1).cpu()
        confusion += torch.bincount(labels * 2 + predictions, minlength=4).reshape(2, 2)
        examples += labels.numel()
    metrics = confusion_metrics(confusion)
    metrics.update({"loss": loss_sum / examples, "examples": examples})
    return metrics


def export_espdl(config: dict[str, Any], checkpoint_path: Path | None) -> None:
    values = config.get("export", {})
    checkpoint_path = checkpoint_path or resolve_path(config, values.get("checkpoint", "bumblebee_person/runs/final/best.pt"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, checkpoint = load_checkpoint(checkpoint_path, device)
    image_config = ImageConfig(**checkpoint["image_config"])
    output_dir = resolve_path(config, values.get("output_dir", "bumblebee_person/deployment"))
    output_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = output_dir / "bumblebee_person.onnx"
    example = export_onnx(model, image_config, onnx_path, device)
    calibration = calibration_images(config, int(values.get("calibration_samples", 256)))
    from esp_ppq import QuantizationSettingFactory, TorchExecutor
    from esp_ppq.api import espdl_quantize_onnx

    setting = QuantizationSettingFactory.espdl_setting()
    setting.quantize_activation_setting.calib_algorithm = str(values.get("calibration_algorithm", "percentile"))
    setting.equalization = bool(values.get("equalization", True))
    setting.equalization_setting.iterations = int(values.get("equalization_iterations", 10))
    setting.equalization_setting.opt_level = 1
    setting.equalization_setting.value_threshold = float(values.get("equalization_threshold", 0.0))
    setting.tqt_optimization = int(values.get("tqt_steps", 0)) > 0
    setting.tqt_optimization_setting.steps = int(values.get("tqt_steps", 0))
    setting.tqt_optimization_setting.lr = float(values.get("tqt_lr", 1e-4))
    setting.tqt_optimization_setting.block_size = int(values.get("tqt_block_size", 4))
    setting.tqt_optimization_setting.collecting_device = str(device)
    espdl_path = output_dir / "bumblebee_person.espdl"
    graph = espdl_quantize_onnx(onnx_import_file=str(onnx_path), espdl_export_file=str(espdl_path), calib_dataloader=calibration, calib_steps=len(calibration), input_shape=list(example.shape), target="esp32s3", num_of_bits=8, setting=setting, device=str(device), error_report=True, skip_export=False, export_test_values=True)
    quantized = evaluate_quantized(graph, load_data(config, str(config.get("evaluate", {}).get("split", "val")), False), device)
    float_path = resolve_path(config, config.get("evaluate", {}).get("output", "bumblebee_person/runs/final/test_metrics.json"))
    floating = json.loads(float_path.read_text(encoding="utf-8")) if float_path.exists() else None
    if floating:
        quantized["float_accuracy_drop"] = floating["accuracy"] - quantized["accuracy"]
        quantized["float_macro_f1_drop"] = floating["macro_f1"] - quantized["macro_f1"]
        quantized["release_gate"] = {"macro_f1_at_least_0_85": quantized["macro_f1"] >= 0.85, "macro_f1_drop_at_most_0_03": quantized["float_macro_f1_drop"] <= 0.03}
        quantized["release_gate"]["passed"] = all(quantized["release_gate"].values())
    (output_dir / "quantized_test_metrics.json").write_text(json.dumps(quantized, indent=2) + "\n", encoding="utf-8")
    golden_image, _ = load_data(config, "val", False)[0]
    golden_image = golden_image.unsqueeze(0).to(device)
    with torch.no_grad():
        float_logits = model(golden_image)
        int8_logits = TorchExecutor(graph=graph, device=str(device))(golden_image)[0]
    np.save(output_dir / "golden_image.npy", golden_image.cpu().numpy())
    np.save(output_dir / "golden_logits.npy", float_logits.cpu().numpy())
    np.save(output_dir / "golden_quantized_logits.npy", int8_logits.cpu().numpy())
    repo_root = Path(config["_config_path"]).parent.parent.resolve()
    try:
        checkpoint_reference = checkpoint_path.resolve().relative_to(repo_root).as_posix()
    except ValueError:
        checkpoint_reference = str(checkpoint_path)
    manifest = {"recipe": config["recipe"], "checkpoint": checkpoint_reference, "labels": LABELS, "model_config": checkpoint["model_config"], "image_config": checkpoint["image_config"], "parameter_count": sum(p.numel() for p in model.parameters()), "quantization": "ESP32-S3 symmetric power-of-two INT8", "calibration_samples": len(calibration), "onnx_bytes": onnx_path.stat().st_size, "espdl_bytes": espdl_path.stat().st_size, "float_metrics": floating, "quantized_metrics": quantized}
    (output_dir / "model.manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"espdl": str(espdl_path), "espdl_bytes": manifest["espdl_bytes"], "float_macro_f1": floating["macro_f1"] if floating else None, "int8_macro_f1": quantized["macro_f1"], "release_gate": quantized.get("release_gate")}, indent=2))
