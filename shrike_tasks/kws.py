from __future__ import annotations

import hashlib
import json
import math
import random
import shutil
import tarfile
import time
import urllib.request
import wave
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset


DEFAULT_LABELS = [
    "silence",
    "unknown",
    "yes",
    "no",
    "up",
    "down",
    "left",
    "right",
    "on",
    "off",
    "stop",
    "go",
]


@dataclass(frozen=True)
class FeatureConfig:
    sample_rate: int = 16_000
    clip_samples: int = 16_000
    n_fft: int = 512
    win_length: int = 480
    hop_length: int = 160
    n_mels: int = 40
    f_min: float = 20.0
    f_max: float = 7_600.0
    log_floor: float = 1e-6

    @property
    def frames(self) -> int:
        return 1 + (self.clip_samples - self.n_fft) // self.hop_length


@dataclass(frozen=True)
class ModelConfig:
    channels: int = 48
    blocks: int = 4
    classes: int = 12


def repo_root(config: dict[str, Any]) -> Path:
    return Path(config["_config_path"]).parent.parent


def resolve_path(config: dict[str, Any], value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else repo_root(config) / path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def download(url: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    with urllib.request.urlopen(url) as response, temporary.open("wb") as output:
        total = int(response.headers.get("Content-Length", "0"))
        copied = 0
        while chunk := response.read(1024 * 1024):
            output.write(chunk)
            copied += len(chunk)
            if total:
                print(f"\rDownloading {copied / 2**20:.1f}/{total / 2**20:.1f} MiB", end="", flush=True)
    print()
    temporary.replace(destination)


def read_split_list(path: Path) -> set[str]:
    return {
        line.strip().replace("\\", "/")
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    }


def build_index(source_dir: Path, seed: int, silence_fraction: float, unknown_fraction: float) -> dict[str, list[dict[str, Any]]]:
    validation = read_split_list(source_dir / "validation_list.txt")
    testing = read_split_list(source_dir / "testing_list.txt")
    wanted = set(DEFAULT_LABELS[2:])
    by_split: dict[str, list[dict[str, Any]]] = {"train": [], "validation": [], "test": []}
    unknown: dict[str, list[dict[str, Any]]] = {key: [] for key in by_split}

    for path in sorted(source_dir.glob("*/*.wav")):
        label = path.parent.name
        if label == "_background_noise_":
            continue
        relative = path.relative_to(source_dir).as_posix()
        split = "validation" if relative in validation else "test" if relative in testing else "train"
        entry = {"kind": "clip", "path": relative, "label": label if label in wanted else "unknown"}
        (by_split if label in wanted else unknown)[split].append(entry)

    rng = random.Random(seed)
    backgrounds = sorted((source_dir / "_background_noise_").glob("*.wav"))
    if not backgrounds:
        raise FileNotFoundError("Speech Commands archive has no _background_noise_ WAV files")

    for split, known_entries in by_split.items():
        rng.shuffle(unknown[split])
        unknown_count = max(1, round(len(known_entries) * unknown_fraction))
        known_entries.extend(unknown[split][:unknown_count])
        silence_count = max(1, round(len(known_entries) * silence_fraction))
        for index in range(silence_count):
            background = backgrounds[index % len(backgrounds)]
            known_entries.append(
                {
                    "kind": "silence",
                    "path": background.relative_to(source_dir).as_posix(),
                    "label": "silence",
                    "offset_seed": rng.randrange(2**31),
                }
            )
        rng.shuffle(known_entries)
    return by_split


def prepare(config: dict[str, Any]) -> None:
    values = config.get("prepare", {})
    work_dir = resolve_path(config, values.get("work_dir", "bumblebee_kws"))
    raw_dir = work_dir / "raw"
    archive = raw_dir / "speech_commands_v0.02.tar.gz"
    source_dir = raw_dir / "speech_commands_v0.02"
    source_override = values.get("source_dir")
    if source_override:
        source_dir = resolve_path(config, source_override)
    elif not (source_dir / "validation_list.txt").exists():
        if not archive.exists():
            download(values["url"], archive)
        source_dir.mkdir(parents=True, exist_ok=True)
        print(f"Extracting {archive}...")
        with tarfile.open(archive, "r:gz") as bundle:
            bundle.extractall(source_dir, filter="data")

    index = build_index(
        source_dir,
        seed=int(values.get("seed", 1337)),
        silence_fraction=float(values.get("silence_fraction", 0.1)),
        unknown_fraction=float(values.get("unknown_fraction", 0.1)),
    )
    data_dir = work_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    for split, entries in index.items():
        (data_dir / f"{split}.json").write_text(json.dumps(entries, indent=2) + "\n", encoding="utf-8")
    manifest = {
        "dataset": "Speech Commands v0.02",
        "source": str(values.get("source_dir") or values.get("url", source_dir)),
        "archive_sha256": sha256(archive) if archive.exists() else None,
        "license": "Creative Commons Attribution 4.0",
        "labels": DEFAULT_LABELS,
        "splits": {name: len(entries) for name, entries in index.items()},
        "feature_config": asdict(FeatureConfig(**config.get("features", {}))),
    }
    (data_dir / "dataset.manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))


def read_wav(path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as handle:
        channels = handle.getnchannels()
        sample_width = handle.getsampwidth()
        sample_rate = handle.getframerate()
        frames = handle.readframes(handle.getnframes())
    if channels != 1 or sample_width != 2:
        raise ValueError(f"Expected mono 16-bit PCM WAV: {path}")
    samples = np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0
    return samples, sample_rate


class SpeechCommandsDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    def __init__(
        self,
        source_dir: Path,
        index_path: Path,
        features: FeatureConfig,
        training: bool,
        seed: int,
    ):
        self.source_dir = source_dir
        self.entries = json.loads(index_path.read_text(encoding="utf-8"))
        self.features = features
        self.training = training
        self.seed = seed
        self.label_to_id = {label: index for index, label in enumerate(DEFAULT_LABELS)}
        self.backgrounds = (
            [read_wav(path)[0] for path in sorted((source_dir / "_background_noise_").glob("*.wav"))]
            if training
            else []
        )

    def __len__(self) -> int:
        return len(self.entries)

    def _fit(self, samples: np.ndarray, rng: random.Random) -> np.ndarray:
        length = self.features.clip_samples
        if len(samples) < length:
            left = rng.randrange(length - len(samples) + 1) if self.training else (length - len(samples)) // 2
            return np.pad(samples, (left, length - len(samples) - left))
        if len(samples) > length:
            start = rng.randrange(len(samples) - length + 1) if self.training else (len(samples) - length) // 2
            return samples[start : start + length]
        return samples

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        entry = self.entries[index]
        rng = random.Random(self.seed + index + (random.randrange(2**20) if self.training else 0))
        samples, sample_rate = read_wav(self.source_dir / entry["path"])
        if sample_rate != self.features.sample_rate:
            raise ValueError(f"Expected {self.features.sample_rate} Hz, got {sample_rate}: {entry['path']}")
        if entry["kind"] == "silence":
            if len(samples) <= self.features.clip_samples:
                samples = self._fit(samples, rng)
            else:
                limit = len(samples) - self.features.clip_samples
                start = random.Random(entry["offset_seed"]).randrange(limit + 1)
                samples = samples[start : start + self.features.clip_samples]
            samples = samples * 0.1
        else:
            samples = self._fit(samples, rng)
            if self.training:
                shift = rng.randint(-1600, 1600)
                samples = np.roll(samples, shift)
                if shift > 0:
                    samples[:shift] = 0
                elif shift < 0:
                    samples[shift:] = 0
                samples = samples * rng.uniform(0.8, 1.2)
                if self.backgrounds and rng.random() < 0.8:
                    background = self.backgrounds[rng.randrange(len(self.backgrounds))]
                    background = self._fit(background, rng)
                    speech_rms = float(np.sqrt(np.mean(samples * samples) + 1e-9))
                    noise_rms = float(np.sqrt(np.mean(background * background) + 1e-9))
                    snr_db = rng.uniform(5.0, 25.0)
                    noise_scale = speech_rms / (noise_rms * (10.0 ** (snr_db / 20.0)))
                    samples = samples + background * noise_scale
                samples = np.clip(samples, -1.0, 1.0)
        return torch.from_numpy(samples.copy()), torch.tensor(self.label_to_id[entry["label"]], dtype=torch.long)


def hz_to_mel(value: float) -> float:
    return 2595.0 * math.log10(1.0 + value / 700.0)


def mel_to_hz(value: float) -> float:
    return 700.0 * (10.0 ** (value / 2595.0) - 1.0)


def make_mel_filter(config: FeatureConfig) -> torch.Tensor:
    frequencies = np.linspace(0, config.sample_rate / 2, config.n_fft // 2 + 1)
    mel_points = np.linspace(hz_to_mel(config.f_min), hz_to_mel(config.f_max), config.n_mels + 2)
    hz_points = np.asarray([mel_to_hz(value) for value in mel_points])
    filters = np.zeros((config.n_mels, len(frequencies)), dtype=np.float32)
    for band in range(config.n_mels):
        left, center, right = hz_points[band : band + 3]
        rising = (frequencies - left) / max(center - left, 1e-12)
        falling = (right - frequencies) / max(right - center, 1e-12)
        filters[band] = np.maximum(0.0, np.minimum(rising, falling))
    return torch.from_numpy(filters)


class LogMel(nn.Module):
    def __init__(self, config: FeatureConfig):
        super().__init__()
        self.config = config
        self.register_buffer("window", torch.hann_window(config.win_length))
        self.register_buffer("mel_filter", make_mel_filter(config))

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        spectrum = torch.stft(
            waveform,
            n_fft=self.config.n_fft,
            hop_length=self.config.hop_length,
            win_length=self.config.win_length,
            window=self.window,
            center=False,
            return_complex=True,
        )
        power = spectrum.abs().square()
        mel = torch.einsum("mf,bft->bmt", self.mel_filter, power)
        features = torch.log(torch.clamp(mel, min=self.config.log_floor))
        mean = features.mean(dim=(1, 2), keepdim=True)
        std = features.std(dim=(1, 2), keepdim=True).clamp_min(1e-5)
        return ((features - mean) / std).unsqueeze(1)


class DepthwiseBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.depthwise = nn.Conv2d(channels, channels, 3, padding=1, groups=channels, bias=False)
        self.depthwise_bn = nn.BatchNorm2d(channels)
        self.pointwise = nn.Conv2d(channels, channels, 1, bias=False)
        self.pointwise_bn = nn.BatchNorm2d(channels)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.depthwise_bn(self.depthwise(inputs)))
        return F.relu(self.pointwise_bn(self.pointwise(x)))


class KWSNet(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        self.stem = nn.Sequential(
            nn.Conv2d(1, config.channels, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(config.channels),
            nn.ReLU(),
        )
        self.blocks = nn.Sequential(*[DepthwiseBlock(config.channels) for _ in range(config.blocks)])
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Linear(config.channels, config.classes)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        x = self.blocks(self.stem(inputs))
        return self.classifier(self.pool(x).flatten(1))


def load_data(config: dict[str, Any], split: str, training: bool) -> SpeechCommandsDataset:
    values = config.get("prepare", {})
    work_dir = resolve_path(config, values.get("work_dir", "bumblebee_kws"))
    source_override = values.get("source_dir")
    source_dir = resolve_path(config, source_override) if source_override else work_dir / "raw/speech_commands_v0.02"
    return SpeechCommandsDataset(
        source_dir,
        work_dir / "data" / f"{split}.json",
        FeatureConfig(**config.get("features", {})),
        training,
        int(config.get("train", {}).get("seed", 1337)),
    )


def confusion_metrics(confusion: torch.Tensor) -> dict[str, Any]:
    confusion = confusion.to(torch.float64)
    true_positive = confusion.diag()
    precision = true_positive / confusion.sum(dim=0).clamp_min(1)
    recall = true_positive / confusion.sum(dim=1).clamp_min(1)
    f1 = 2 * precision * recall / (precision + recall).clamp_min(1e-12)
    accuracy = true_positive.sum() / confusion.sum().clamp_min(1)
    return {
        "accuracy": float(accuracy),
        "macro_f1": float(f1.mean()),
        "per_class": {
            label: {"precision": float(precision[i]), "recall": float(recall[i]), "f1": float(f1[i])}
            for i, label in enumerate(DEFAULT_LABELS)
        },
        "confusion": confusion.to(torch.int64).tolist(),
    }


@torch.no_grad()
def evaluate_loader(model: nn.Module, extractor: LogMel, loader: DataLoader, device: torch.device) -> dict[str, Any]:
    model.eval()
    confusion = torch.zeros((len(DEFAULT_LABELS), len(DEFAULT_LABELS)), dtype=torch.int64)
    loss_sum = 0.0
    examples = 0
    for waveforms, labels in loader:
        waveforms, labels = waveforms.to(device), labels.to(device)
        logits = model(extractor(waveforms))
        loss_sum += float(F.cross_entropy(logits, labels, reduction="sum"))
        predictions = logits.argmax(dim=1)
        flat = labels.cpu() * len(DEFAULT_LABELS) + predictions.cpu()
        confusion += torch.bincount(flat, minlength=len(DEFAULT_LABELS) ** 2).reshape(confusion.shape)
        examples += labels.numel()
    result = confusion_metrics(confusion)
    result["loss"] = loss_sum / max(1, examples)
    result["examples"] = examples
    return result


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def atomic_torch_save(payload: dict[str, Any], path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def make_loaders(config: dict[str, Any]) -> tuple[DataLoader, DataLoader]:
    values = config.get("train", {})
    batch_size = int(values.get("batch_size", 128))
    workers = int(values.get("workers", 4))
    train_data = load_data(config, "train", True)
    val_data = load_data(config, "validation", False)
    pin_memory = torch.cuda.is_available()
    train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True, num_workers=workers, pin_memory=pin_memory)
    val_loader = DataLoader(val_data, batch_size=batch_size, shuffle=False, num_workers=workers, pin_memory=pin_memory)
    return train_loader, val_loader


def train(config: dict[str, Any]) -> None:
    values = config.get("train", {})
    seed = int(values.get("seed", 1337))
    seed_all(seed)
    if values.get("require_cuda", False) and not torch.cuda.is_available():
        raise RuntimeError("This config requires CUDA, but PyTorch cannot see a CUDA device")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    feature_config = FeatureConfig(**config.get("features", {}))
    model_config = ModelConfig(**config.get("model", {}))
    extractor = LogMel(feature_config).to(device)
    model = KWSNet(model_config).to(device)
    train_loader, val_loader = make_loaders(config)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(values.get("lr", 3e-3)),
        weight_decay=float(values.get("weight_decay", 1e-4)),
    )
    epochs = int(values.get("epochs", 30))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    output_dir = resolve_path(config, values.get("output_dir", "bumblebee_kws/runs/final"))
    output_dir.mkdir(parents=True, exist_ok=True)
    best_f1 = -1.0
    history: list[dict[str, Any]] = []
    start_epoch = 1
    resume = values.get("resume")
    resume_path = output_dir / "last.pt" if resume == "auto" else resolve_path(config, resume) if resume else None
    if resume_path and resume_path.exists():
        saved = torch.load(resume_path, map_location=device, weights_only=False)
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        history = list(saved.get("history", []))
        best_f1 = max((record["validation"]["macro_f1"] for record in history), default=-1.0)
        start_epoch = int(saved["epoch"]) + 1
        print(f"Resuming {resume_path} at epoch {start_epoch}")
    started = time.monotonic()

    for epoch in range(start_epoch, epochs + 1):
        model.train()
        train_loss = 0.0
        examples = 0
        for waveforms, labels in train_loader:
            waveforms, labels = waveforms.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(extractor(waveforms))
            loss = F.cross_entropy(logits, labels, label_smoothing=float(values.get("label_smoothing", 0.05)))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(values.get("grad_clip", 5.0)))
            optimizer.step()
            train_loss += float(loss.detach()) * labels.numel()
            examples += labels.numel()
        scheduler.step()
        metrics = evaluate_loader(model, extractor, val_loader, device)
        record = {
            "epoch": epoch,
            "train_loss": train_loss / max(1, examples),
            "validation": metrics,
            "lr": optimizer.param_groups[0]["lr"],
            "wall_seconds": time.monotonic() - started,
        }
        history.append(record)
        print(
            json.dumps(
                {
                    "epoch": epoch,
                    "train_loss": record["train_loss"],
                    "validation_loss": metrics["loss"],
                    "validation_accuracy": metrics["accuracy"],
                    "validation_macro_f1": metrics["macro_f1"],
                    "lr": record["lr"],
                    "wall_seconds": record["wall_seconds"],
                }
            ),
            flush=True,
        )
        checkpoint = {
            "recipe": config["recipe"],
            "model": model.state_dict(),
            "model_config": asdict(model_config),
            "feature_config": asdict(feature_config),
            "training_config": dict(values),
            "labels": DEFAULT_LABELS,
            "epoch": epoch,
            "metrics": metrics,
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "history": history,
        }
        atomic_torch_save(checkpoint, output_dir / "last.pt")
        if metrics["macro_f1"] > best_f1:
            best_f1 = metrics["macro_f1"]
            atomic_torch_save(checkpoint, output_dir / "best.pt")
        (output_dir / "metrics.json").write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")


def load_checkpoint(path: Path, device: torch.device) -> tuple[KWSNet, LogMel, dict[str, Any]]:
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    model = KWSNet(ModelConfig(**checkpoint["model_config"])).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    extractor = LogMel(FeatureConfig(**checkpoint["feature_config"])).to(device)
    return model, extractor, checkpoint


def evaluate(config: dict[str, Any], checkpoint_path: Path) -> dict[str, Any]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, extractor, _ = load_checkpoint(checkpoint_path, device)
    values = config.get("evaluate", {})
    dataset = load_data(config, str(values.get("split", "test")), False)
    loader = DataLoader(
        dataset,
        batch_size=int(values.get("batch_size", 128)),
        shuffle=False,
        num_workers=int(values.get("workers", 4)),
    )
    metrics = evaluate_loader(model, extractor, loader, device)
    output = resolve_path(config, values.get("output", "bumblebee_kws/runs/final/test_metrics.json"))
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metrics, indent=2))
    return metrics


def calibration_features(config: dict[str, Any], extractor: LogMel, count: int, device: torch.device) -> list[torch.Tensor]:
    dataset = load_data(config, "train", False)
    generator = torch.Generator().manual_seed(int(config.get("train", {}).get("seed", 1337)))
    loader = DataLoader(dataset, batch_size=1, shuffle=True, num_workers=0, generator=generator)
    values: list[torch.Tensor] = []
    for waveform, _ in loader:
        values.append(extractor(waveform.to(device)).cpu())
        if len(values) >= count:
            break
    return values


def export_onnx_model(model: KWSNet, feature_config: FeatureConfig, output_path: Path, device: torch.device) -> torch.Tensor:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    example = torch.zeros((1, 1, feature_config.n_mels, feature_config.frames), device=device)
    torch.onnx.export(
        model,
        example,
        output_path,
        input_names=["features"],
        output_names=["logits"],
        opset_version=13,
        dynamo=False,
    )
    return example


@torch.no_grad()
def evaluate_quantized_graph(
    graph: Any,
    extractor: LogMel,
    dataset: SpeechCommandsDataset,
    device: torch.device,
    batch_size: int = 128,
) -> dict[str, Any]:
    from esp_ppq import TorchExecutor

    executor = TorchExecutor(graph=graph, device=str(device))
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    confusion = torch.zeros((len(DEFAULT_LABELS), len(DEFAULT_LABELS)), dtype=torch.int64)
    loss_sum = 0.0
    examples = 0
    for waveforms, labels in loader:
        features = extractor(waveforms.to(device))
        logits = torch.cat([executor(sample.unsqueeze(0))[0] for sample in features], dim=0)
        loss_sum += float(F.cross_entropy(logits, labels.to(device), reduction="sum"))
        predictions = logits.argmax(dim=1).cpu()
        flat = labels * len(DEFAULT_LABELS) + predictions
        confusion += torch.bincount(flat, minlength=len(DEFAULT_LABELS) ** 2).reshape(confusion.shape)
        examples += labels.numel()
    metrics = confusion_metrics(confusion)
    metrics["loss"] = loss_sum / max(1, examples)
    metrics["examples"] = examples
    return metrics


def export_espdl(config: dict[str, Any], checkpoint_path: Path | None) -> None:
    values = config.get("export", {})
    checkpoint_path = checkpoint_path or resolve_path(config, values.get("checkpoint", "bumblebee_kws/runs/final/best.pt"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, extractor, checkpoint = load_checkpoint(checkpoint_path, device)
    feature_config = FeatureConfig(**checkpoint["feature_config"])
    output_dir = resolve_path(config, values.get("output_dir", "bumblebee_kws/deployment"))
    output_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = output_dir / "bumblebee_kws.onnx"
    example = export_onnx_model(model, feature_config, onnx_path, device)

    calibration = calibration_features(config, extractor, int(values.get("calibration_samples", 128)), device)
    try:
        from esp_ppq import QuantizationSettingFactory
        from esp_ppq.api import espdl_quantize_onnx
    except ImportError as exc:
        raise RuntimeError("ONNX was exported, but ESP-DL export requires the optional esp-ppq package") from exc

    espdl_path = output_dir / "bumblebee_kws.espdl"
    quant_setting = QuantizationSettingFactory.espdl_setting()
    quant_setting.quantize_activation_setting.calib_algorithm = str(values.get("calibration_algorithm", "percentile"))
    quant_setting.equalization = bool(values.get("equalization", True))
    quant_setting.equalization_setting.iterations = int(values.get("equalization_iterations", 10))
    quant_setting.equalization_setting.opt_level = 1
    quant_setting.equalization_setting.value_threshold = float(values.get("equalization_threshold", 0.0))
    quant_setting.tqt_optimization = int(values.get("tqt_steps", 0)) > 0
    quant_setting.tqt_optimization_setting.steps = int(values.get("tqt_steps", 0))
    quant_setting.tqt_optimization_setting.lr = float(values.get("tqt_lr", 1e-4))
    quant_setting.tqt_optimization_setting.block_size = int(values.get("tqt_block_size", 4))
    quant_setting.tqt_optimization_setting.collecting_device = str(device)
    quantized_graph = espdl_quantize_onnx(
        onnx_import_file=str(onnx_path),
        espdl_export_file=str(espdl_path),
        calib_dataloader=calibration,
        calib_steps=len(calibration),
        input_shape=list(example.shape),
        target="esp32s3",
        num_of_bits=8,
        setting=quant_setting,
        device=str(device),
        error_report=True,
        skip_export=False,
        export_test_values=True,
    )

    test_dataset = load_data(config, "test", False)
    quantized_metrics = evaluate_quantized_graph(quantized_graph, extractor, test_dataset, device)
    float_metrics_path = resolve_path(config, config.get("evaluate", {}).get("output", "bumblebee_kws/runs/final/test_metrics.json"))
    float_metrics = json.loads(float_metrics_path.read_text(encoding="utf-8")) if float_metrics_path.exists() else None
    if float_metrics:
        quantized_metrics["float_accuracy_drop"] = float_metrics["accuracy"] - quantized_metrics["accuracy"]
        quantized_metrics["float_macro_f1_drop"] = float_metrics["macro_f1"] - quantized_metrics["macro_f1"]
        quantized_metrics["release_gate"] = {
            "macro_f1_at_least_0_90": quantized_metrics["macro_f1"] >= 0.90,
            "macro_f1_drop_at_most_0_03": quantized_metrics["float_macro_f1_drop"] <= 0.03,
        }
        quantized_metrics["release_gate"]["passed"] = all(quantized_metrics["release_gate"].values())
    (output_dir / "quantized_test_metrics.json").write_text(
        json.dumps(quantized_metrics, indent=2) + "\n", encoding="utf-8"
    )

    golden_waveform, _ = load_data(config, "test", False)[0]
    with torch.no_grad():
        golden_features = extractor(golden_waveform.unsqueeze(0).to(device))
        golden_logits = model(golden_features)
        from esp_ppq import TorchExecutor

        golden_quantized_logits = TorchExecutor(graph=quantized_graph, device=str(device))(golden_features)[0]
    np.save(output_dir / "golden_features.npy", golden_features.cpu().numpy())
    np.save(output_dir / "golden_logits.npy", golden_logits.cpu().numpy())
    np.save(output_dir / "golden_quantized_logits.npy", golden_quantized_logits.cpu().numpy())
    repo_root = Path(config["_config_path"]).parent.parent.resolve()
    try:
        checkpoint_reference = checkpoint_path.resolve().relative_to(repo_root).as_posix()
    except ValueError:
        checkpoint_reference = str(checkpoint_path)
    manifest = {
        "recipe": config["recipe"],
        "checkpoint": checkpoint_reference,
        "labels": checkpoint["labels"],
        "model_config": checkpoint["model_config"],
        "feature_config": checkpoint["feature_config"],
        "quantization": "ESP32-S3 symmetric power-of-two INT8",
        "quantization_config": {
            "calibration_samples": len(calibration),
            "calibration_algorithm": values.get("calibration_algorithm", "percentile"),
            "equalization": quant_setting.equalization,
            "equalization_iterations": quant_setting.equalization_setting.iterations,
            "tqt_steps": quant_setting.tqt_optimization_setting.steps,
        },
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "onnx": onnx_path.name,
        "espdl": espdl_path.name,
        "onnx_bytes": onnx_path.stat().st_size,
        "espdl_bytes": espdl_path.stat().st_size,
        "float_test_metrics": float_metrics,
        "quantized_test_metrics": quantized_metrics,
    }
    (output_dir / "model.manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "espdl": str(espdl_path),
                "espdl_bytes": manifest["espdl_bytes"],
                "float_macro_f1": float_metrics["macro_f1"] if float_metrics else None,
                "int8_macro_f1": quantized_metrics["macro_f1"],
                "release_gate": quantized_metrics.get("release_gate"),
            },
            indent=2,
        )
    )
