#!/usr/bin/env python3
"""
Shrike-PLE-GQA-12M training pipeline.

Target architecture
-------------------
- Decoder-only causal language model
- vocab_size      = 12,288
- d_model         = 192
- layers          = 6
- query heads     = 6
- KV heads        = 2
- head_dim        = 32
- SwiGLU hidden   = 384
- PLE dimension   = 96 per layer
- context         = 128
- tied token embedding/output head
- 11,689,632 trainable parameters

The final QAT phase simulates:
- group-128 symmetric INT4 weights with FP16 scales
- dynamic per-vector INT8 linear activations
- per-token/per-head INT8 K/V cache values

Commands
--------
Prepare TinyStories V2 GPT-4 data and tokenizer:
    python train_shrike_lm.py prepare --work-dir models/butterfly-tinystories-12m

Train:
    python train_shrike_lm.py train --work-dir models/butterfly-tinystories-12m --run-name final

Resume:
    python train_shrike_lm.py train --work-dir models/butterfly-tinystories-12m --run-name final --resume auto

Sample:
    python train_shrike_lm.py sample \
        --checkpoint models/butterfly-tinystories-12m/runs/final/deploy.pt \
        --prompt "Once upon a time, a little robot"

Evaluate FP and deployment-simulated quantized losses:
    python train_shrike_lm.py quant-check \
        --checkpoint models/butterfly-tinystories-12m/runs/final/deploy.pt \
        --work-dir models/butterfly-tinystories-12m
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import json
import math
import os
import random
import re
import shutil
import sys
import time
import unicodedata
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Iterator, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


SPECIAL_TOKENS = ["<pad>", "<bos>", "<eos>", "<unk>"]
TOKENIZER_MIN_FREQUENCY = 1
DATASET_REPO = "roneneldan/TinyStories"
DATASET_REVISION = "f54c09fd23315a6f9c86f9dc80f725de7d8f9c64"
TRAIN_FILENAME = "TinyStoriesV2-GPT4-train.txt"
VALID_FILENAME = "TinyStoriesV2-GPT4-valid.txt"
STORY_SEPARATOR = "<|endoftext|>"


# -----------------------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------------------

@dataclass
class ModelConfig:
    vocab_size: int = 12_288
    d_model: int = 192
    n_layers: int = 6
    n_q_heads: int = 6
    n_kv_heads: int = 2
    ffn_hidden: int = 384
    ple_dim: int = 96
    max_seq_len: int = 128
    rope_theta: float = 10_000.0
    norm_eps: float = 1e-6
    int4_group_size: int = 128

    def validate(self) -> None:
        if self.d_model % self.n_q_heads != 0:
            raise ValueError("d_model must be divisible by n_q_heads")
        if self.n_q_heads % self.n_kv_heads != 0:
            raise ValueError("n_q_heads must be divisible by n_kv_heads")
        if self.head_dim % 2 != 0:
            raise ValueError("head_dim must be even for RoPE")
        if self.vocab_size >= 65_536:
            raise ValueError("The uint16 token dataset requires vocab_size < 65536")

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_q_heads

    @property
    def kv_dim(self) -> int:
        return self.n_kv_heads * self.head_dim


FINAL_CONFIG = ModelConfig()
EXPECTED_PARAMETER_COUNT = 11_689_632


# -----------------------------------------------------------------------------
# Utilities
# -----------------------------------------------------------------------------

def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def atomic_torch_save(obj: object, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def human_count(value: float) -> str:
    units = ["", "K", "M", "B", "T"]
    v = float(value)
    for unit in units:
        if abs(v) < 1000.0:
            return f"{v:.2f}{unit}"
        v /= 1000.0
    return f"{v:.2f}P"


def human_bytes(value: int) -> str:
    units = ["B", "KiB", "MiB", "GiB", "TiB"]
    v = float(value)
    for unit in units:
        if v < 1024.0:
            return f"{v:.2f} {unit}"
        v /= 1024.0
    return f"{v:.2f} PiB"


def require_cuda() -> torch.device:
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is not available. Install a CUDA-enabled PyTorch build suitable "
            "for the RTX 5070, then verify with: "
            "python -c \"import torch; print(torch.cuda.is_available(), torch.version.cuda)\""
        )
    return torch.device("cuda")


def select_amp_dtype(mode: str) -> torch.dtype:
    mode = mode.lower()
    if mode == "bf16":
        if not torch.cuda.is_bf16_supported():
            raise RuntimeError("BF16 was requested, but this PyTorch/GPU setup reports no BF16 support.")
        return torch.bfloat16
    if mode == "fp16":
        return torch.float16
    if mode == "auto":
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    raise ValueError(f"Unknown AMP mode: {mode}")


def make_grad_scaler(enabled: bool):
    # Supports both current and older PyTorch APIs.
    try:
        return torch.amp.GradScaler("cuda", enabled=enabled)
    except (AttributeError, TypeError):
        return torch.cuda.amp.GradScaler(enabled=enabled)


def cosine_lr(
    step: int,
    max_steps: int,
    warmup_steps: int,
    peak_lr: float,
    min_lr: float,
) -> float:
    if step < warmup_steps:
        return peak_lr * float(step + 1) / float(max(1, warmup_steps))
    progress = (step - warmup_steps) / float(max(1, max_steps - warmup_steps))
    progress = min(max(progress, 0.0), 1.0)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + (peak_lr - min_lr) * cosine


# -----------------------------------------------------------------------------
# Dataset preparation
# -----------------------------------------------------------------------------

def clean_story(text: str) -> str:
    text = unicodedata.normalize("NFC", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.splitlines()]
    text = "\n".join(lines)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()

    # Drop unmistakably broken-decoding samples instead of teaching the tiny model
    # common mojibake patterns.
    if "\ufffd" in text:
        return ""
    if any(marker in text for marker in ("â€", "Â", "Ã")):
        return ""
    return text


def iter_stories(
    path: Path,
    max_stories: int = 0,
    chunk_chars: int = 8 * 1024 * 1024,
) -> Iterator[str]:
    """
    Stream stories separated by <|endoftext|> without loading the multi-GB file.

    The first prefix and final suffix are deliberately discarded because the
    source files can contain incomplete edge fragments.
    """
    yielded = 0
    seen_first_separator = False
    buffer = ""

    with path.open("r", encoding="utf-8", errors="replace") as handle:
        while True:
            chunk = handle.read(chunk_chars)
            if not chunk:
                break
            buffer += chunk
            pieces = buffer.split(STORY_SEPARATOR)
            buffer = pieces.pop()

            for piece in pieces:
                if not seen_first_separator:
                    seen_first_separator = True
                    # Usually empty because the file starts with the separator.
                    # If not empty, discarding one edge sample is harmless.
                    continue

                story = clean_story(piece)
                if not story:
                    continue
                yield story
                yielded += 1
                if max_stories and yielded >= max_stories:
                    return

    # Intentionally do not emit `buffer`: it may be an incomplete final story.


def batched(iterator: Iterable[str], batch_size: int) -> Iterator[list[str]]:
    batch: list[str] = []
    for item in iterator:
        batch.append(item)
        if len(batch) >= batch_size:
            yield batch
            batch = []
    if batch:
        yield batch


def download_dataset(raw_dir: Path) -> tuple[Path, Path]:
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        raise RuntimeError(
            "Missing huggingface_hub. Install dependencies from requirements.txt."
        ) from exc

    raw_dir.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {TRAIN_FILENAME} (about 2.23 GB)...", flush=True)
    train_path = Path(
        hf_hub_download(
            repo_id=DATASET_REPO,
            filename=TRAIN_FILENAME,
            revision=DATASET_REVISION,
            repo_type="dataset",
            local_dir=raw_dir,
        )
    )
    print(f"Downloading {VALID_FILENAME} (about 22.5 MB)...", flush=True)
    valid_path = Path(
        hf_hub_download(
            repo_id=DATASET_REPO,
            filename=VALID_FILENAME,
            revision=DATASET_REVISION,
            repo_type="dataset",
            local_dir=raw_dir,
        )
    )
    return train_path, valid_path


def train_tokenizer(
    train_path: Path,
    tokenizer_path: Path,
    vocab_size: int,
    tokenizer_stories: int,
) -> None:
    try:
        from tokenizers import Tokenizer, decoders, models, normalizers, pre_tokenizers, trainers
    except ImportError as exc:
        raise RuntimeError(
            "Missing tokenizers. Install dependencies from requirements.txt."
        ) from exc

    print(
        f"Training a byte-level BPE tokenizer with vocab={vocab_size:,} "
        f"from {tokenizer_stories:,} stories...",
        flush=True,
    )
    tokenizer = Tokenizer(models.BPE(unk_token="<unk>"))
    tokenizer.normalizer = normalizers.NFC()
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(
        add_prefix_space=False,
        use_regex=True,
    )
    tokenizer.decoder = decoders.ByteLevel()

    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        # `vocab_size` is only an upper bound. With min_frequency=2 the
        # documented 10k-story smoke corpus runs out of eligible merges and
        # produces only 10,399 tokens. Keep singleton pairs eligible so both
        # smoke and full preparation can reach the model's fixed vocabulary.
        min_frequency=TOKENIZER_MIN_FREQUENCY,
        show_progress=True,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    story_iterator = iter_stories(train_path, max_stories=tokenizer_stories)
    tokenizer.train_from_iterator(
        story_iterator,
        trainer=trainer,
        length=tokenizer_stories if tokenizer_stories else None,
    )

    actual_vocab = tokenizer.get_vocab_size()
    if actual_vocab != vocab_size:
        raise RuntimeError(
            f"Tokenizer produced vocab={actual_vocab}, expected exactly {vocab_size}. "
            "The tokenizer corpus has too few distinct byte pairs; increase "
            "--tokenizer-stories."
        )

    tokenizer_path.parent.mkdir(parents=True, exist_ok=True)
    tokenizer.save(str(tokenizer_path))

    special_ids = {token: tokenizer.token_to_id(token) for token in SPECIAL_TOKENS}
    meta = {
        "vocab_size": actual_vocab,
        "special_tokens": special_ids,
        "source": str(train_path),
        "tokenizer_stories": tokenizer_stories,
        "min_frequency": TOKENIZER_MIN_FREQUENCY,
    }
    tokenizer_path.with_suffix(".meta.json").write_text(
        json.dumps(meta, indent=2),
        encoding="utf-8",
    )
    print(f"Saved tokenizer to {tokenizer_path}", flush=True)


def encode_dataset_file(
    source_path: Path,
    output_path: Path,
    tokenizer_path: Path,
    max_stories: int = 0,
    encode_batch_size: int = 512,
) -> dict:
    try:
        from tokenizers import Tokenizer
    except ImportError as exc:
        raise RuntimeError(
            "Missing tokenizers. Install dependencies from requirements.txt."
        ) from exc

    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    bos_id = tokenizer.token_to_id("<bos>")
    eos_id = tokenizer.token_to_id("<eos>")
    if bos_id is None or eos_id is None:
        raise RuntimeError("Tokenizer is missing <bos> or <eos>.")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_suffix(output_path.suffix + ".tmp")
    story_count = 0
    token_count = 0
    started = time.time()

    with tmp_path.open("wb") as out:
        source = iter_stories(source_path, max_stories=max_stories)
        for text_batch in batched(source, encode_batch_size):
            encodings = tokenizer.encode_batch(text_batch, add_special_tokens=False)
            flat: list[int] = []
            for encoding in encodings:
                flat.append(bos_id)
                flat.extend(encoding.ids)
                flat.append(eos_id)
                story_count += 1
            ids = np.asarray(flat, dtype=np.uint16)
            ids.tofile(out)
            token_count += int(ids.size)

            if story_count % 20_000 < encode_batch_size:
                rate = token_count / max(1e-6, time.time() - started)
                print(
                    f"{source_path.name}: {story_count:,} stories, "
                    f"{token_count:,} tokens, {rate:,.0f} tok/s",
                    flush=True,
                )

    os.replace(tmp_path, output_path)
    stats = {
        "source": str(source_path),
        "output": str(output_path),
        "stories": story_count,
        "tokens": token_count,
        "bytes": output_path.stat().st_size,
    }
    print(
        f"Wrote {output_path}: {story_count:,} stories, "
        f"{token_count:,} tokens, {human_bytes(output_path.stat().st_size)}",
        flush=True,
    )
    return stats


def command_prepare(args: argparse.Namespace) -> None:
    work_dir = Path(args.work_dir)
    raw_dir = work_dir / "raw"
    data_dir = work_dir / "data"
    tokenizer_path = data_dir / "tokenizer.json"

    train_path, valid_path = download_dataset(raw_dir)

    if args.retrain_tokenizer or not tokenizer_path.exists():
        train_tokenizer(
            train_path=train_path,
            tokenizer_path=tokenizer_path,
            vocab_size=FINAL_CONFIG.vocab_size,
            tokenizer_stories=args.tokenizer_stories,
        )
    else:
        print(f"Using existing tokenizer: {tokenizer_path}", flush=True)

    train_bin = data_dir / "train.bin"
    valid_bin = data_dir / "val.bin"
    stats = {}

    if args.retokenize or not train_bin.exists():
        stats["train"] = encode_dataset_file(
            train_path,
            train_bin,
            tokenizer_path,
            max_stories=args.max_train_stories,
            encode_batch_size=args.encode_batch_size,
        )
    else:
        print(f"Using existing token file: {train_bin}", flush=True)

    if args.retokenize or not valid_bin.exists():
        stats["val"] = encode_dataset_file(
            valid_path,
            valid_bin,
            tokenizer_path,
            max_stories=args.max_val_stories,
            encode_batch_size=args.encode_batch_size,
        )
    else:
        print(f"Using existing token file: {valid_bin}", flush=True)

    metadata_path = data_dir / "data_meta.json"
    existing = {}
    if metadata_path.exists():
        existing = json.loads(metadata_path.read_text(encoding="utf-8"))
    existing.update(stats)
    existing["model_config"] = asdict(FINAL_CONFIG)
    metadata_path.write_text(json.dumps(existing, indent=2), encoding="utf-8")
    print(f"Preparation complete: {work_dir}", flush=True)


# -----------------------------------------------------------------------------
# Quantization-aware primitives
# -----------------------------------------------------------------------------

def fake_quant_weight_int4_ste(
    weight: torch.Tensor,
    group_size: int = 128,
    fp16_scales: bool = True,
) -> torch.Tensor:
    """
    Symmetric signed INT4 fake quantization along the last dimension.

    Quantizer range is [-7, 7]. The returned tensor uses a straight-through
    estimator: forward sees dequantized INT4 values; backward updates the
    original FP32 parameter.
    """
    if weight.ndim < 2:
        return weight

    with torch.no_grad():
        original_shape = weight.shape
        x = weight.detach().float().reshape(-1, original_shape[-1])
        rows, cols = x.shape
        pad = (-cols) % group_size
        if pad:
            x = F.pad(x, (0, pad))

        x = x.reshape(rows, -1, group_size)
        scale = x.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / 7.0
        if fp16_scales:
            scale = scale.to(torch.float16).float()
        q = torch.round(x / scale).clamp_(-7, 7)
        dequant = (q * scale).reshape(rows, -1)[:, :cols]
        dequant = dequant.reshape(original_shape).to(dtype=weight.dtype)

    return weight + (dequant - weight).detach()


def fake_quant_activation_int8_ste(x: torch.Tensor) -> torch.Tensor:
    """
    Dynamic symmetric INT8 fake quantization per vector along the final axis.
    """
    with torch.no_grad():
        xf = x.detach().float()
        scale = xf.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / 127.0
        scale = scale.to(torch.float16).float()
        q = torch.round(xf / scale).clamp_(-127, 127)
        dequant = (q * scale).to(dtype=x.dtype)
    return x + (dequant - x).detach()


def fake_quant_kv_int8_ste(x: torch.Tensor) -> torch.Tensor:
    """
    K/V cache simulation: one dynamic INT8 scale for each B,H,T vector.
    """
    return fake_quant_activation_int8_ste(x)


class QuantLinear(nn.Module):
    def __init__(self, in_features: int, out_features: int, group_size: int):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.group_size = group_size
        self.qat_enabled = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weight = self.weight
        if self.qat_enabled:
            x = fake_quant_activation_int8_ste(x)
            weight = fake_quant_weight_int4_ste(weight, self.group_size)
        return F.linear(x, weight)


# -----------------------------------------------------------------------------
# Model
# -----------------------------------------------------------------------------

class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        normed = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (normed.to(dtype=x.dtype) * self.weight)


def build_rope(
    max_seq_len: int,
    head_dim: int,
    theta: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    inv_freq = 1.0 / (
        theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
    )
    positions = torch.arange(max_seq_len, dtype=torch.float32)
    freqs = torch.outer(positions, inv_freq)
    return freqs.cos(), freqs.sin()


def apply_rope(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    # x: [B, H, T, head_dim], using split-half RoPE to match the ESP32 reference.
    seq_len = x.size(2)
    half = x.size(-1) // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    c = cos[:seq_len][None, None, :, :].to(dtype=x.dtype)
    s = sin[:seq_len][None, None, :, :].to(dtype=x.dtype)
    return torch.cat((x1 * c - x2 * s, x2 * c + x1 * s), dim=-1)


class GQAAttention(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        group = cfg.int4_group_size
        self.q_proj = QuantLinear(cfg.d_model, cfg.n_q_heads * cfg.head_dim, group)
        self.k_proj = QuantLinear(cfg.d_model, cfg.n_kv_heads * cfg.head_dim, group)
        self.v_proj = QuantLinear(cfg.d_model, cfg.n_kv_heads * cfg.head_dim, group)
        self.o_proj = QuantLinear(cfg.d_model, cfg.d_model, group)
        self.qat_enabled = False

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> torch.Tensor:
        batch, seq_len, _ = x.shape
        q = self.q_proj(x).view(
            batch, seq_len, self.cfg.n_q_heads, self.cfg.head_dim
        ).transpose(1, 2)
        k = self.k_proj(x).view(
            batch, seq_len, self.cfg.n_kv_heads, self.cfg.head_dim
        ).transpose(1, 2)
        v = self.v_proj(x).view(
            batch, seq_len, self.cfg.n_kv_heads, self.cfg.head_dim
        ).transpose(1, 2)

        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        if self.qat_enabled:
            k = fake_quant_kv_int8_ste(k)
            v = fake_quant_kv_int8_ste(v)

        # Repeat only for the training attention operation. On the Shrike,
        # the K/V cache stores only n_kv_heads=2 heads.
        repeats = self.cfg.n_q_heads // self.cfg.n_kv_heads
        k_for_attention = k.repeat_interleave(repeats, dim=1)
        v_for_attention = v.repeat_interleave(repeats, dim=1)

        out = F.scaled_dot_product_attention(
            q,
            k_for_attention,
            v_for_attention,
            is_causal=True,
            dropout_p=0.0,
        )
        out = out.transpose(1, 2).contiguous().view(
            batch, seq_len, self.cfg.d_model
        )
        return self.o_proj(out)


class SwiGLU(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        group = cfg.int4_group_size
        self.gate = QuantLinear(cfg.d_model, cfg.ffn_hidden, group)
        self.up = QuantLinear(cfg.d_model, cfg.ffn_hidden, group)
        self.down = QuantLinear(cfg.ffn_hidden, cfg.d_model, group)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down(F.silu(self.gate(x)) * self.up(x))


class DecoderBlock(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.attn_norm = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.attn = GQAAttention(cfg)
        self.ffn_norm = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.ffn = SwiGLU(cfg)

        self.ple_gate = QuantLinear(cfg.d_model, cfg.ple_dim, cfg.int4_group_size)
        self.ple_proj = QuantLinear(cfg.ple_dim, cfg.d_model, cfg.int4_group_size)
        self.ple_norm = RMSNorm(cfg.d_model, cfg.norm_eps)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        ple: torch.Tensor,
    ) -> torch.Tensor:
        x = x + self.attn(self.attn_norm(x), cos, sin)
        x = x + self.ffn(self.ffn_norm(x))
        gate = F.gelu(self.ple_gate(x), approximate="tanh")
        x = x + self.ple_norm(self.ple_proj(gate * ple))
        return x


class ShrikeLM(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        cfg.validate()
        self.cfg = cfg
        self.qat_enabled = False

        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.ple_table = nn.Embedding(
            cfg.vocab_size,
            cfg.n_layers * cfg.ple_dim,
        )
        self.ple_model_proj = QuantLinear(
            cfg.d_model,
            cfg.n_layers * cfg.ple_dim,
            cfg.int4_group_size,
        )
        self.ple_proj_norm = RMSNorm(cfg.ple_dim, cfg.norm_eps)
        self.blocks = nn.ModuleList([DecoderBlock(cfg) for _ in range(cfg.n_layers)])
        self.out_norm = RMSNorm(cfg.d_model, cfg.norm_eps)

        cos, sin = build_rope(cfg.max_seq_len, cfg.head_dim, cfg.rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        self.apply(self._init_weights)
        self._apply_residual_init()

        # The PLE branch starts as an exact no-op rather than injecting unit-scale
        # noise before it has learned useful conditioning.
        for block in self.blocks:
            nn.init.zeros_(block.ple_norm.weight)

        budget = self.param_budget()
        if budget["total"] != EXPECTED_PARAMETER_COUNT:
            raise RuntimeError(
                f"Parameter count drifted: {budget['total']:,}; "
                f"expected {EXPECTED_PARAMETER_COUNT:,}."
            )

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, (nn.Linear, QuantLinear)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def _apply_residual_init(self) -> None:
        residual_std = 0.02 / math.sqrt(2 * self.cfg.n_layers)
        for name, parameter in self.named_parameters():
            if (
                name.endswith("o_proj.weight")
                or name.endswith("down.weight")
                or name.endswith("ple_proj.weight")
            ):
                nn.init.normal_(parameter, mean=0.0, std=residual_std)

    def set_qat(self, enabled: bool) -> None:
        self.qat_enabled = bool(enabled)
        for module in self.modules():
            if isinstance(module, QuantLinear):
                module.qat_enabled = self.qat_enabled
            if isinstance(module, GQAAttention):
                module.qat_enabled = self.qat_enabled

    def quantized_tok_weight(self) -> torch.Tensor:
        if not self.qat_enabled:
            return self.tok_emb.weight
        return fake_quant_weight_int4_ste(
            self.tok_emb.weight,
            self.cfg.int4_group_size,
        )

    def quantized_ple_table_weight(self) -> torch.Tensor:
        if not self.qat_enabled:
            return self.ple_table.weight
        return fake_quant_weight_int4_ste(
            self.ple_table.weight,
            self.cfg.int4_group_size,
        )

    def forward(
        self,
        token_ids: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        if token_ids.ndim != 2:
            raise ValueError("token_ids must have shape [batch, sequence]")
        if token_ids.size(1) > self.cfg.max_seq_len:
            raise ValueError(
                f"Sequence length {token_ids.size(1)} exceeds "
                f"max_seq_len={self.cfg.max_seq_len}."
            )

        tok_weight = self.quantized_tok_weight()
        x = F.embedding(token_ids, tok_weight)

        batch, seq_len = token_ids.shape
        contextual = self.ple_model_proj(x) * (self.cfg.d_model ** -0.5)
        contextual = contextual.view(
            batch,
            seq_len,
            self.cfg.n_layers,
            self.cfg.ple_dim,
        )
        contextual = self.ple_proj_norm(contextual)

        table_weight = self.quantized_ple_table_weight()
        table = F.embedding(token_ids, table_weight).view(
            batch,
            seq_len,
            self.cfg.n_layers,
            self.cfg.ple_dim,
        )
        ple = (
            contextual + table * math.sqrt(self.cfg.ple_dim)
        ) * (2.0 ** -0.5)

        for layer_idx, block in enumerate(self.blocks):
            x = block(
                x,
                self.rope_cos,
                self.rope_sin,
                ple[:, :, layer_idx, :],
            )

        x = self.out_norm(x)
        if self.qat_enabled:
            x = fake_quant_activation_int8_ste(x)
        logits = F.linear(x, tok_weight)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.reshape(-1, self.cfg.vocab_size),
                targets.reshape(-1),
            )
        return logits, loss

    def param_budget(self) -> dict[str, int]:
        stream = self.tok_emb.weight.numel()  # tied output head
        table = self.ple_table.weight.numel()

        seen: set[int] = set()
        total = 0
        for parameter in self.parameters():
            if id(parameter) in seen:
                continue
            seen.add(id(parameter))
            total += parameter.numel()

        return {
            "core": total - stream - table,
            "stream": stream,
            "table": table,
            "total": total,
        }

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 0.8,
        top_k: int = 20,
        eos_id: Optional[int] = None,
    ) -> torch.Tensor:
        was_training = self.training
        self.eval()

        generated = input_ids
        for _ in range(max_new_tokens):
            context = generated[:, -self.cfg.max_seq_len :]
            logits, _ = self(context)
            next_logits = logits[:, -1, :]

            if temperature <= 0:
                next_token = torch.argmax(next_logits, dim=-1, keepdim=True)
            else:
                next_logits = next_logits / temperature
                if top_k > 0:
                    values, _ = torch.topk(
                        next_logits,
                        min(top_k, next_logits.size(-1)),
                    )
                    threshold = values[:, [-1]]
                    next_logits = next_logits.masked_fill(
                        next_logits < threshold,
                        -float("inf"),
                    )
                probabilities = F.softmax(next_logits.float(), dim=-1)
                next_token = torch.multinomial(probabilities, num_samples=1)

            generated = torch.cat((generated, next_token), dim=1)
            if eos_id is not None and torch.all(next_token == eos_id):
                break

        self.train(was_training)
        return generated


# -----------------------------------------------------------------------------
# Batching and evaluation
# -----------------------------------------------------------------------------

class MemmapBatcher:
    """
    Disk-friendly random contiguous batches from a uint16 token stream.
    """

    def __init__(
        self,
        path: Path,
        batch_size: int,
        seq_len: int,
        device: torch.device,
        seed: int,
    ):
        self.path = path
        self.data = np.memmap(path, dtype=np.uint16, mode="r")
        self.batch_size = batch_size
        self.seq_len = seq_len
        self.device = device
        self.seed = seed
        self.rng = np.random.default_rng(seed)

        needed = batch_size * (seq_len + 1)
        if len(self.data) <= needed + 1:
            raise ValueError(
                f"{path} has too few tokens ({len(self.data):,}) for "
                f"batch={batch_size}, seq={seq_len}."
            )
        self.max_start = len(self.data) - needed - 1

    def reset(self, seed: Optional[int] = None) -> None:
        self.rng = np.random.default_rng(self.seed if seed is None else seed)

    def next(self) -> tuple[torch.Tensor, torch.Tensor]:
        start = int(self.rng.integers(0, self.max_start))
        count = self.batch_size * (self.seq_len + 1)
        block = np.asarray(
            self.data[start : start + count],
            dtype=np.int64,
        ).reshape(self.batch_size, self.seq_len + 1)

        x = torch.from_numpy(block[:, :-1].copy()).to(
            self.device,
            non_blocking=True,
        )
        y = torch.from_numpy(block[:, 1:].copy()).to(
            self.device,
            non_blocking=True,
        )
        return x, y


@torch.no_grad()
def evaluate(
    model: nn.Module,
    raw_model: ShrikeLM,
    batcher: MemmapBatcher,
    eval_iters: int,
    amp_dtype: torch.dtype,
) -> float:
    raw_model.eval()
    batcher.reset(12345)
    losses: list[float] = []

    for _ in range(eval_iters):
        x, y = batcher.next()
        with torch.autocast(device_type="cuda", dtype=amp_dtype):
            _, loss = model(x, y)
        assert loss is not None
        losses.append(float(loss.item()))

    raw_model.train()
    return float(sum(losses) / len(losses))


def load_tokenizer(path: Path):
    try:
        from tokenizers import Tokenizer
    except ImportError as exc:
        raise RuntimeError(
            "Missing tokenizers. Install dependencies from requirements.txt."
        ) from exc
    return Tokenizer.from_file(str(path))


@torch.no_grad()
def sample_text(
    raw_model: ShrikeLM,
    tokenizer_path: Path,
    prompt: str,
    max_new_tokens: int,
    temperature: float,
    top_k: int,
    device: torch.device,
) -> str:
    tokenizer = load_tokenizer(tokenizer_path)
    bos_id = tokenizer.token_to_id("<bos>")
    eos_id = tokenizer.token_to_id("<eos>")
    if bos_id is None or eos_id is None:
        raise RuntimeError("Tokenizer lacks required special tokens.")

    prompt_ids = tokenizer.encode(prompt, add_special_tokens=False).ids
    ids = torch.tensor(
        [[bos_id] + prompt_ids],
        dtype=torch.long,
        device=device,
    )
    generated = raw_model.generate(
        ids,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=top_k,
        eos_id=eos_id,
    )
    decoded_ids = generated[0].tolist()
    decoded_ids = [
        token_id
        for token_id in decoded_ids
        if token_id not in (bos_id, eos_id)
    ]
    return tokenizer.decode(decoded_ids, skip_special_tokens=True)


# -----------------------------------------------------------------------------
# Optimizer and checkpoints
# -----------------------------------------------------------------------------

def build_optimizer(
    model: ShrikeLM,
    lr: float,
    weight_decay: float,
) -> torch.optim.Optimizer:
    decay: list[nn.Parameter] = []
    no_decay: list[nn.Parameter] = []

    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if (
            parameter.ndim < 2
            or "tok_emb" in name
            or "ple_table" in name
        ):
            no_decay.append(parameter)
        else:
            decay.append(parameter)

    optimizer = torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr=lr,
        betas=(0.9, 0.95),
        eps=1e-8,
        fused=torch.cuda.is_available(),
    )
    print(
        f"Optimizer groups: decay={sum(p.numel() for p in decay):,}, "
        f"no_decay={sum(p.numel() for p in no_decay):,}",
        flush=True,
    )
    return optimizer


def make_checkpoint(
    raw_model: ShrikeLM,
    optimizer: Optional[torch.optim.Optimizer],
    scaler,
    step: int,
    best_float: float,
    best_quant: float,
    qat_active: bool,
    train_args: argparse.Namespace,
    include_optimizer: bool,
) -> dict:
    payload = {
        "model_config": asdict(raw_model.cfg),
        "model": raw_model.state_dict(),
        "step": step,
        "best_float": best_float,
        "best_quant": best_quant,
        "qat_active": qat_active,
        "train_args": vars(train_args),
        "rng": {
            "python": random.getstate(),
            "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        },
    }
    if include_optimizer and optimizer is not None:
        payload["optimizer"] = optimizer.state_dict()
        payload["scaler"] = scaler.state_dict()
    return payload


def restore_rng(checkpoint: dict) -> None:
    rng = checkpoint.get("rng")
    if not rng:
        return
    random.setstate(rng["python"])
    np.random.set_state(rng["numpy"])
    torch.set_rng_state(rng["torch"])
    if torch.cuda.is_available() and rng.get("cuda") is not None:
        torch.cuda.set_rng_state_all(rng["cuda"])


def resolve_resume_path(
    resume: str,
    run_dir: Path,
) -> Optional[Path]:
    if not resume:
        return None
    if resume == "auto":
        candidate = run_dir / "last.pt"
        return candidate if candidate.exists() else None
    path = Path(resume)
    if not path.exists():
        raise FileNotFoundError(f"Resume checkpoint not found: {path}")
    return path


# -----------------------------------------------------------------------------
# Training
# -----------------------------------------------------------------------------

def command_train(args: argparse.Namespace) -> None:
    device = require_cuda()
    seed_everything(args.seed)

    if args.max_steps <= 0:
        raise ValueError("--max-steps must be positive")
    if args.qat_steps < 0 or args.qat_steps >= args.max_steps:
        raise ValueError("--qat-steps must be >=0 and smaller than --max-steps")
    if args.grad_accum <= 0 or args.micro_batch <= 0:
        raise ValueError("--micro-batch and --grad-accum must be positive")

    work_dir = Path(args.work_dir)
    data_dir = work_dir / "data"
    train_bin = data_dir / "train.bin"
    val_bin = data_dir / "val.bin"
    tokenizer_path = data_dir / "tokenizer.json"

    for required in (train_bin, val_bin, tokenizer_path):
        if not required.exists():
            raise FileNotFoundError(
                f"Missing {required}. Run the prepare command first."
            )

    run_dir = work_dir / "runs" / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    log_path = run_dir / "metrics.jsonl"

    cfg = dataclasses.replace(FINAL_CONFIG)
    raw_model = ShrikeLM(cfg).to(device)
    budget = raw_model.param_budget()

    amp_dtype = select_amp_dtype(args.amp)
    scaler = make_grad_scaler(enabled=(amp_dtype == torch.float16))
    optimizer = build_optimizer(raw_model, args.lr, args.weight_decay)

    start_step = 0
    best_float = float("inf")
    best_quant = float("inf")
    resume_path = resolve_resume_path(args.resume, run_dir)

    if resume_path is not None:
        print(f"Resuming from {resume_path}", flush=True)
        checkpoint = torch.load(
            resume_path,
            map_location=device,
            weights_only=False,
        )
        checkpoint_cfg = ModelConfig(**checkpoint["model_config"])
        if checkpoint_cfg != cfg:
            raise ValueError(
                f"Checkpoint config does not match final config.\n"
                f"checkpoint={checkpoint_cfg}\ncurrent={cfg}"
            )
        raw_model.load_state_dict(checkpoint["model"])
        if "optimizer" in checkpoint:
            optimizer.load_state_dict(checkpoint["optimizer"])
        if "scaler" in checkpoint:
            scaler.load_state_dict(checkpoint["scaler"])
        start_step = int(checkpoint["step"]) + 1
        best_float = float(checkpoint.get("best_float", float("inf")))
        best_quant = float(checkpoint.get("best_quant", float("inf")))
        restore_rng(checkpoint)

    train_model: nn.Module = raw_model
    if args.compile:
        print("Compiling model with torch.compile...", flush=True)
        train_model = torch.compile(raw_model, mode=args.compile_mode)

    train_batcher = MemmapBatcher(
        train_bin,
        batch_size=args.micro_batch,
        seq_len=cfg.max_seq_len,
        device=device,
        seed=args.seed + 17,
    )
    val_batcher = MemmapBatcher(
        val_bin,
        batch_size=args.eval_batch,
        seq_len=cfg.max_seq_len,
        device=device,
        seed=12345,
    )

    qat_start = args.max_steps - args.qat_steps if args.qat_steps else args.max_steps
    effective_tokens = args.micro_batch * cfg.max_seq_len * args.grad_accum
    total_tokens = effective_tokens * args.max_steps

    print("=" * 80)
    print(f"GPU                : {torch.cuda.get_device_name(0)}")
    print(f"PyTorch / CUDA     : {torch.__version__} / {torch.version.cuda}")
    print(f"AMP dtype          : {str(amp_dtype).replace('torch.', '')}")
    print(f"Model parameters   : {budget['total']:,}")
    print(f"  dense core       : {budget['core']:,}")
    print(f"  tied head/table  : {budget['stream']:,}")
    print(f"  PLE table        : {budget['table']:,}")
    print(f"Micro batch        : {args.micro_batch}")
    print(f"Gradient accumulate: {args.grad_accum}")
    print(f"Tokens/update      : {effective_tokens:,}")
    print(f"Planned tokens     : {total_tokens:,} ({human_count(total_tokens)})")
    print(f"QAT starts         : step {qat_start:,}")
    print(f"Run directory      : {run_dir}")
    print("=" * 80, flush=True)

    raw_model.train()
    t0 = time.time()
    last_log_time = t0
    running_loss = 0.0
    running_steps = 0
    previous_qat = None

    for step in range(start_step, args.max_steps):
        qat_active = step >= qat_start
        if qat_active != previous_qat:
            raw_model.set_qat(qat_active)
            phase = "QAT: INT4 weights + INT8 activations/KV" if qat_active else "BF16 pretraining"
            print(f"\nEntering phase: {phase} at step {step:,}\n", flush=True)
            previous_qat = qat_active

        lr = cosine_lr(
            step=step,
            max_steps=args.max_steps,
            warmup_steps=args.warmup_steps,
            peak_lr=args.lr,
            min_lr=args.min_lr,
        )
        for group in optimizer.param_groups:
            group["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        accumulated_loss = 0.0

        for _ in range(args.grad_accum):
            x, y = train_batcher.next()
            with torch.autocast(device_type="cuda", dtype=amp_dtype):
                _, loss = train_model(x, y)
                assert loss is not None
                scaled_loss = loss / args.grad_accum

            scaler.scale(scaled_loss).backward()
            accumulated_loss += float(loss.detach().item())

        scaler.unscale_(optimizer)
        grad_norm = torch.nn.utils.clip_grad_norm_(
            raw_model.parameters(),
            args.grad_clip,
        )
        scaler.step(optimizer)
        scaler.update()

        step_loss = accumulated_loss / args.grad_accum
        running_loss += step_loss
        running_steps += 1

        if args.desktop_yield_ms > 0:
            # Synchronize before sleeping so this actually creates an idle GPU gap.
            torch.cuda.synchronize()
            time.sleep(args.desktop_yield_ms / 1000.0)

        if step % args.log_every == 0 or step == args.max_steps - 1:
            now = time.time()
            elapsed = max(1e-6, now - last_log_time)
            interval_steps = max(1, running_steps)
            tokens_per_second = effective_tokens * interval_steps / elapsed
            average_loss = running_loss / interval_steps
            memory = torch.cuda.max_memory_allocated() / (1024 ** 3)
            print(
                f"step {step:6d}/{args.max_steps} | "
                f"phase {'qat' if qat_active else 'bf16':4s} | "
                f"loss {average_loss:.4f} | "
                f"lr {lr:.3e} | "
                f"grad {float(grad_norm):.3f} | "
                f"{tokens_per_second:,.0f} tok/s | "
                f"VRAM {memory:.2f} GiB",
                flush=True,
            )
            running_loss = 0.0
            running_steps = 0
            last_log_time = now

        should_eval = (
            step % args.eval_every == 0
            or step == args.max_steps - 1
            or step == qat_start
        )
        if should_eval:
            val_loss = evaluate(
                train_model,
                raw_model,
                val_batcher,
                args.eval_iters,
                amp_dtype,
            )
            perplexity = math.exp(min(val_loss, 20.0))
            tokens_seen = (step + 1) * effective_tokens
            metric = {
                "step": step,
                "phase": "qat" if qat_active else "bf16",
                "train_loss": step_loss,
                "val_loss": val_loss,
                "perplexity": perplexity,
                "lr": lr,
                "tokens_seen": tokens_seen,
                "wall_seconds": time.time() - t0,
            }
            with log_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(metric) + "\n")

            print(
                f"EVAL step {step:6d} | phase={metric['phase']} | "
                f"val={val_loss:.4f} | ppl={perplexity:.2f} | "
                f"tokens={human_count(tokens_seen)}",
                flush=True,
            )

            improved = False
            if qat_active:
                if val_loss < best_quant:
                    best_quant = val_loss
                    improved = True
                    target = run_dir / "best_qat.pt"
                else:
                    target = None
            else:
                if val_loss < best_float:
                    best_float = val_loss
                    improved = True
                    target = run_dir / "best_float.pt"
                else:
                    target = None

            if improved and target is not None:
                payload = make_checkpoint(
                    raw_model=raw_model,
                    optimizer=None,
                    scaler=scaler,
                    step=step,
                    best_float=best_float,
                    best_quant=best_quant,
                    qat_active=qat_active,
                    train_args=args,
                    include_optimizer=False,
                )
                atomic_torch_save(payload, target)
                print(f"Saved improved checkpoint: {target}", flush=True)

        if step % args.save_every == 0 or step == args.max_steps - 1:
            payload = make_checkpoint(
                raw_model=raw_model,
                optimizer=optimizer,
                scaler=scaler,
                step=step,
                best_float=best_float,
                best_quant=best_quant,
                qat_active=qat_active,
                train_args=args,
                include_optimizer=True,
            )
            atomic_torch_save(payload, run_dir / "last.pt")

        if (
            args.sample_every > 0
            and (step % args.sample_every == 0 or step == args.max_steps - 1)
        ):
            try:
                text = sample_text(
                    raw_model=raw_model,
                    tokenizer_path=tokenizer_path,
                    prompt=args.sample_prompt,
                    max_new_tokens=args.sample_tokens,
                    temperature=0.8,
                    top_k=20,
                    device=device,
                )
                print("\n--- sample ---")
                print(text)
                print("--- end sample ---\n", flush=True)
            except Exception as exc:
                print(f"Sampling failed without stopping training: {exc}", flush=True)

    best_qat_path = run_dir / "best_qat.pt"
    best_float_path = run_dir / "best_float.pt"
    deploy_source = best_qat_path if best_qat_path.exists() else best_float_path
    if deploy_source.exists():
        shutil.copy2(deploy_source, run_dir / "deploy.pt")
        print(f"Deployment checkpoint: {run_dir / 'deploy.pt'}", flush=True)
    else:
        shutil.copy2(run_dir / "last.pt", run_dir / "deploy.pt")
        print("No best checkpoint existed; copied last.pt to deploy.pt.", flush=True)

    print(
        f"Training complete. best_float={best_float:.4f}, "
        f"best_quant={best_quant:.4f}",
        flush=True,
    )


# -----------------------------------------------------------------------------
# Loading, sampling and quantization check
# -----------------------------------------------------------------------------

def load_model_checkpoint(
    checkpoint_path: Path,
    device: torch.device,
    force_quantized: Optional[bool] = None,
) -> tuple[ShrikeLM, dict]:
    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False,
    )
    cfg = ModelConfig(**checkpoint["model_config"])
    model = ShrikeLM(cfg).to(device)
    model.load_state_dict(checkpoint["model"])
    quantized = bool(checkpoint.get("qat_active", False))
    if force_quantized is not None:
        quantized = force_quantized
    model.set_qat(quantized)
    model.eval()
    return model, checkpoint


def command_sample(args: argparse.Namespace) -> None:
    device = require_cuda()
    checkpoint_path = Path(args.checkpoint)
    model, checkpoint = load_model_checkpoint(
        checkpoint_path,
        device,
        force_quantized=args.quantized if args.quantized else None,
    )

    if args.tokenizer:
        tokenizer_path = Path(args.tokenizer)
    else:
        # Expected layout: work_dir/runs/run_name/checkpoint.pt
        tokenizer_path = checkpoint_path.parents[2] / "data" / "tokenizer.json"

    if not tokenizer_path.exists():
        raise FileNotFoundError(
            f"Tokenizer not found: {tokenizer_path}. Supply --tokenizer explicitly."
        )

    text = sample_text(
        raw_model=model,
        tokenizer_path=tokenizer_path,
        prompt=args.prompt,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        device=device,
    )
    print(text)


def command_quant_check(args: argparse.Namespace) -> None:
    device = require_cuda()
    checkpoint_path = Path(args.checkpoint)
    work_dir = Path(args.work_dir)
    val_bin = work_dir / "data" / "val.bin"
    if not val_bin.exists():
        raise FileNotFoundError(f"Missing {val_bin}")

    model, checkpoint = load_model_checkpoint(
        checkpoint_path,
        device,
        force_quantized=False,
    )
    amp_dtype = select_amp_dtype(args.amp)
    batcher = MemmapBatcher(
        val_bin,
        batch_size=args.eval_batch,
        seq_len=model.cfg.max_seq_len,
        device=device,
        seed=12345,
    )

    model.set_qat(False)
    fp_loss = evaluate(model, model, batcher, args.eval_iters, amp_dtype)

    model.set_qat(True)
    quant_loss = evaluate(model, model, batcher, args.eval_iters, amp_dtype)

    fp_perplexity = math.exp(min(fp_loss, 20.0))
    quant_perplexity = math.exp(min(quant_loss, 20.0))
    quant_delta = quant_loss - fp_loss
    print(f"FP validation loss       : {fp_loss:.6f}")
    print(f"INT4/INT8 simulated loss : {quant_loss:.6f}")
    print(f"Quantization delta       : {quant_delta:+.6f}")
    print(f"FP perplexity            : {fp_perplexity:.4f}")
    print(f"Quantized perplexity     : {quant_perplexity:.4f}")

    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(
                {
                    "checkpoint": str(checkpoint_path),
                    "checkpoint_step": int(checkpoint.get("step", -1)),
                    "qat_active": bool(checkpoint.get("qat_active", False)),
                    "validation_batches": args.eval_iters,
                    "float": {"loss": fp_loss, "perplexity": fp_perplexity},
                    "simulated_int4_int8": {
                        "loss": quant_loss,
                        "perplexity": quant_perplexity,
                    },
                    "quantization_loss_delta": quant_delta,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        print(f"Metrics written to       : {output_path}")


def command_info(_: argparse.Namespace) -> None:
    model = ShrikeLM(FINAL_CONFIG)
    budget = model.param_budget()
    print(json.dumps({
        "config": asdict(FINAL_CONFIG),
        "parameters": budget,
        "expected_total": EXPECTED_PARAMETER_COUNT,
    }, indent=2))


# -----------------------------------------------------------------------------
# CLI
# -----------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train the final Shrike-PLE-GQA-12M language model."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    prepare = subparsers.add_parser(
        "prepare",
        help="Download TinyStories, train tokenizer and create uint16 token files.",
    )
    prepare.add_argument("--work-dir", default="models/butterfly-tinystories-12m")
    prepare.add_argument(
        "--tokenizer-stories",
        type=int,
        default=300_000,
        help="Number of stories used to learn the 12,288-token BPE vocabulary.",
    )
    prepare.add_argument("--encode-batch-size", type=int, default=512)
    prepare.add_argument(
        "--max-train-stories",
        type=int,
        default=0,
        help="0 means all stories. Use a small number only for smoke tests.",
    )
    prepare.add_argument(
        "--max-val-stories",
        type=int,
        default=0,
        help="0 means all validation stories.",
    )
    prepare.add_argument("--retrain-tokenizer", action="store_true")
    prepare.add_argument("--retokenize", action="store_true")
    prepare.set_defaults(func=command_prepare)

    train = subparsers.add_parser(
        "train",
        help="Train and checkpoint the final model.",
    )
    train.add_argument("--work-dir", default="models/butterfly-tinystories-12m")
    train.add_argument("--run-name", default="final")
    train.add_argument("--resume", default="", help="Path, 'auto', or empty.")
    train.add_argument("--seed", type=int, default=1337)

    train.add_argument("--max-steps", type=int, default=25_000)
    train.add_argument("--warmup-steps", type=int, default=500)
    train.add_argument("--qat-steps", type=int, default=1_500)
    train.add_argument("--micro-batch", type=int, default=32)
    train.add_argument("--grad-accum", type=int, default=8)
    train.add_argument("--eval-batch", type=int, default=32)

    train.add_argument("--lr", type=float, default=8e-4)
    train.add_argument("--min-lr", type=float, default=8e-5)
    train.add_argument("--weight-decay", type=float, default=0.1)
    train.add_argument("--grad-clip", type=float, default=1.0)
    train.add_argument(
        "--amp",
        choices=["auto", "bf16", "fp16"],
        default="auto",
    )

    train.add_argument("--log-every", type=int, default=10)
    train.add_argument("--eval-every", type=int, default=250)
    train.add_argument("--eval-iters", type=int, default=40)
    train.add_argument("--save-every", type=int, default=500)
    train.add_argument("--sample-every", type=int, default=1_000)
    train.add_argument("--sample-tokens", type=int, default=80)
    train.add_argument(
        "--sample-prompt",
        default="Once upon a time, a little robot",
    )

    train.add_argument("--compile", action="store_true")
    train.add_argument(
        "--compile-mode",
        choices=["default", "reduce-overhead", "max-autotune"],
        default="default",
    )
    train.add_argument(
        "--desktop-yield-ms",
        type=float,
        default=0.0,
        help=(
            "Synchronize and leave the GPU idle for this many ms after each "
            "optimizer update. Use 10-30 while sharing the desktop."
        ),
    )
    train.set_defaults(func=command_train)

    sample = subparsers.add_parser("sample", help="Generate text from a checkpoint.")
    sample.add_argument("--checkpoint", required=True)
    sample.add_argument("--tokenizer", default="")
    sample.add_argument("--prompt", default="Once upon a time")
    sample.add_argument("--max-new-tokens", type=int, default=120)
    sample.add_argument("--temperature", type=float, default=0.8)
    sample.add_argument("--top-k", type=int, default=20)
    sample.add_argument(
        "--quantized",
        action="store_true",
        help="Force deployment-simulated quantization during generation.",
    )
    sample.set_defaults(func=command_sample)

    quant = subparsers.add_parser(
        "quant-check",
        help="Compare float and simulated deployment quantization losses.",
    )
    quant.add_argument("--checkpoint", required=True)
    quant.add_argument("--work-dir", default="models/butterfly-tinystories-12m")
    quant.add_argument("--eval-batch", type=int, default=32)
    quant.add_argument("--eval-iters", type=int, default=80)
    quant.add_argument("--output", default="")
    quant.add_argument(
        "--amp",
        choices=["auto", "bf16", "fp16"],
        default="auto",
    )
    quant.set_defaults(func=command_quant_check)

    info = subparsers.add_parser("info", help="Print exact architecture and counts.")
    info.set_defaults(func=command_info)

    return parser


def main() -> None:
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "true")
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
