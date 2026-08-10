#!/usr/bin/env python3
"""Build a Hugging Face model repository directory from a Shrike checkpoint."""

from __future__ import annotations

import argparse
import __main__
import json
import shutil
from pathlib import Path

import torch
from safetensors.torch import save_file
from tokenizers import Tokenizer, processors

import train_shrike_lm as training
from shrike_tasks.release import sha256_file


DEFAULT_FILES = (
    "README.md",
    "config.json",
    "configuration_shrike.py",
    "encode_prompt.py",
    "generation_config.json",
    "modeling_shrike.py",
    "special_tokens_map.json",
    "tokenizer_config.json",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--release-files", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--extra", action="append", default=[])
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    checkpoint_path = Path(args.checkpoint)
    tokenizer_path = Path(args.tokenizer)
    release_files = Path(args.release_files)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)

    for name in DEFAULT_FILES:
        shutil.copy2(release_files / name, output / name)
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    tokenizer.post_processor = processors.TemplateProcessing(
        single="<bos> $A",
        pair="<bos> $A $B",
        special_tokens=[("<bos>", 1)],
    )
    tokenizer.save(str(output / "tokenizer.json"))
    for extra in args.extra:
        source = Path(extra)
        shutil.copy2(source, output / source.name)

    # Legacy checkpoints contain an argparse callback bound through __main__.
    __main__.command_train = training.command_train
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state = {name: tensor.detach().contiguous() for name, tensor in checkpoint["model"].items()}
    config = training.ModelConfig(**checkpoint["model_config"])
    rope_cos, rope_sin = training.build_rope(
        config.max_seq_len, config.head_dim, config.rope_theta
    )
    state["rope_cos"] = rope_cos.contiguous()
    state["rope_sin"] = rope_sin.contiguous()
    save_file(
        state,
        output / "model.safetensors",
        metadata={
            "format": "pt",
            "source_checkpoint_sha256": sha256_file(checkpoint_path),
        },
    )

    files = []
    for path in sorted(item for item in output.rglob("*") if item.is_file()):
        if path.name == "release.manifest.json":
            continue
        files.append(
            {
                "path": str(path.relative_to(output)),
                "bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
        )
    (output / "release.manifest.json").write_text(
        json.dumps({"schema_version": 1, "files": files}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(output / "release.manifest.json")


if __name__ == "__main__":
    main()
