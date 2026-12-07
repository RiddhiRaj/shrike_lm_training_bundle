#!/usr/bin/env python3
"""Export the trained Shrike LM into the exact flash format used by firmware."""

from __future__ import annotations

import argparse
import __main__
import json
import math
import struct
import sys
import zlib
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

import train_shrike_lm as training


MAGIC = b"SHRKLM1\0"
VERSION = 1
HEADER_BYTES = 128
DESC_BYTES = 36
DTYPE_Q4 = 1
DTYPE_F32 = 2
DEFAULT_PROMPT = "Once upon a time, a little robot"


def align(buffer: bytearray, alignment: int = 16) -> None:
    buffer.extend(b"\0" * ((-len(buffer)) % alignment))


def tensor_names(n_layers: int) -> list[str]:
    names = [
        "tok_emb.weight",
        "ple_table.weight",
        "ple_model_proj.weight",
        "ple_proj_norm.weight",
    ]
    suffixes = [
        "attn_norm.weight",
        "attn.q_proj.weight",
        "attn.k_proj.weight",
        "attn.v_proj.weight",
        "attn.o_proj.weight",
        "ffn_norm.weight",
        "ffn.gate.weight",
        "ffn.up.weight",
        "ffn.down.weight",
        "ple_gate.weight",
        "ple_proj.weight",
        "ple_norm.weight",
    ]
    for layer in range(n_layers):
        names.extend(f"blocks.{layer}.{suffix}" for suffix in suffixes)
    names.append("out_norm.weight")
    return names


def quantize_q4(tensor: torch.Tensor, group_size: int) -> tuple[bytes, bytes, int]:
    x = tensor.detach().float().cpu().numpy()
    if x.ndim != 2:
        raise ValueError(f"Q4 tensor must be 2D, got {x.shape}")
    rows, cols = x.shape
    groups = math.ceil(cols / group_size)
    padded = np.zeros((rows, groups * group_size), dtype=np.float32)
    padded[:, :cols] = x
    grouped = padded.reshape(rows, groups, group_size)
    scales = np.maximum(np.max(np.abs(grouped), axis=-1), 1e-8) / 7.0
    scales = scales.astype("<f2")
    scales_f32 = scales.astype(np.float32)
    q = np.rint(grouped / scales_f32[..., None]).clip(-7, 7).astype(np.int8)
    q = q.reshape(rows, groups * group_size)[:, :cols]

    low = (q[:, 0::2] & 0x0F).astype(np.uint8)
    high = ((q[:, 1::2] & 0x0F).astype(np.uint8) << 4)
    packed = (low | high).tobytes(order="C")
    return packed, scales.tobytes(order="C"), groups


def load_checkpoint(path: Path) -> dict:
    # Older checkpoint payloads retain argparse's bound command_train callback.
    __main__.command_train = training.command_train
    return torch.load(path, map_location="cpu", weights_only=False)


def decoded_token_bytes(tokenizer: Tokenizer, token_id: int) -> bytes:
    if token_id < 4:
        return b""
    text = tokenizer.decode([token_id], skip_special_tokens=True)
    return text.encode("utf-8", errors="replace")


def make_golden(
    checkpoint_path: Path,
    tokenizer_path: Path,
    output_dir: Path,
    prompt: str,
    max_new_tokens: int,
) -> tuple[list[int], list[int]]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, _ = training.load_model_checkpoint(
        checkpoint_path,
        device,
        force_quantized=True,
    )
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    bos_id = tokenizer.token_to_id("<bos>")
    eos_id = tokenizer.token_to_id("<eos>")
    assert bos_id is not None and eos_id is not None
    prompt_ids = [bos_id] + tokenizer.encode(prompt, add_special_tokens=False).ids
    inputs = torch.tensor([prompt_ids], dtype=torch.long, device=device)

    captures: dict[str, torch.Tensor] = {}
    hooks = [
        model.blocks[0].attn.register_forward_hook(
            lambda _m, _i, out: captures.__setitem__("layer_0_attn_output", out.detach())
        ),
        model.blocks[0].register_forward_hook(
            lambda _m, _i, out: captures.__setitem__("layer_0_output", out.detach())
        ),
        model.blocks[5].register_forward_hook(
            lambda _m, _i, out: captures.__setitem__("layer_5_output", out.detach())
        ),
        model.out_norm.register_forward_hook(
            lambda _m, _i, out: captures.__setitem__("final_norm", out.detach())
        ),
    ]

    with torch.no_grad():
        tok_weight = model.quantized_tok_weight()
        captures["embedding_output"] = F.embedding(inputs, tok_weight).detach()
        logits, _ = model(inputs)
        captures["final_logits"] = logits.detach()
        generated = model.generate(
            inputs,
            max_new_tokens=max_new_tokens,
            temperature=0,
            top_k=1,
            eos_id=eos_id,
        )

    for hook in hooks:
        hook.remove()

    output_dir.mkdir(parents=True, exist_ok=True)
    np.asarray(prompt_ids, dtype="<u2").tofile(output_dir / "input_tokens.bin")
    for name, tensor in captures.items():
        tensor.float().cpu().numpy().astype("<f4").tofile(output_dir / f"{name}.bin")

    last_logits = captures["final_logits"][0, -1].float().cpu()
    values, indices = torch.topk(last_logits, k=10)
    top_tokens = [
        {
            "id": int(token_id),
            "logit": float(value),
            "text": tokenizer.decode([int(token_id)], skip_special_tokens=True),
        }
        for value, token_id in zip(values, indices)
    ]
    generated_ids = generated[0].tolist()
    new_ids = generated_ids[len(prompt_ids) :]
    decoded = tokenizer.decode(
        [token_id for token_id in generated_ids if token_id not in (bos_id, eos_id)],
        skip_special_tokens=True,
    )
    (output_dir / "expected_top_tokens.json").write_text(
        json.dumps(top_tokens, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (output_dir / "expected_generated_tokens.json").write_text(
        json.dumps(
            {
                "prompt": prompt,
                "prompt_tokens": prompt_ids,
                "generated_tokens": new_ids,
                "decoded": decoded,
                "decoding": {"temperature": 0, "top_k": 1},
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    return prompt_ids, new_ids


def export(args: argparse.Namespace) -> None:
    checkpoint_path = Path(args.checkpoint)
    tokenizer_path = Path(args.tokenizer)
    output_path = Path(args.output)
    golden_dir = Path(args.golden_dir)

    checkpoint = load_checkpoint(checkpoint_path)
    cfg = training.ModelConfig(**checkpoint["model_config"])
    state = checkpoint["model"]
    names = tensor_names(cfg.n_layers)
    if set(names) != set(state):
        missing = sorted(set(names) - set(state))
        extra = sorted(set(state) - set(names))
        raise RuntimeError(f"Unexpected checkpoint tensors; missing={missing}, extra={extra}")

    prompt_ids, generated_ids = make_golden(
        checkpoint_path,
        tokenizer_path,
        golden_dir,
        args.prompt,
        args.max_new_tokens,
    )
    tokenizer = Tokenizer.from_file(str(tokenizer_path))

    descriptor_start = HEADER_BYTES
    prefix_bytes = HEADER_BYTES + len(names) * DESC_BYTES
    buffer = bytearray(prefix_bytes)
    align(buffer)

    prompt_offset = len(buffer)
    buffer.extend(np.asarray(prompt_ids, dtype="<u2").tobytes())
    align(buffer)

    vocab_index_offset = len(buffer)
    buffer.extend(b"\0" * ((cfg.vocab_size + 1) * 4))
    vocab_data_offset = len(buffer)
    vocab_offsets = [0]
    for token_id in range(cfg.vocab_size):
        buffer.extend(decoded_token_bytes(tokenizer, token_id))
        vocab_offsets.append(len(buffer) - vocab_data_offset)
    vocab_data_bytes = len(buffer) - vocab_data_offset
    struct.pack_into(
        f"<{cfg.vocab_size + 1}I",
        buffer,
        vocab_index_offset,
        *vocab_offsets,
    )
    align(buffer)

    descriptors: list[tuple[int, ...]] = []
    section_sizes: list[dict[str, object]] = []
    for tensor_id, name in enumerate(names):
        tensor = state[name]
        if tensor.ndim == 2:
            packed, scales, groups = quantize_q4(tensor, cfg.int4_group_size)
            data_offset = len(buffer)
            buffer.extend(packed)
            align(buffer)
            scale_offset = len(buffer)
            buffer.extend(scales)
            align(buffer)
            rows, cols = tensor.shape
            dtype = DTYPE_Q4
            data_bytes = len(packed)
            scale_bytes = len(scales)
        elif tensor.ndim == 1:
            raw = tensor.detach().float().cpu().numpy().astype("<f4").tobytes()
            data_offset = len(buffer)
            buffer.extend(raw)
            align(buffer)
            scale_offset = 0
            scale_bytes = 0
            rows, cols, groups = 1, tensor.numel(), 0
            dtype = DTYPE_F32
            data_bytes = len(raw)
        else:
            raise ValueError(f"Unsupported tensor shape: {name} {tuple(tensor.shape)}")

        descriptors.append(
            (
                tensor_id,
                dtype,
                int(rows),
                int(cols),
                int(groups),
                data_offset,
                data_bytes,
                scale_offset,
                scale_bytes,
            )
        )
        section_sizes.append(
            {
                "id": tensor_id,
                "name": name,
                "shape": list(tensor.shape),
                "dtype": "q4_group128_fp16_scale" if dtype == DTYPE_Q4 else "float32",
                "data_bytes": data_bytes,
                "scale_bytes": scale_bytes,
                "total_bytes": data_bytes + scale_bytes,
            }
        )

    for index, descriptor in enumerate(descriptors):
        struct.pack_into(
            "<9I",
            buffer,
            descriptor_start + index * DESC_BYTES,
            *descriptor,
        )

    file_bytes = len(buffer)
    payload_crc32 = zlib.crc32(buffer[HEADER_BYTES:]) & 0xFFFFFFFF
    header_values = (
        VERSION,
        HEADER_BYTES,
        file_bytes,
        payload_crc32,
        cfg.vocab_size,
        cfg.d_model,
        cfg.n_layers,
        cfg.n_q_heads,
        cfg.n_kv_heads,
        cfg.head_dim,
        cfg.ffn_hidden,
        cfg.ple_dim,
        cfg.max_seq_len,
        cfg.int4_group_size,
        len(names),
        len(prompt_ids),
        prompt_offset,
        vocab_index_offset,
        vocab_data_offset,
        vocab_data_bytes,
    )
    struct.pack_into("<8s20I10I", buffer, 0, MAGIC, *header_values, *([0] * 10))
    assert struct.calcsize("<8s20I10I") == HEADER_BYTES

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(buffer)
    manifest = {
        "format": "SHRKLM1",
        "version": VERSION,
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256_lfs": "08c398677f67ed440f73f6a4390477318ce1b1f5454787a96946737314e9d927",
        "tokenizer": str(tokenizer_path),
        "model_config": checkpoint["model_config"],
        "qat_active": bool(checkpoint.get("qat_active", False)),
        "quantization": {
            "weights": "symmetric signed INT4 [-7, 7]",
            "group_size": cfg.int4_group_size,
            "group_axis": "input dimension",
            "scales": "IEEE-754 binary16",
            "layout": "row-major",
            "nibble_order": "low nibble first",
            "activations": "dynamic symmetric INT8 [-127, 127]",
            "kv_cache": "INT8, FP16 scale per token per KV head",
        },
        "file_bytes": file_bytes,
        "payload_crc32": f"{payload_crc32:08x}",
        "prompt": args.prompt,
        "prompt_tokens": prompt_ids,
        "expected_generated_tokens": generated_ids,
        "vocab_index_bytes": (cfg.vocab_size + 1) * 4,
        "vocab_data_bytes": vocab_data_bytes,
        "sections": section_sizes,
    }
    output_path.with_suffix(".manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Exported {output_path}: {file_bytes:,} bytes ({file_bytes / 2**20:.3f} MiB)")
    print(f"Payload CRC32: {payload_crc32:08x}")
    print(f"Prompt tokens: {prompt_ids}")
    print(f"Golden generated tokens: {generated_ids}")
    for section in section_sizes:
        print(
            f"{section['id']:2d} {section['name']:<40} "
            f"{section['total_bytes']:>9,} bytes"
        )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="models/butterfly-tinystories-12m/runs/final/deploy.pt")
    parser.add_argument("--tokenizer", default="models/butterfly-tinystories-12m/data/tokenizer.json")
    parser.add_argument("--output", default="models/butterfly-tinystories-12m/deployment/model.bin")
    parser.add_argument("--golden-dir", default="models/butterfly-tinystories-12m/deployment/golden")
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--max-new-tokens", type=int, default=24)
    return parser


if __name__ == "__main__":
    export(build_parser().parse_args())
