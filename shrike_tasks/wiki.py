from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any, Iterator

import numpy as np

from .config import resolve_path


DATASET_REPO = "wikimedia/wikipedia"
DATASET_FILE = "20231101.simple/train-00000-of-00001.parquet"
DATASET_REVISION = "3e1f92c331f318af862b87e2319ed5dc26d80f5d"
SPECIAL_TOKENS = ["<pad>", "<bos>", "<eos>", "<unk>"]


def download_dataset(config: dict[str, Any], raw_dir: Path) -> Path:
    from huggingface_hub import hf_hub_download

    values = config.get("prepare", {})
    raw_dir.mkdir(parents=True, exist_ok=True)
    return Path(
        hf_hub_download(
            repo_id=str(values.get("dataset_repo", DATASET_REPO)),
            filename=str(values.get("dataset_file", DATASET_FILE)),
            revision=str(values.get("revision", DATASET_REVISION)),
            repo_type="dataset",
            local_dir=raw_dir,
        )
    )


def iter_articles(path: Path, max_articles: int = 0) -> Iterator[tuple[str, str]]:
    try:
        import pyarrow.parquet as parquet
    except ImportError as exc:
        raise RuntimeError("SimpleWiki preparation requires pyarrow from requirements.txt") from exc

    source = parquet.ParquetFile(path)
    yielded = 0
    for batch in source.iter_batches(batch_size=512, columns=["id", "title", "text"]):
        values = batch.to_pydict()
        for article_id, title, body in zip(values["id"], values["title"], values["text"]):
            text = f"{title}\n\n{body}".strip()
            if not text:
                continue
            yield str(article_id), text
            yielded += 1
            if max_articles and yielded >= max_articles:
                return


def article_texts(path: Path, max_articles: int = 0) -> Iterator[str]:
    for _, text in iter_articles(path, max_articles):
        yield text


def train_tokenizer(path: Path, output: Path, vocab_size: int, max_articles: int) -> None:
    from tokenizers import Tokenizer, decoders, models, normalizers, pre_tokenizers, trainers

    tokenizer = Tokenizer(models.BPE(unk_token="<unk>"))
    tokenizer.normalizer = normalizers.NFC()
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True)
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=vocab_size, min_frequency=1, show_progress=True, special_tokens=SPECIAL_TOKENS, initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
    tokenizer.train_from_iterator(article_texts(path, max_articles), trainer=trainer, length=max_articles or None)
    if tokenizer.get_vocab_size() != vocab_size:
        raise RuntimeError(f"Tokenizer produced {tokenizer.get_vocab_size()} entries, expected {vocab_size}")
    output.parent.mkdir(parents=True, exist_ok=True)
    tokenizer.save(str(output))
    metadata = {
        "vocab_size": vocab_size,
        "special_tokens": {token: tokenizer.token_to_id(token) for token in SPECIAL_TOKENS},
        "source": f"{DATASET_REPO}/{DATASET_FILE}@{DATASET_REVISION}",
        "max_articles": max_articles,
        "min_frequency": 1,
    }
    output.with_suffix(".meta.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


def split_for(article_id: str, validation_percent: int) -> str:
    value = int.from_bytes(hashlib.sha256(article_id.encode("utf-8")).digest()[:4], "big") % 100
    return "val" if value < validation_percent else "train"


def file_sha256(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            value.update(chunk)
    return value.hexdigest()


def encode(config: dict[str, Any], source: Path, tokenizer_path: Path, data_dir: Path) -> dict[str, Any]:
    from tokenizers import Tokenizer

    values = config.get("prepare", {})
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    bos = tokenizer.token_to_id("<bos>")
    eos = tokenizer.token_to_id("<eos>")
    if bos is None or eos is None:
        raise RuntimeError("Tokenizer lacks BOS/EOS tokens")
    temporary = {name: data_dir / f"{name}.bin.tmp" for name in ("train", "val")}
    handles = {name: path.open("wb") for name, path in temporary.items()}
    stats = {name: {"articles": 0, "tokens": 0} for name in temporary}
    started = time.monotonic()
    batch: list[tuple[str, str]] = []

    def flush() -> None:
        if not batch:
            return
        encodings = tokenizer.encode_batch([text for _, text in batch], add_special_tokens=False)
        for (article_id, _), encoding in zip(batch, encodings):
            split = split_for(article_id, int(values.get("validation_percent", 2)))
            ids = np.asarray([bos, *encoding.ids, eos], dtype=np.uint16)
            ids.tofile(handles[split])
            stats[split]["articles"] += 1
            stats[split]["tokens"] += int(ids.size)
        batch.clear()

    try:
        for item in iter_articles(source, int(values.get("max_articles", 0))):
            batch.append(item)
            if len(batch) >= int(values.get("encode_batch_size", 256)):
                flush()
                total = sum(row["articles"] for row in stats.values())
                if total % 10_000 < int(values.get("encode_batch_size", 256)):
                    tokens = sum(row["tokens"] for row in stats.values())
                    print(f"SimpleWiki: {total:,} articles, {tokens:,} tokens, {tokens / max(1e-6, time.monotonic() - started):,.0f} tok/s", flush=True)
        flush()
    finally:
        for handle in handles.values():
            handle.close()
    for name, path in temporary.items():
        destination = data_dir / f"{name}.bin"
        os.replace(path, destination)
        stats[name]["bytes"] = destination.stat().st_size
    return stats


def prepare(config: dict[str, Any]) -> None:
    values = config.get("prepare", {})
    work_dir = resolve_path(config, values.get("work_dir", "butterfly_simplewiki"))
    data_dir = work_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    source = download_dataset(config, work_dir / "raw")
    tokenizer_path = data_dir / "tokenizer.json"
    if values.get("retrain_tokenizer", False) or not tokenizer_path.exists():
        train_tokenizer(source, tokenizer_path, int(values.get("vocab_size", 12_288)), int(values.get("tokenizer_articles", 0)))
    else:
        print(f"Using existing tokenizer: {tokenizer_path}")
    if values.get("retokenize", False) or not (data_dir / "train.bin").exists() or not (data_dir / "val.bin").exists():
        stats = encode(config, source, tokenizer_path, data_dir)
    else:
        stats = json.loads((data_dir / "data_meta.json").read_text(encoding="utf-8"))["splits"]
    manifest = {
        "dataset": DATASET_REPO,
        "configuration": "20231101.simple",
        "revision": str(values.get("revision", DATASET_REVISION)),
        "license": ["cc-by-sa-3.0", "gfdl"],
        "source_sha256": file_sha256(source),
        "splits": stats,
        "validation_assignment": f"sha256(article_id) mod 100 < {int(values.get('validation_percent', 2))}",
    }
    (data_dir / "data_meta.json").write_text(json.dumps({"splits": stats, "model_config": {"vocab_size": 12_288, "context": 128}}, indent=2) + "\n", encoding="utf-8")
    (data_dir / "dataset.manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))
