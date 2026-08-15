#!/usr/bin/env python3
"""Encode text as a Shrike-fi serial prompt command."""

from __future__ import annotations

import argparse
from pathlib import Path

from transformers import AutoTokenizer


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompt", required=True, help="Text to encode")
    parser.add_argument(
        "--model-id",
        # Do not resolve this path: Hub snapshots use symlinks whose targets
        # live in a separate blob directory without the neighboring tokenizer.
        default=str(Path(__file__).parent),
        help="Local model directory or Hugging Face model ID",
    )
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(
        args.model_id,
        trust_remote_code=True,
    )
    token_ids = tokenizer(args.prompt).input_ids
    print("p " + " ".join(map(str, token_ids)))


if __name__ == "__main__":
    main()
