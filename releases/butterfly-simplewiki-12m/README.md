---
language: en
pipeline_tag: text-generation
tags:
  - esp32-s3
  - shrike-fi
  - int4
  - simple-wikipedia
license: other
datasets:
  - wikimedia/wikipedia
---

# Shrike Butterfly SimpleWiki 12M

Butterfly SimpleWiki is an 11,689,632-parameter decoder-only language model
trained from scratch on the November 2023 Simple English Wikipedia snapshot. It
targets the custom Shrike `SHRKLM1` INT4 runtime on an 8 MiB ESP32-S3 without
PSRAM.

The model has a 12,288-token byte-level BPE vocabulary, 128-token context, six
decoder layers, grouped-query attention, tied embeddings, and learned PLE
conditioning. Prompts remain runtime token data and are not stored in PLE.

This is a compact text-completion and embedded-inference research model, not a
reliable encyclopedia or factual assistant. Its short context and tiny parameter
budget can produce inaccurate, outdated, repetitive, or contradictory text.

The checked-in candidate trained for 12,000 optimizer steps over 393,216,000
tokens on an RTX 5070. Its best pre-QAT validation loss was 3.1906 (24.30
perplexity). A deterministic 100-batch check of the deployment checkpoint
measured 3.2855 loss (26.72 perplexity) in floating point and 3.3190 loss (27.63
perplexity) with simulated INT4 weights and INT8 activations. The exported
`SHRKLM1` binary is 6,192,864 bytes (5.91 MiB), below the 8 MiB target.

Exact training and quantization metrics are included in the package. The
repository does not yet declare a model-weight license, so this card uses
`other`. The underlying Wikipedia text is distributed under CC BY-SA 3.0 and
GFDL terms.
