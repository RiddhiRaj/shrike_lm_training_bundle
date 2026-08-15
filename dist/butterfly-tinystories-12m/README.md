---
language: en
pipeline_tag: text-generation
tags:
  - esp32-s3
  - shrike-fi
  - int4
  - tiny-stories
license: other
datasets:
  - roneneldan/TinyStories
---

# Shrike Butterfly TinyStories 12M

Butterfly TinyStories is an 11,689,632-parameter decoder-only language model
trained from scratch on TinyStoriesV2-GPT4. Its deployment artifact is designed
for Shrike-fi's ESP32-S3 with 8 MiB flash and no PSRAM.

This is a constrained storytelling and embedded-inference research model. It is
not a factual assistant, chat model, or safety-critical source of information.

## Architecture

- 6 decoder layers, 192 hidden width, 6 query heads and 2 KV heads
- 12,288-token byte-level BPE vocabulary
- 128-token context
- tied input/output token embeddings and per-layer PLE conditioning
- group-128 signed INT4 weights, dynamic INT8 activations, and INT8 KV cache
- 6,199,216-byte `SHRKLM1` deployment artifact

The PLE table is a learned token/per-layer table. It does not contain the user
prompt. The deployment binary contains a small optional startup prompt for the
standalone firmware demo; new prompts can be encoded on a host and sent as token
IDs over USB serial.

## Training

The production run processed 819,200,000 tokens over 25,000 optimizer steps.
The last 1,500 steps used quantization-aware training. See `metrics.json` and
`model.manifest.json` for evaluation and binary-layout details.

## Use

Encode a prompt for the serial firmware:

```bash
python shrike.py encode-prompt --prompt "Once upon a time"
```

The resulting line begins with `p` and can be pasted into the serial monitor.
For desktop sampling and complete training instructions, use the commands in the
repository's root README.

## Limitations

Generated stories can be repetitive, inconsistent, or inappropriate. The model
has only a 128-token working context and was trained on synthetic children's
stories. Greedy firmware output differs in character from temperature sampling
on a desktop.

The source repository did not yet declare a project-wide model-weight license,
so this card deliberately uses Hugging Face's `other` marker rather than
inventing one. TinyStories is distributed under CDLA-Sharing-1.0.
