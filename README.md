# Shrike model training bundle

This repository contains the reproducible Shrike model families for an ESP32-S3
Shrike-fi with 8 MiB flash and no PSRAM:

- **Butterfly**: generative language models using the custom `SHRKLM1` INT4
  runtime. Recipes now cover TinyStories and Simple English Wikipedia.
- **Bumblebee**: compact task models exported as INT8 ESP-DL artifacts.
  Recipes now cover offline keyword spotting and camera person presence.

Both Butterfly variants have exactly 11,689,632 trainable parameters.

Dataset download locations, pinned revisions, integrity hashes, and restoration
commands are recorded in [`DATASETS.md`](DATASETS.md). Large local dataset
payloads may be safely removed after training.

## Use Shrike-Fi from a PC without an OLED

Connect the 8 MiB Shrike-Fi to a USB data port and close other serial monitors.
The board generates the text. Your PC turns the prompt into token IDs and decodes
the reply as it arrives. Each prompt starts a new completion. The console works
offline once the packages and firmware are installed.

From the repository root, use Python 3.11 or 3.12 in a virtual environment.

```bash
python -m pip install -r requirements-console.txt
```

**First installation** is only needed if the board lacks this USB streaming
firmware or you want to change models. The `--flash` command replaces the
bootloader, partition table, application and model on the specified ESP32-S3. Choose the correct port
(`COM5` on Windows, for example). Back up any existing firmware you need to keep.

```bash
python -m pip install "platformio>=6.1,<7" "esptool>=5,<6"
python shrike.py console --device /dev/ttyACM0 --flash
```

The installer checks the model's size, header and CRC, builds the firmware and
writes the selected model at `0x180000`. It then opens the console and checks
the firmware protocol and model CRC. TinyStories is the default. To use
SimpleWiki, add `--model simplewiki` when flashing and when connecting.
The board waits for input when there is no OLED. With an OLED connected it
still runs the standalone demo unless a USB command is already queued.

**Everyday use** only needs `python shrike.py console`. If there are several
boards, select one with `--device`. At the prompt, try
`Once upon a time, a little robot`. Enter `/bench` for board measurements or
`/quit` to close the port. To generate once, run

```bash
python shrike.py console --prompt "The little dragon found" --max-new-tokens 32
```

The console prints the continuation to standard output and timing to standard
error. The default limit is 24 new tokens. The 128-token context includes the
beginning-of-sequence token, the prompt and the generated tokens. Long prompts
leave less room for output. Generation also stops at the end-of-sequence token.

### How to read the speed measurements

- **Prompt time** includes the first prediction. Intermediate prompt positions
  populate the key and value cache and skip the final vocabulary scan.
- **Decode tokens/s** counts subsequent model steps, including a step that
  predicts end-of-sequence. The console omits this rate if it generates
  no further predictions. USB mode skips OLED updates.
- **`/bench`** runs one full prediction at every position of the stored prompt,
  as in previous firmware. Compare `mean_token_ms` on the same board and model.
  The result also reports `tokens_per_second` and the number of active cores.

The runtime reads eight signed INT4 weights per aligned flash word. It splits
matrix rows across the two cores and falls back to one if the worker cannot
start. It reuses input quantization across related projections and rotary
angles across layers. The weight format and greedy token selection are unchanged.

For host checks, run `python -m unittest discover -s tests -p 'test_c*.py'`.
With a C++20 compiler on Linux, `sh tests/test_runtime.sh` compares generated
token IDs for both models with full and reduced prefill on one and two workers.

## Trained model candidates

Each model folder contains its recipe, model card, dataset metadata, checkpoints,
and device exports. Packaged copies are in `dist/`, and board backups are in
`deployment/backup/`.

| Recipe | Task | Validation result | Deployment artifact |
| --- | --- | --- | --- |
| [`butterfly-tinystories-12m`](models/butterfly-tinystories-12m/) | TinyStories generation | See its packaged metrics | `SHRKLM1` INT4 |
| [`butterfly-simplewiki-12m`](models/butterfly-simplewiki-12m/) | SimpleWiki completion | 26.72 FP / 27.63 quantized perplexity | 5.91 MiB `SHRKLM1` |
| [`bumblebee-kws`](models/bumblebee-kws/) | 12-class speech commands | 0.9495 INT8 macro F1 | 29,984-byte ESP-DL |
| [`bumblebee-person`](models/bumblebee-person/) | Whole-image person presence | 0.8602 INT8 macro F1 | 2,398,864-byte ESP-DL |

The desktop evaluation gates pass for both Bumblebee candidates. Physical
ESP32-S3 latency, memory, and golden-output checks still require a connected
board before either artifact should be called hardware-validated.

## 1. Environment

Use Python 3.11 or 3.12. Install a CUDA-enabled PyTorch wheel suitable for your
RTX 5070 from the official PyTorch installation selector. Then:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt

python - <<'PY'
import torch
print("torch:", torch.__version__)
print("CUDA runtime:", torch.version.cuda)
print("CUDA available:", torch.cuda.is_available())
print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
print("BF16:", torch.cuda.is_bf16_supported() if torch.cuda.is_available() else None)
PY
```

For Bumblebee training and ESP-DL export, install the additional dependencies:

```bash
pip install -r requirements-bumblebee.txt
```

## Unified recipe interface

```bash
python shrike.py recipes
python shrike.py prepare --recipe butterfly-tinystories-12m
python shrike.py train --config models/butterfly-tinystories-12m/recipe.yaml
python shrike.py evaluate \
  --config models/butterfly-tinystories-12m/recipe.yaml \
  --checkpoint models/butterfly-tinystories-12m/runs/final/deploy.pt
python shrike.py export \
  --target shrike-lm \
  --config models/butterfly-tinystories-12m/recipe.yaml
python shrike.py package --config models/butterfly-tinystories-12m/recipe.yaml
```

The original `train_shrike_lm.py` commands remain supported for compatibility.

## Butterfly: confirm the model count

```bash
python train_shrike_lm.py info
```

The total must be exactly `11,689,632`.

## Prepare TinyStories

This downloads approximately 2.25 GB of raw text, trains a 12,288-token
byte-level BPE tokenizer, and writes uint16 token streams.

```bash
python train_shrike_lm.py prepare --work-dir models/butterfly-tinystories-12m
```

For a quick pipeline test first:

```bash
python train_shrike_lm.py prepare \
  --work-dir shrike_smoke \
  --tokenizer-stories 10000 \
  --max-train-stories 20000 \
  --max-val-stories 2000
```

## Smoke-test Butterfly training

```bash
python train_shrike_lm.py train \
  --work-dir shrike_smoke \
  --run-name smoke \
  --max-steps 50 \
  --warmup-steps 5 \
  --qat-steps 10 \
  --micro-batch 8 \
  --grad-accum 1 \
  --eval-batch 8 \
  --eval-every 10 \
  --eval-iters 5 \
  --save-every 10 \
  --sample-every 25
```

## Final Butterfly run on RTX 5070 8 GB

```bash
nice -n 10 python train_shrike_lm.py train \
  --work-dir models/butterfly-tinystories-12m \
  --run-name final \
  --max-steps 25000 \
  --warmup-steps 500 \
  --qat-steps 1500 \
  --micro-batch 32 \
  --grad-accum 8 \
  --eval-batch 32 \
  --desktop-yield-ms 15
```

This processes 819.2 million training tokens:

`25,000 × 32 × 8 × 128 = 819,200,000`

To maximize throughput, remove `--desktop-yield-ms 15`.

If the desktop is still sluggish, use:

```bash
nice -n 15 python train_shrike_lm.py train \
  --work-dir models/butterfly-tinystories-12m \
  --run-name final \
  --resume auto \
  --max-steps 25000 \
  --warmup-steps 500 \
  --qat-steps 1500 \
  --micro-batch 16 \
  --grad-accum 16 \
  --eval-batch 16 \
  --desktop-yield-ms 25
```

The effective token batch remains unchanged.

## Resume after interruption

```bash
python train_shrike_lm.py train \
  --work-dir models/butterfly-tinystories-12m \
  --run-name final \
  --resume auto
```

When resuming, repeat any non-default training arguments used in the original
run, especially `max-steps`, `qat-steps`, `micro-batch`, and `grad-accum`.

## Butterfly outputs

Under `models/butterfly-tinystories-12m/runs/final/`:

- `last.pt`: resumable model, optimizer, scaler and RNG state
- `best_float.pt`: best pre-QAT checkpoint
- `best_qat.pt`: best deployment-simulated checkpoint
- `deploy.pt`: copy of `best_qat.pt` when QAT completed
- `metrics.jsonl`: validation history

## Generate a Butterfly sample

```bash
python train_shrike_lm.py sample \
  --checkpoint models/butterfly-tinystories-12m/runs/final/deploy.pt \
  --prompt "Once upon a time, a little robot" \
  --max-new-tokens 120 \
  --temperature 0.8 \
  --top-k 20
```

## Measure Butterfly quantization damage

```bash
python train_shrike_lm.py quant-check \
  --checkpoint models/butterfly-tinystories-12m/runs/final/deploy.pt \
  --work-dir models/butterfly-tinystories-12m
```

## Prompts are runtime data, not trained weights

The prompt passed to `export_shrike_model.py` is stored as a short token-ID
array for the standalone boot demo. It is not embedded into the model's learned
parameters. In particular, `ple_table.weight` is a learned token/per-layer
embedding table shared by every input, not a stored prompt.

Encode any prompt on the host and paste the resulting `p ...` command into the
firmware serial monitor:

```bash
python shrike.py encode-prompt --prompt "Once upon a time, a small bee"
```

Firmware serial commands are:

- `r`: generate from the default prompt stored in `model.bin`
- `p <token IDs>`: generate from a host-tokenized prompt
- `b`: emit a machine-readable latency and memory benchmark
- `?` returns the USB protocol version and model CRC
- `s <limit> <BOS and prompt token IDs>` streams `SHRIKE_TOKEN` records and a final `SHRIKE_DONE` JSON record

## Bumblebee KWS

The first Bumblebee recipe uses the official Speech Commands v0.02 split and a
small depthwise-separable CNN over 40-band log-mel features.

```bash
python shrike.py prepare --recipe bumblebee-kws
python shrike.py train --config models/bumblebee-kws/recipe.yaml
python shrike.py evaluate \
  --config models/bumblebee-kws/recipe.yaml \
  --checkpoint models/bumblebee-kws/runs/final/best.pt
python shrike.py export \
  --target esp32s3-espdl \
  --config models/bumblebee-kws/recipe.yaml
python shrike.py package --config models/bumblebee-kws/recipe.yaml
```

Training uses CUDA automatically when available and also supports a slower CPU
run. Set `train.resume: auto` to continue an interrupted run from `last.pt`. A
KWS release is accepted only after macro F1 reaches 0.90, INT8 degradation is at
most three percentage points, and the ESP32-S3 reproduces the golden output
without PSRAM.

## Bumblebee Person Presence

The camera recipe fine-tunes ImageNet-initialized MobileNetV2 on the official
PASCAL VOC 2012 person-presence classification splits at 96x96 resolution.

```bash
python shrike.py prepare --recipe bumblebee-person
python shrike.py train --config models/bumblebee-person/recipe.yaml
python shrike.py evaluate \
  --config models/bumblebee-person/recipe.yaml \
  --checkpoint models/bumblebee-person/runs/final/best.pt
python shrike.py export \
  --target esp32s3-espdl \
  --config models/bumblebee-person/recipe.yaml
python shrike.py package --config models/bumblebee-person/recipe.yaml
```

The production config requires CUDA for training. Its export gate checks macro
F1 >= 0.85 and limits INT8 macro-F1 loss to 0.03.

## Butterfly SimpleWiki 12M

This recipe downloads the pinned November 2023 Simple English Wikipedia
snapshot, creates a deterministic article-level validation split, trains a new
12,288-token BPE tokenizer, and runs the final 1,000 of 12,000 steps with
quantization-aware training.

```bash
python shrike.py prepare --recipe butterfly-simplewiki-12m
python shrike.py train --config models/butterfly-simplewiki-12m/recipe.yaml
python shrike.py evaluate \
  --config models/butterfly-simplewiki-12m/recipe.yaml \
  --checkpoint models/butterfly-simplewiki-12m/runs/final/deploy.pt
python shrike.py export \
  --target shrike-lm \
  --config models/butterfly-simplewiki-12m/recipe.yaml
python shrike.py package --config models/butterfly-simplewiki-12m/recipe.yaml
```

The prepared corpus contains 75,382,829 training tokens and 1,393,355
validation tokens. The completed run processed 393,216,000 sampled tokens.

## Physical-board benchmark

After flashing firmware, collect the JSON benchmark over USB serial:

```bash
python shrike.py benchmark --device /dev/ttyACM0 --output benchmark.json
```
