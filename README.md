# Shrike LM

Generate text on a **Shrike-Fi ESP32-S3 with 8 MiB flash and no PSRAM**.
Type a prompt on your PC and watch the completion arrive over USB. The PC
handles tokenization and display. All transformer layers, the key/value cache
and greedy token selection run on the board. An OLED is optional.

[**8.026 tokens/s** on the TinyStories board benchmark](#board-measurements)

The two Butterfly models each have 11,689,632 parameters. TinyStories completes
stories and SimpleWiki continues encyclopedia-style text. The repository also
includes Bumblebee keyword and person detection models.

[USB quick start](#usb-quick-start) · [Board measurements](#board-measurements) ·
[Inference optimizations](#inference-optimizations) · [Models](#trained-model-candidates) ·
[Training](#training-environment) · [Datasets](DATASETS.md)

## USB quick start

Use a USB data cable and close any serial monitor using the same port. From the
repository root, set up Python 3.11 or 3.12. The console runs without a GPU,
PyTorch or a network connection after installation.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-console.txt
```

### Install the firmware and model

Skip this step if the board already runs the current firmware and model.
Replace `/dev/ttyACM0` with the correct port for your board, such as `COM5`
on Windows. **`--flash` overwrites the bootloader, partition table, application
and model.** Save any existing firmware you need before continuing.

```bash
python -m pip install "platformio>=6.1,<7" "esptool>=5,<6"
python shrike.py console --device /dev/ttyACM0 --flash
```

The installer checks the model size, header and CRC, builds the firmware,
writes the model at `0x180000` and opens the console. The board checks the
model CRC at boot. TinyStories is the default. For SimpleWiki, add
`--model simplewiki` both when flashing and when connecting.

### Update just the firmware

If this repository's firmware and partition layout are already installed, close
the console and run the following from the updated checkout. PlatformIO leaves
the model partition in place.

```bash
python -m platformio run -d firmware -t upload --upload-port /dev/ttyACM0
```

### Send a prompt

For everyday use, plug in the board and start the console.

```bash
python shrike.py console
```

Try `Once upon a time, a little robot`. Each prompt starts a fresh completion.
Use `/bench` for board measurements and `/quit` to close the port. If several
boards are connected, specify `--device`. With an OLED attached, the board
plays its standalone demo at startup unless a USB command is already waiting.

For scripts, use a single prompt. Standard output contains the continuation.
Connection information and timing go to standard error.

```bash
python shrike.py console --prompt "The little dragon found" --max-new-tokens 32
```

The default limit is 24 new tokens. The beginning-of-sequence token, prompt
and output share a 128-token window. The board stops at the output limit,
the end of the context or the end-of-sequence token, whichever comes first.

## Board measurements

These [recorded runs](firmware/benchmarks/tinystories.json) used one 240 MHz
Shrike-Fi, the 6,199,216-byte TinyStories model (payload CRC `dc21c1d6`) and the
nine stored tokens for `Once upon a time, a little robot`, including BOS.
The board processes one input token and predicts the next token at each
position. The benchmark rate is the number of input tokens divided by elapsed
seconds.

| Firmware | Mean per token | Benchmark tokens/s |
| --- | ---: | ---: |
| Original serial log | 1,311.56 ms | 0.762 |
| [Dual-core USB build](https://github.com/RiddhiRaj/shrike_lm_training_bundle/commit/3ec14d567b51c23f9016e7622fc484f548e6117c) | 129.553 ms | 7.719 |
| [Cached vocabulary](https://github.com/RiddhiRaj/shrike_lm_training_bundle/commit/b59a4c4eb3a24d8c99e09d8bae0842f93bd91bf7) | 124.594 ms | **8.026** |

The first firmware update was **10.1× faster** than the original. The
vocabulary cache and bounds brought another **4.0%** in this benchmark,
or **10.5× overall**. The original rate comes from nine per-position timings.
The other rows use the firmware's `/bench` timer. These are single runs on
one board. They measure the combined effect of each update.

The latest run skipped 50,233 of 110,592 possible blocks. That avoided
3,214,912 integer weight products across the nine predictions. Free internal
heap fell from 242,132 to 130,496 bytes. Neither build used PSRAM.

**Live generation** has a separate timer. Two 24-token completions on the
first USB build measured 7.52 and 7.54 tokens/s. The 8.026 tokens/s
measurement covers the stored prompt. To measure a new completion, read the
rate printed after the generated text.

- **Prompt time** includes the first prediction. The console reports how
  many tokens it could reuse from the previous sequence.
- **Decode tokens/s** measures subsequent model steps, including a step that
  predicts end-of-sequence. If there are no further steps, the rate is omitted.
- **`/bench`** recomputes every stored prompt position and disables prefix
  reuse for that run. `cores` reports active workers, `vocab_cache_bytes`
  reports optional cache storage and `skipped_blocks` counts 64-weight blocks
  ruled out across the run. Close the console before saving a separate JSON run.

```bash
python shrike.py benchmark --device /dev/ttyACM0 --output benchmark.json
```

## Inference optimizations

The [matrix kernel](firmware/src/q4.h) and [runtime](firmware/src/model_runtime.cpp)
use the same INT4 model files and the same greedy decoding rule.

- **Packed weights.** A full prediction uses 4,608,000 matrix weights. Reading
  eight signed INT4 weights from one aligned 32-bit word cuts explicit weight
  loads from 4,608,000 to 576,000 before any blocks are skipped. These are
  source-level loads. The hardware cache determines physical flash traffic.
- **Two cores.** Each core handles half the matrix rows. The vocabulary scan
  combines the two best scores and breaks ties in favor of the smaller token ID.
  The hot loop runs in instruction RAM. The build removes the default `-Os`
  size optimization so `-O3` applies. If the second worker cannot start,
  one core takes all rows.
- **Shared calculations.** Query, key and value projections share quantized
  inputs. The feed-forward gate and up projections do the same. All heads and
  layers reuse the same 16 sine/cosine pairs for a token position.
- **Prompt processing.** For each intermediate prompt token, the last
  layer stops once it has stored the keys and values. Skipping the rest of
  that layer and the vocabulary scan reduces the wait for the first output.
  USB streaming also avoids OLED redraws.

### Vocabulary bounds and prompt reuse

The vocabulary projection alone accounts for 12,288 × 192 weight products,
or 51.2% of a full prediction. The firmware optionally uses **108 KiB** of
internal RAM to cache the two scales and one rounded-up norm per vocabulary row.
It scores 128 weights first. If the Cauchy–Schwarz upper bound for the remaining
64 weights cannot beat the current best score, it skips that aligned 32-byte
block. Close scores and ties get a full evaluation. If allocation fails, the
runtime uses the full scan. Both paths use the same model weights.

The board also remembers the token IDs for which its key/value cache is valid.
A new prompt can reuse an exact matching prefix. The first differing token
invalidates the later entries, and the final prompt token always gets a fresh
prediction. No earlier conversation is appended to the prompt.

### Verify the implementation

```bash
python -m unittest discover -s tests -p 'test_c*.py'
sh tests/test_runtime.sh
```

The Linux host test needs a C++20 compiler. It compares the optimized and
full-scan paths on both models, including changed prefixes and all 128 positions.
The [board workflow](.github/workflows/shrike-fi.yml) also checks packed
integer products against scalar math and builds ESP32-S3 firmware.

## Trained model candidates

Each model folder contains its recipe, model card, dataset metadata, checkpoints
and device exports. See [DATASETS.md](DATASETS.md) for the pinned sources, integrity
hashes and restoration commands.

| Recipe | Task | Validation result | Deployment artifact |
| --- | --- | --- | --- |
| [`butterfly-tinystories-12m`](models/butterfly-tinystories-12m/) | TinyStories generation | See its packaged metrics | `SHRKLM1` INT4 |
| [`butterfly-simplewiki-12m`](models/butterfly-simplewiki-12m/) | SimpleWiki completion | 26.72 FP / 27.63 quantized perplexity | 5.91 MiB `SHRKLM1` |
| [`bumblebee-kws`](models/bumblebee-kws/) | 12-class speech commands | 0.9495 INT8 macro F1 | 29,984-byte ESP-DL |
| [`bumblebee-person`](models/bumblebee-person/) | Whole-image person presence | 0.8602 INT8 macro F1 | 2,398,864-byte ESP-DL |

The desktop evaluation gates pass for both Bumblebee candidates. Physical
ESP32-S3 latency, memory, and golden-output checks still require a connected
board before either artifact should be called hardware-validated.

## Training environment

Use Python 3.11 or 3.12. In your virtual environment, install PyTorch with
CUDA support for your GPU, then install the training dependencies.

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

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

## Standalone prompts and the serial protocol

The exporter stores a short token-ID array in `model.bin` for the standalone
boot demo. You can change the runtime prompt without retraining or reflashing.
Use the USB console for plain text. For a manual serial monitor at 115200 baud,
encode a prompt and paste the resulting `p ...` command with a newline.

```bash
python shrike.py encode-prompt --prompt "Once upon a time, a small bee"
```

| Command | Response |
| --- | --- |
| `r` | Generate from the default prompt stored in `model.bin`. |
| `p <token IDs>` | Generate from a host-tokenized prompt and mirror text to an attached OLED. |
| `b` | Return a `SHRIKE_BENCHMARK` JSON record. |
| `?` | Return the USB protocol version and model CRC. |
| `s <limit> <BOS and prompt token IDs>` | Stream `SHRIKE_TOKEN` records and a final `SHRIKE_DONE` JSON record. |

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
