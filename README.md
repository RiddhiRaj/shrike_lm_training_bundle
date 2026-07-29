# Shrike-PLE-GQA-12M training bundle

This bundle trains the exact 11,689,632-parameter model proposed for an
ESP32-S3 Shrike Fi with 8 MiB flash and no PSRAM.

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

## 2. Confirm the model count

```bash
python train_shrike_lm.py info
```

The total must be exactly `11,689,632`.

## 3. Prepare TinyStories

This downloads approximately 2.25 GB of raw text, trains a 12,288-token
byte-level BPE tokenizer, and writes uint16 token streams.

```bash
python train_shrike_lm.py prepare --work-dir shrike_lm
```

For a quick pipeline test first:

```bash
python train_shrike_lm.py prepare \
  --work-dir shrike_smoke \
  --tokenizer-stories 10000 \
  --max-train-stories 20000 \
  --max-val-stories 2000
```

## 4. Smoke-test training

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

## 5. Final balanced run on RTX 5070 8 GB

```bash
nice -n 10 python train_shrike_lm.py train \
  --work-dir shrike_lm \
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
  --work-dir shrike_lm \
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

## 6. Resume after interruption

```bash
python train_shrike_lm.py train \
  --work-dir shrike_lm \
  --run-name final \
  --resume auto
```

When resuming, repeat any non-default training arguments used in the original
run, especially `max-steps`, `qat-steps`, `micro-batch`, and `grad-accum`.

## 7. Outputs

Under `shrike_lm/runs/final/`:

- `last.pt`: resumable model, optimizer, scaler and RNG state
- `best_float.pt`: best pre-QAT checkpoint
- `best_qat.pt`: best deployment-simulated checkpoint
- `deploy.pt`: copy of `best_qat.pt` when QAT completed
- `metrics.jsonl`: validation history

## 8. Generate a sample

```bash
python train_shrike_lm.py sample \
  --checkpoint shrike_lm/runs/final/deploy.pt \
  --prompt "Once upon a time, a little robot" \
  --max-new-tokens 120 \
  --temperature 0.8 \
  --top-k 20
```

## 9. Measure quantization damage

```bash
python train_shrike_lm.py quant-check \
  --checkpoint shrike_lm/runs/final/deploy.pt \
  --work-dir shrike_lm
```

This script produces a deployment-trained checkpoint. Packing it into the
Shrike flash binary and writing the ESP32 inference kernels is a separate step.
