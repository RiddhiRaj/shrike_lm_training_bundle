---
language: en
pipeline_tag: audio-classification
tags:
  - esp32-s3
  - shrike-fi
  - keyword-spotting
  - int8
license: other
datasets:
  - speech_commands
---

# Shrike Bumblebee KWS

Bumblebee KWS is Shrike's reproducible keyword-spotting recipe for the ESP32-S3.
It recognizes ten commands plus `silence` and `unknown` from one-second, 16 kHz
mono audio windows. The reference input hardware is an INMP441-compatible I²S
microphone.

The model uses a compact depthwise-separable CNN over normalized 40-band log-mel
features. Training, official dataset splits, ONNX export, ESP-PPQ INT8 export,
golden vectors, and test metrics are driven by `models/bumblebee-kws/recipe.yaml`.

## Results

The checked-in candidate was trained for 30 epochs and evaluated once on the
untouched 4,929-example official test split.

| Model | Accuracy | Macro F1 | Size |
| --- | ---: | ---: | ---: |
| PyTorch float | 0.9511 | 0.9505 | 12,828 parameters |
| ESP32-S3 INT8 | 0.9501 | 0.9495 | 29,984 bytes |

The INT8 macro-F1 loss is 0.0010, so the candidate passes both desktop release
gates: macro F1 >= 0.90 and degradation <= 0.03. Quantization uses 512 seeded
calibration examples, percentile activation calibration, layer equalization,
and TQT optimization. Exact per-class results and the confusion matrix are in
the packaged metric files.

## Release status

This is a desktop-qualified release candidate. The `.espdl` file and golden
feature/logit arrays are ready for device integration, but a physical
ESP32-S3/INMP441 was not attached during this build. It must reproduce the
golden decision and meet the latency/memory budget with PSRAM disabled before
the candidate is called production hardware-validated.

The source repository does not yet declare a project-wide model-weight license,
so this card uses Hugging Face's `other` marker rather than inventing one.
