---
pipeline_tag: image-classification
tags:
  - esp32-s3
  - shrike-fi
  - person-presence
  - int8
license: other
datasets:
  - pascal-voc
---

# Shrike Bumblebee Person Presence

Bumblebee Person is a compact whole-image person-presence classifier for
ESP32-S3 camera projects. It consumes a normalized 96x96 RGB image and returns
`no_person` or `person`.

The MobileNetV2 classifier is initialized with PyTorch's ImageNet weights, then
fine-tuned using the official PASCAL VOC 2012 person classification train split
and evaluated on its untouched validation split. The package includes PyTorch,
ONNX, ESP-DL INT8, calibration metadata, exact metrics, and golden vectors.

The checked-in candidate has 2,226,434 parameters. It reaches 0.8745 accuracy
and 0.8607 macro F1 on all 5,823 official validation examples. The 2,398,864-byte
ESP-DL INT8 export reaches 0.8602 macro F1, a loss of only 0.0005. It therefore
passes the desktop release gates of macro F1 >= 0.85 and quantization loss <=
0.03.

Physical ESP32-S3 camera latency and memory validation remain required before
calling the artifact hardware-validated.

The repository does not yet declare a model-weight license. This card therefore
uses `other`; PASCAL VOC is subject to its own dataset terms.
