# Dataset source and cleanup record

The training datasets are reproducible downloads and are intentionally not
kept in the repository. On 2026-08-06, the raw archives/extractions, generated
split indexes, and encoded token streams were deleted after training to reclaim
13,386,108,178 bytes (12.47 GiB). Model checkpoints, tokenizers, dataset
manifests, metrics, deployment binaries, and release bundles were retained.

## Restore all datasets

Run the preparation commands from the repository root:

```bash
python shrike.py prepare --recipe butterfly-tinystories-12m
python shrike.py prepare --recipe butterfly-simplewiki-12m
python shrike.py prepare --recipe bumblebee-kws
python shrike.py prepare --recipe bumblebee-person
```

Each recipe recreates its raw and prepared data beneath its own work directory.
Each directory under `models/` contains a `recipe.yaml` and a
`data/dataset.manifest.json` with hashes and split statistics. The cleanup
records below use the paths that were in use when the cleanup was performed.

## Butterfly TinyStories 12M

- Hugging Face dataset: `roneneldan/TinyStories`
- Revision: `f54c09fd23315a6f9c86f9dc80f725de7d8f9c64`
- Train file: `TinyStoriesV2-GPT4-train.txt`
  - SHA-256: `6418d412de72888f52b5142c761ac21a582f7d1166f0bfbdb5f03ccfdec90443`
  - Downloaded size: 2,227,753,162 bytes
- Validation file: `TinyStoriesV2-GPT4-valid.txt`
  - SHA-256: `6874bae9a4c1a4e7edcf0e53b86c17817e9cf881fc75ff2368da457b80c0585d`
  - Downloaded size: 22,502,601 bytes
- Deleted: `shrike_lm/raw/`, `shrike_lm/data/train.bin`, and
  `shrike_lm/data/val.bin`
- Retained: tokenizer, tokenizer metadata, dataset manifest, checkpoints,
  metrics, and deployment artifacts

## Butterfly SimpleWiki 12M

- Hugging Face dataset: `wikimedia/wikipedia`
- Configuration/file: `20231101.simple/train-00000-of-00001.parquet`
- Revision: `3e1f92c331f318af862b87e2319ed5dc26d80f5d`
- SHA-256: `31bded16768a47c286becd292079122f5d7d4397a17b87d4250a00ccd581e6f0`
- Downloaded size: 156,885,218 bytes
- Deleted: `butterfly_simplewiki/raw/`,
  `butterfly_simplewiki/data/train.bin`, and
  `butterfly_simplewiki/data/val.bin`
- Retained: tokenizer, metadata, dataset manifest, checkpoints, metrics, and
  deployment artifacts

## Bumblebee Keyword Spotting

- Dataset: Google Speech Commands v0.02
- Download URL:
  `http://download.tensorflow.org/data/speech_commands_v0.02.tar.gz`
- Archive SHA-256:
  `af14739ee7dc311471de98f5f9d2c9191b18aedfe957f4a6ff791c709868ff58`
- Downloaded archive size: 2,428,923,189 bytes
- License recorded by the dataset: Creative Commons Attribution 4.0
- Deleted: `bumblebee_kws/raw/` and the generated `train.json`,
  `validation.json`, and `test.json` split indexes
- Retained: dataset manifest, checkpoint, metrics, and deployment artifacts

## Bumblebee Person Presence

- Dataset: PASCAL VOC 2012 train/validation
- Canonical URL:
  `https://thor.robots.ox.ac.uk/pascal/VOC/voc2012/VOCtrainval_11-May-2012.tar`
- Mirror actually used because the canonical host was slow:
  `https://dataset.bj.bcebos.com/voc/VOCtrainval_11-May-2012.tar`
- Archive MD5: `6cd6e144f989b92b3379bac3b3de84fd`
- Downloaded archive size: 1,999,639,040 bytes
- Deleted: `bumblebee_person/raw/` and the generated `train.json` and
  `val.json` split indexes
- Retained: dataset manifest, ImageNet initialization weights, checkpoint,
  metrics, and deployment artifacts

The mirror archive produced the expected official PASCAL VOC MD5. Future
preparation defaults to the canonical Oxford URL and verifies that same digest.
