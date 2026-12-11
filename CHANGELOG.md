# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/).

## [1.0.0] - 2026-12-11

### Added

**Data**

- EuroSAT RGB download with a pinned SHA-256 and atomic rename.
- A dataset manifest with exact and perceptual (dHash + thumbnail) near-duplicate grouping, a
  texture gate for flat images, and a stratified group split.
- A deterministic synthetic four-class archive for tests, CI and the Docker smoke test.

**Models and evaluation**

- Hostile-input image validation:
  - format detected by magic number;
  - dimensions read from the header before decoding (decompression bombs);
  - truncation checks.
- One OpenCV preprocessing path shared by training and serving.
- Three model families:
  - a logistic-regression baseline on OpenCV colour and texture features;
  - a SmallCNN trained from scratch;
  - MobileNetV3-Small with ImageNet transfer.
- ONNX export with a dynamic batch axis and a PyTorch parity check.
- Temperature scaling, a low-confidence threshold chosen for 99 % validation precision, ECE,
  per-class metrics and latency.
- Occlusion-map explanations that work for any model.
- Signed (HMAC-SHA256), checksummed model bundles, loaded with a probe inference.
- A leaderboard and a paired McNemar comparison script.

**Serving**

- A FastAPI service without PyTorch:
  - predict, batch, explain and model endpoints;
  - API keys and rate limiting;
  - a streaming body limit;
  - errors reported per image in a batch;
  - JSON logs with no image data.
- A Streamlit interface backed by the API: classify an image, compare models (per-class F1,
  confusion matrix) and read about the data.

**Infrastructure**

- Docker images for serving (no PyTorch) and training, plus a Compose stack with read-only,
  non-root containers.
- A CI pipeline: lint, strict types, tests with a coverage gate, dependency audit, the training
  job end to end and a Docker smoke test.
