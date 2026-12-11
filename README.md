# VisionAI — land-use classification of satellite images

[![CI](https://github.com/fabnupi23/vision-ai/actions/workflows/ci.yml/badge.svg)](https://github.com/fabnupi23/vision-ai/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.12-blue)
![License](https://img.shields.io/badge/license-MIT-green)

VisionAI classifies Sentinel-2 satellite image patches into ten land-use classes (forest,
river, highway, industrial…). It covers the whole path from a verified dataset download to a
hardened inference API:

- validated image ingestion with OpenCV;
- a leakage-aware dataset split;
- three model families trained and compared on the same split;
- export to ONNX;
- calibrated predictions with an explicit "I'm not sure" flag;
- occlusion-map explanations;
- a FastAPI service that runs **without PyTorch**;
- a Streamlit interface.

![Classifying a test image with the CNN, with an occlusion map](docs/screenshots/classify.png)

## Results

Measured on the EuroSAT test split (4,050 images that no model saw during training or model
selection). Hardware: a laptop CPU (Intel Core i7-13700HX, 8 threads). Details and methodology
are in [docs/evaluation.md](docs/evaluation.md).

| Model | Params | Accuracy | Macro F1 | Calibration error (ECE) | Answers confidently | …with accuracy | Latency p50 | Training |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| SmallCNN (from scratch) | 289 k | **0.9753** | **0.9747** | 0.0035 | 96.0 % | 99.0 % | 0.52 ms | 27 min |
| MobileNetV3-Small (ImageNet transfer) | 1.5 M | 0.9751 | 0.9736 | 0.0047 | 95.1 % | 99.3 % | 0.61 ms | 7 min |
| Baseline: OpenCV colour/texture features + logistic regression | 1.5 k | 0.8119 | 0.8035 | 0.0324 | 15.3 % | 98.4 % | 0.23 ms | 9 s |

**The CNN and MobileNetV3 are statistically tied.** A paired McNemar test finds 66 vs 65
images that only one of them gets right (*p* = 1). Transfer learning bought **4× less
training compute** for the same accuracy, not a better model.

The learned models beat the colour/texture baseline by 16 points. They are right on 700
images it gets wrong and wrong on only 38 that it gets right. The baseline fails most on
Highway, River and PermanentCrop, which are classes defined by shape and layout.

Other findings:

- **Calibration.** Temperature scaling halved the networks' calibration error.
- **Low-confidence flag.** The threshold is chosen on validation for 99 % precision. Below it,
  the CNN is right only 61 % of the time.
- **ONNX parity.** ONNX Runtime reproduces the PyTorch logits to within 7 × 10⁻⁶ for the CNN
  and 1.8 × 10⁻⁴ for MobileNetV3, with identical predictions.
- **Leakage check.** It found two River scenes photographed twice. A random split could have
  put one in training and the other in test.

## Architecture

```mermaid
flowchart LR
    D[(EuroSAT zip<br/>SHA-256 pinned)] --> M[Manifest<br/>near-duplicate groups<br/>stratified split]
    M --> T[Training · PyTorch CPU<br/>baseline · SmallCNN · MobileNetV3]
    T --> X[ONNX export<br/>+ parity check]
    X --> C[Calibration + evaluation<br/>with the served model]
    C --> B[(Signed bundles)]
    B --> A[FastAPI · ONNX Runtime + OpenCV<br/>no PyTorch]
    U[Image upload] --> V[Validation<br/>magic bytes · header dims · truncation] --> A
    A --> S[Streamlit UI]
```

Five design decisions carry the project:

1. **Train in PyTorch, serve with ONNX Runtime.** The serving image has no PyTorch at all; a
   test and the Docker smoke test both enforce it. Measured in CI, the serving image (API + UI)
   is 1.24 GB against 2.27 GB for the training image.
2. **One preprocessing path.** The same OpenCV crop, resize and normalise code runs in
   training and serving, and its parameters travel inside the model bundle. Training/serving
   skew is a classic silent failure.
3. **Metrics come from the deployed artefact.** Test numbers are computed with ONNX Runtime,
   not with the PyTorch object the model was exported from.
4. **A group-aware split.** Near-duplicate images never straddle train and test.
5. **Bundles are a trust boundary.** Every file is checksummed, the manifest is HMAC-signed,
   there is no pickle anywhere, and a probe inference runs when a bundle loads.

More in [docs/architecture.md](docs/architecture.md).

## Quick start

### Docker (API + UI)

```bash
cp .env.docker.example .env        # then replace the placeholders (instructions inside)
docker compose up -d --build
```

- The API runs at <http://127.0.0.1:8000/docs> and the UI at <http://127.0.0.1:8501>.
- By default the one-shot `trainer` builds small models on a synthetic dataset in seconds, to
  prove the pipeline.
- To train on the real data, set `VISIONAI_DATASET=eurosat` in `.env`. This downloads about
  95 MB and takes tens of minutes on a CPU.

### Local

```bash
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"

visionai download            # EuroSAT RGB from Zenodo, SHA-256 verified (~95 MB)
visionai prepare             # hashes, near-duplicate groups, split
visionai train baseline      # ~10 s
visionai train mobilenet     # ~7 min on 8 CPU threads
visionai train cnn           # ~27 min on 8 CPU threads
visionai report              # docs/results/leaderboard.{json,md}

visionai serve               # API on :8000
visionai ui                  # Streamlit on :8501 (in a second terminal)
visionai predict path/to/image.jpg --model eurosat-cnn
```

## API

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/v1/predict` | One image → top-k classes, calibrated confidence, low-confidence flag |
| `POST` | `/v1/predict/batch` | Up to 16 images; a bad image gets its own error, the rest are classified |
| `POST` | `/v1/explain` | Occlusion map (grid of probability drops + PNG overlay) |
| `GET` | `/v1/models`, `/v1/models/{name}` | Model metadata, dataset provenance and test metrics |
| `GET` | `/health`, `/ready` | Liveness; readiness (bundles verified and loaded) |

```bash
curl -H "X-API-Key: $KEY" -F file=@src/visionai/ui/samples/River_2.jpg \
     "http://127.0.0.1:8000/v1/predict?top_k=3"
```

Real request and response examples, and every error code, are in [docs/api.md](docs/api.md).

## Security

Uploaded images are treated as hostile input. The checks run before any decoding:

| Check | Response |
|---|---|
| Format sniffed by magic number | Anything other than JPEG or PNG is refused |
| Dimensions read from the file header | A 60-byte PNG declaring 10¹⁰ pixels is refused without allocating memory |
| Truncated files | Refused, though OpenCV would silently half-decode them |
| Body size | Limited while streaming, before the multipart parser writes to disk |

Other protections:

- API keys are compared in constant time, and each client is rate-limited.
- No image data or file names appear in the logs.
- Containers run as non-root on read-only filesystems.
- In production, model bundles must be signed.

Full threat list: [docs/security.md](docs/security.md).

## Limitations

- **Scope.** The models know ten land-use classes in 64×64 Sentinel-2 RGB patches at 10 m per
  pixel. A screenshot of a web page was classified as *Highway* with 95 % confidence and was
  not flagged.
- **What the flag means.** The low-confidence flag measures uncertainty among the known
  classes. It is not out-of-distribution detection
  ([evaluation](docs/evaluation.md#out-of-domain-behaviour)).
- **Reproducibility.** Results come from one split and one seed, on one machine. The networks
  can differ slightly elsewhere.
- **Training budget.** Training is CPU-only by design: the published numbers must be
  reproducible without a GPU. The SmallCNN was still improving at its 20-epoch budget.

## Testing

- **Suite:** 115 tests with 98.21 % line and branch coverage (`pytest --cov`; CI fails below
  90 %). It covers hostile uploads, tampered and unsigned bundles, ONNX/PyTorch parity, the
  group split, calibration maths, every API error path and the Streamlit pages (driven
  through the real API).
- **No dataset download in CI:** the tests train real small models on a generated four-class
  archive.
- **CI pipeline:** ruff, mypy (strict), pytest, `pip-audit`, the training job end to end, and
  a Docker Compose smoke test (sign → serve → classify → hostile input → non-root /
  read-only checks).

## Project structure

```
src/visionai/
├── images.py        untrusted bytes → validated RGB array
├── preprocess.py    the shared crop/resize/normalise path
├── features.py      OpenCV features for the baseline
├── inference.py     ONNX / linear classifiers, calibrated Predictor, occlusion maps
├── bundle.py        signed, checksummed model bundles
├── evaluation.py    metrics, ECE, temperature scaling, thresholds (NumPy)
├── training.py      fit → export → calibrate → evaluate → bundle (PyTorch)
├── data/            EuroSAT download, manifest + leakage check, synthetic archive
├── models/          SmallCNN, MobileNetV3
├── api/             FastAPI service
└── ui/              Streamlit app, charts, API client, sample images
scripts/             training job, McNemar comparison, screenshot capture
docs/                architecture, API, evaluation, security, results, screenshots
```

## Tech stack

Python 3.12 · OpenCV · PyTorch · torchvision · ONNX / ONNX Runtime · scikit-learn · NumPy ·
FastAPI · Pydantic · Streamlit · Altair · pytest · ruff · mypy · Docker · GitHub Actions

## Data and licence

- **Code:** [MIT](LICENSE).
- **Data:** [EuroSAT](https://doi.org/10.5281/zenodo.7711810) by Helber, Bischke, Dengel and
  Borth (2019), MIT License. It contains modified Copernicus Sentinel data.
- **What is in the repository:** the dataset is downloaded on demand and never committed. The
  ten sample images in `src/visionai/ui/samples/` come from its test split
  ([attribution](src/visionai/ui/samples/ATTRIBUTION.md)).
- **Pretrained weights:** MobileNetV3 starts from torchvision's ImageNet weights.

> Helber, P., Bischke, B., Dengel, A., & Borth, D. (2019). EuroSAT: A Novel Dataset and Deep
> Learning Benchmark for Land Use and Land Cover Classification. *IEEE JSTARS*, 12(7),
> 2217–2226.
