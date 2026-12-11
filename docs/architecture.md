# Architecture

VisionAI is split along the line that matters in production: **training** needs PyTorch,
**serving** does not. The two halves share exactly two things — the preprocessing code and the
model bundle format — and nothing else.

```mermaid
flowchart LR
    subgraph Offline["Training (visionai CLI · trainer image · PyTorch CPU)"]
        Z[(EuroSAT_RGB.zip<br/>SHA-256 pinned)] --> M[Manifest<br/>hash · dHash · groups · split]
        M --> P[Preprocessing<br/>OpenCV crop + resize]
        P --> B1[Linear baseline<br/>OpenCV features + LogReg]
        P --> B2[SmallCNN]
        P --> B3[MobileNetV3-Small<br/>ImageNet weights]
        B2 & B3 --> X[ONNX export<br/>+ parity check]
        B1 & X --> E[Evaluate with the serving classifier<br/>temperature · threshold · metrics · latency]
        E --> BUN[(Signed bundle<br/>manifest.json + model.onnx / linear.npz)]
    end
    subgraph Online["Serving (serve image · no PyTorch)"]
        BUN --> R[Registry<br/>verify checksum + HMAC · smoke inference]
        U[Upload] --> V[Validation<br/>magic bytes · header dims · EOI/IEND]
        V --> P2[Same Preprocessing]
        P2 --> R
        R --> API[FastAPI<br/>/v1/predict · /batch · /explain · /models]
        API --> UI[Streamlit UI]
    end
```

## Modules

| Module | Responsibility | Depends on PyTorch |
|---|---|---|
| `images` | Untrusted bytes → validated RGB array (format sniffing, header dimensions, truncation, decode) | no |
| `preprocess` | The single crop/resize/normalise path for training and serving | no |
| `features` | 150 hand-crafted OpenCV features for the baseline | no |
| `inference` | `OnnxClassifier`, `LinearClassifier`, `Predictor` (calibrated top-k, low-confidence flag, occlusion maps) | no |
| `bundle` | Atomic save, checksum + HMAC verification, loading with a smoke inference | no |
| `evaluation` | Metrics, ECE, temperature scaling, threshold selection (NumPy) | no |
| `data.eurosat` | Download with pinned SHA-256 | no |
| `data.dataset` | Manifest: hashes, near-duplicate groups, stratified group split | no |
| `data.synthetic` | Four-class synthetic archive for tests, CI and the Docker smoke test | no |
| `models.networks` | `SmallCNN`, MobileNetV3-Small | **yes** |
| `training` | Fit, export, calibrate, evaluate, bundle, report | **yes** (imported lazily) |
| `api.app` | FastAPI service | no — enforced by a test |
| `ui` | Streamlit interface; talks to the API only | no |

## Design decisions

**ONNX Runtime for serving.** The API image installs OpenCV, ONNX Runtime and FastAPI, not
PyTorch. A test runs `import visionai.api.app` in a fresh interpreter and asserts `torch` was
never imported; the Docker smoke test asserts the serving image cannot even find it. The cost
is an export step, so every training run compares ONNX Runtime and PyTorch logits on 256 test
images and records the maximum difference in the bundle.

**Metrics from the served model.** Validation and test logits are computed by the same
`OnnxClassifier` or `LinearClassifier` the API loads, so the reported accuracy is that of the
deployed artefact, not of the PyTorch object it was exported from.

**One preprocessing path.** `Preprocessing.prepare` (centre crop + OpenCV resize) and
`normalize` run in training, evaluation and serving; their parameters are stored in the bundle.
Images are cached after `prepare`, so training sees exactly the pixels serving will see.

**Group-aware split.** Near-duplicates (same bytes, or dHash within 6 bits *and* 16×16
thumbnails within 3 grey levels) are joined into groups, and a group never straddles two
splits. Flat images are excluded from perceptual matching because their hash is meaningless —
see [evaluation.md](evaluation.md#leakage-check).

**Calibration and abstention.** A single temperature is fitted on validation NLL. The
low-confidence threshold is the lowest confidence at which validation accuracy reaches 99 %;
its coverage and accuracy are then *measured* on test. (A first version targeted 95 %: the
MobileNet already exceeds that overall, so its threshold was 0 and a screenshot of a web page
classified at 46 % was not flagged. The target has to sit above the model's own accuracy to
mean anything.) The flag is documented as what it is —
uncertainty among the ten known classes — not as out-of-distribution detection.

**Occlusion instead of Grad-CAM.** Grad-CAM needs gradients, which the ONNX graph does not
expose. Occlusion sensitivity needs only forward passes (65 for an 8×8 grid), so it works
identically for the networks and the linear baseline.

**Bundles as a trust boundary.** Neither format executes code on load (ONNX is a protobuf;
the baseline is a NumPy archive read with `allow_pickle=False`), but a swapped file still
serves wrong answers. Every file is checksummed, the manifest is HMAC-signed in production,
and loading runs a probe inference so a graph that does not match its manifest is refused at
start-up rather than on the first request.

## Runtime topology (Docker Compose)

| Service | Image | Role |
|---|---|---|
| `trainer` | `vision-ai-trainer` (PyTorch CPU) | One-shot job; writes signed bundles to the `models` volume |
| `api` | `vision-ai` (no PyTorch) | Read-only filesystem, `models` volume mounted read-only, port 8000 on 127.0.0.1 |
| `ui` | `vision-ai` | Streamlit on 127.0.0.1:8501, calls the API with its own key |

All containers run as UID 10001 with `no-new-privileges`. Image sizes reported by the CI
smoke test: `vision-ai` 1.24 GB (FastAPI, Streamlit, OpenCV, ONNX Runtime), `vision-ai-trainer`
2.27 GB (adds CPU PyTorch and torchvision).
