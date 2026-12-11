# Security

The service accepts files from strangers and loads model files from disk; both are treated as
untrusted.

## Uploaded images

Every upload goes through `visionai.images.decode_image`, cheapest check first:

| Check | Threat | Response |
|---|---|---|
| Request body over `max_batch × (max_upload_bytes + 64 KiB)` — from `Content-Length`, or counted while streaming for chunked uploads | Memory / disk exhaustion before parsing | `413 too_large` |
| Image over `VISIONAI_MAX_UPLOAD_BYTES` (5 MiB) | Large single files | `413 too_large` |
| Magic number is not JPEG or PNG (name and content type are ignored) | Polyglots, SVG, scripts | `400 unsupported_type` |
| Width × height from the **header** exceeds `VISIONAI_MAX_PIXELS` (16 MP) | Decompression bombs: a 60-byte PNG can declare 10¹⁰ pixels | `400 too_many_pixels`, nothing allocated |
| JPEG without end-of-image after its frame header, PNG without `IEND` | Truncated files that OpenCV half-decodes into grey pixels with only a warning | `400 corrupt` |
| Decode fails or dimensions differ from the header | Malformed data | `400 corrupt` |
| Smaller than 16×16 | Meaningless input | `400 too_small` |

In a batch, a rejected image yields a per-item error and the others are still classified.
The same validation is applied to every image read from the dataset archive, which is read in
place (no extraction, so no path traversal).

**Privacy.** Images are never written to disk or logged. Logs carry the first 16 hex digits of
the image's SHA-256 and its size; uploaded file names are not logged (a test checks this).

## Model bundles

* Every file's SHA-256 is in the manifest and is verified before loading.
* With `VISIONAI_MODEL_SIGNING_KEY` set (required in production), the manifest carries an
  HMAC-SHA256 signature over its canonical JSON. An unsigned bundle, an edited manifest (for
  example swapped class names or a zeroed confidence threshold) or a different key is refused,
  and `/ready` lists it under `failed`.
* No pickle anywhere: ONNX graphs are protobufs; the baseline is a NumPy `.npz` loaded with
  `allow_pickle=False`; PyTorch weights never reach the serving side.
* Bundles are written to a staging directory and renamed into place, so a crash never leaves
  a half-written model.
* The serving container mounts the models volume read-only and has a read-only root
  filesystem.

## API access

* `X-API-Key` on every `/v1/*` route, compared in constant time; keys must be ≥ 24 characters
  and are required in production (settings validation refuses to start otherwise).
  `/health` and `/ready` stay open for orchestrators.
* Per-client rate limit (`VISIONAI_RATE_LIMIT_PER_MINUTE`, default 120) with `Retry-After`.
  It is in-process: behind several replicas use the gateway's limiter.
* At most four inferences run at once; further requests queue rather than oversubscribe the
  CPU.
* Errors use stable machine-readable codes; unexpected exceptions return a generic `500`
  without internal details (tested).
* Response headers: `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`,
  `Referrer-Policy: no-referrer`, `Cache-Control: no-store`, and an `X-Request-ID`.
* CORS is off unless `VISIONAI_CORS_ORIGINS` lists origins.

## Supply chain

* The dataset is downloaded over HTTPS only, written to a temporary name and kept only if its
  SHA-256 matches the pinned value.
* ImageNet weights for MobileNetV3 are fetched by torchvision, which checks the hash embedded
  in the file name.
* CI runs `pip-audit` on all dependencies, plus a separate audit of the public versions of the
  CPU PyTorch builds (their `+cpu` local versions are not on PyPI).
* Containers run as UID 10001 with `no-new-privileges`; ports are bound to 127.0.0.1.

## Secrets

No secret is stored in the repository. `.env.example` and `.env.docker.example` contain
placeholders only; `.env` files are git-ignored. CI generates throw-away keys per run and
masks them in the logs.

## Known limits

* The low-confidence flag is not an out-of-distribution detector: a photo of a cat may still
  receive a confident land-use label. The API description and the UI say so.
* The rate limiter and the inference semaphore are per process.
* Swagger UI (`/docs`) is enabled; disable it at the gateway if the API is exposed publicly.
