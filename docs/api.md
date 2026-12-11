# API reference

Base URL `http://127.0.0.1:8000`. Interactive documentation (OpenAPI / Swagger UI) is served at
`/docs`; the schema at `/openapi.json`.

* **Authentication:** `X-API-Key: <key>` on every `/v1/*` route when `VISIONAI_API_KEYS` is set
  (always in production). `/health` and `/ready` are open.
* **Uploads:** `multipart/form-data`, JPEG or PNG, ≤ 5 MiB and ≤ 16 MP per image (configurable).
* **Model choice:** `?model=<name>`; without it, `VISIONAI_DEFAULT_MODEL` or else the model with
  the best test macro F1.

The examples below are real responses from the EuroSAT models, using the sample images in
`src/visionai/ui/samples/` (long values shortened with `…`).

## `POST /v1/predict`

Query: `model`, `top_k` (1–10, default 3). Form field: `file`.

```bash
curl -H "X-API-Key: $KEY" -F file=@Industrial_6.jpg "http://127.0.0.1:8000/v1/predict?top_k=3"
```

```json
{
  "model": "eurosat-cnn",
  "prediction": {
    "label": "Industrial",
    "confidence": 0.8958402872085571,
    "low_confidence": false,
    "top": [
      {"label": "Industrial", "probability": 0.8958402872085571},
      {"label": "Residential", "probability": 0.09363189339637756},
      {"label": "Highway", "probability": 0.004154834896326065}
    ]
  },
  "image": {"format": "jpeg", "width": 64, "height": 64, "sha256": "ec7f302f…"},
  "elapsed_ms": 1.93
}
```

`confidence` is the temperature-calibrated probability of `label`. `low_confidence` is true when
it is below the model's threshold (0.80 for `eurosat-cnn`), chosen on the validation split for
99 % precision. It is **not** an out-of-distribution detector.

## `POST /v1/predict/batch`

Up to `VISIONAI_MAX_BATCH` (16) files in the repeated form field `files`. A bad image does not
fail the request: it gets its own `error`.

```bash
curl -H "X-API-Key: $KEY" -F files=@River_2.jpg -F files=@ATTRIBUTION.md \
  "http://127.0.0.1:8000/v1/predict/batch?top_k=1&model=eurosat-mobilenet"
```

```json
{
  "model": "eurosat-mobilenet",
  "results": [
    {
      "index": 0,
      "prediction": {"label": "River", "confidence": 0.9999998807907104, "low_confidence": false,
                     "top": [{"label": "River", "probability": 0.9999998807907104}]},
      "image": {"format": "jpeg", "width": 64, "height": 64, "sha256": "8ebc247d…"},
      "error": null, "detail": null
    },
    {
      "index": 1, "prediction": null, "image": null,
      "error": "unsupported_type", "detail": "Only JPEG and PNG images are accepted"
    }
  ],
  "elapsed_ms": 1.16
}
```

## `POST /v1/explain`

Occlusion map. Query: `model`, `grid` (2–16, default 8). Each grid cell is replaced by the
image's mean colour and the drop in the predicted class's probability is recorded
(`grid × grid + 1` forward passes).

```bash
curl -H "X-API-Key: $KEY" -F file=@Highway_3.jpg "http://127.0.0.1:8000/v1/explain?grid=4"
```

```json
{
  "model": "eurosat-cnn",
  "label": "Highway",
  "confidence": 0.9999815225601196,
  "grid": [[0.00022, 8e-05, 0.0001, 2e-05],
           [0.00026, 0.01018, 0.01225, 0.00025],
           [0.0001, 0.0002, 0.00017, 0.03104],
           [3e-05, 0.00014, 6e-05, 3e-05]],
  "overlay_png_base64": "iVBORw0KGgoAAAANSUhEUgAA…",
  "elapsed_ms": 24.7
}
```

`overlay_png_base64` is a 256×256 PNG: the heat map (scaled to its own maximum) blended over the
model input.

## `GET /v1/models` and `GET /v1/models/{name}`

Everything stored in the bundle manifest that a client may need (abridged):

```json
{
  "name": "eurosat-cnn",
  "kind": "onnx",
  "classes": ["AnnualCrop", "Forest", "HerbaceousVegetation", "Highway", "Industrial",
              "Pasture", "PermanentCrop", "Residential", "River", "SeaLake"],
  "input_size": 64,
  "temperature": 0.8942107729481926,
  "confidence_threshold": 0.8,
  "signed": false,
  "default": true,
  "created_at": "2026-12-11T16:08:24+00:00",
  "dataset": {"name": "EuroSAT RGB", "archive_sha256": "b4f5b234…", "split_seed": 42,
              "train": 18900, "val": 4050, "test": 4050, "license": "MIT"},
  "evaluation": {"accuracy": 0.9753086419753086, "macro_f1": 0.9747069230148476,
                 "ece": 0.003479736156699914,
                 "selective": {"threshold": 0.8, "coverage": 0.9602469135802469,
                               "accuracy_on_accepted": 0.9902288506042685,
                               "accuracy_on_flagged": 0.6149068322981367},
                 "…": "latency, per_class, confusion_matrix"},
  "parameters": 288746
}
```

(`signed` is false here because the local models were trained without a signing key; the
Docker stack always signs and verifies.)

## `GET /health`, `GET /ready`

```json
{"status": "ok", "version": "1.0.0"}
{"status": "ready", "models": 3, "failed": [], "default_model": "eurosat-cnn"}
```

`/ready` answers `503` with `"status": "not_ready"` when no model loaded; bundles that failed
verification are listed in `failed`.

## Errors

Every error has the shape `{"detail": …, "code": "<stable code>"}`.

| Status | `code` | When |
|---|---|---|
| 400 | `unsupported_type`, `corrupt`, `too_many_pixels`, `too_small`, `empty` | The upload is not an acceptable image |
| 401 | `unauthorized` | Missing or wrong `X-API-Key` |
| 404 | `not_found` | Unknown model |
| 413 | `too_large` | Image over the per-image limit, too many batch files, or the request body over the total limit |
| 422 | `invalid_input` | Missing file or out-of-range query parameter |
| 429 | `rate_limited` | Over `VISIONAI_RATE_LIMIT_PER_MINUTE`; see `Retry-After` |
| 500 | `internal_error` | Unexpected failure (details only in the server log) |
