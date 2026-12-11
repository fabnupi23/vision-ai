from __future__ import annotations

import base64
import json
import struct
import subprocess
import sys
import zlib
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from tests.conftest import API_KEY, SIGNING_KEY, Trained, make_settings
from visionai.api.app import RateLimiter, create_app
from visionai.images import decode_image, encode_jpeg, encode_png

HEADERS = {"X-API-Key": API_KEY}


def water_png() -> bytes:
    rng = np.random.default_rng(0)
    tint = np.asarray([30, 60, 110], dtype=np.float64)
    image = np.clip(rng.normal(0, 4, (64, 64, 3)) + tint, 0, 255).astype(np.uint8)
    return encode_png(image)


def make_client(models_dir: Path, tmp_path: Path, **overrides) -> TestClient:
    values = {
        "models_dir": models_dir,
        "api_keys": API_KEY,
        "model_signing_key": SIGNING_KEY,
        "max_upload_bytes": 200_000,
        "max_batch": 4,
    }
    values.update(overrides)
    return TestClient(create_app(make_settings(tmp_path, **values)))


@pytest.fixture
def client(trained: Trained, models_copy: Path, tmp_path: Path):
    with make_client(models_copy, tmp_path) as test_client:
        yield test_client


def post_image(client: TestClient, path: str, data: bytes, **params) -> object:
    return client.post(path, params=params, files={"file": ("x.png", data)}, headers=HEADERS)


# ------------------------------------------------------------------------ health & models
def test_health_and_readiness(client: TestClient):
    assert client.get("/health").json()["status"] == "ok"
    ready = client.get("/ready").json()
    assert ready == {
        "status": "ready",
        "models": 3,
        "failed": [],
        "default_model": ready["default_model"],
    }
    assert ready["default_model"].startswith("synthetic-")


def test_not_ready_without_models(tmp_path: Path):
    with make_client(tmp_path / "empty", tmp_path) as test_client:
        response = test_client.get("/ready")
        assert response.status_code == 503
        assert response.json()["status"] == "not_ready"
        missing = post_image(test_client, "/v1/predict", water_png())
        assert missing.status_code == 404


def test_models_listing_marks_the_best_model_as_default(client: TestClient):
    models = client.get("/v1/models", headers=HEADERS).json()
    assert [m["name"] for m in models] == [
        "synthetic-baseline",
        "synthetic-cnn",
        "synthetic-mobilenet",
    ]
    assert all(m["signed"] for m in models)
    best = max(models, key=lambda m: (m["evaluation"]["macro_f1"], m["name"]))
    assert [m["name"] for m in models if m["default"]] == [best["name"]]
    detail = client.get("/v1/models/synthetic-cnn", headers=HEADERS).json()
    assert detail["kind"] == "onnx"
    assert detail["input_size"] == 64
    assert client.get("/v1/models/nope", headers=HEADERS).status_code == 404


def test_configured_default_model_wins(trained: Trained, models_copy: Path, tmp_path: Path):
    with make_client(models_copy, tmp_path, default_model="synthetic-mobilenet") as test_client:
        assert test_client.get("/ready").json()["default_model"] == "synthetic-mobilenet"
    with make_client(models_copy, tmp_path, default_model="missing") as test_client:
        assert test_client.get("/ready").json()["default_model"] != "missing"


# ------------------------------------------------------------------------ inference
@pytest.mark.parametrize("model", ["synthetic-baseline", "synthetic-cnn", "synthetic-mobilenet"])
def test_predict_with_each_model(client: TestClient, model: str):
    response = post_image(client, "/v1/predict", water_png(), model=model, top_k=2)
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["model"] == model
    assert len(body["prediction"]["top"]) == 2
    probabilities = [s["probability"] for s in body["prediction"]["top"]]
    assert probabilities == sorted(probabilities, reverse=True)
    assert body["image"]["format"] == "png"
    assert len(body["image"]["sha256"]) == 64


def test_baseline_recognises_synthetic_water(client: TestClient):
    body = post_image(client, "/v1/predict", water_png(), model="synthetic-baseline").json()
    assert body["prediction"]["label"] == "Water"


def test_predict_matches_the_local_predictor(trained: Trained, client: TestClient):
    from visionai.bundle import load_bundle

    data = encode_jpeg(np.random.default_rng(3).integers(0, 255, (80, 100, 3), dtype=np.uint8))
    body = post_image(client, "/v1/predict", data, model="synthetic-cnn", top_k=4).json()
    predictor, _ = load_bundle(trained.results["cnn"].bundle)
    image = decode_image(data, max_bytes=10**6, max_pixels=10**6)
    local = predictor.predict([image], top_k=4)[0]
    assert body["prediction"]["label"] == local.label
    for remote, mine in zip(body["prediction"]["top"], local.top, strict=True):
        assert remote["probability"] == pytest.approx(mine.probability, abs=1e-6)


def test_batch_reports_errors_per_image(client: TestClient):
    files = [
        ("files", ("a.png", water_png())),
        ("files", ("b.gif", b"GIF89a....")),
        ("files", ("c.jpg", encode_jpeg(np.full((64, 64, 3), 120, np.uint8)))),
    ]
    response = client.post("/v1/predict/batch", files=files, headers=HEADERS)
    assert response.status_code == 200
    results = response.json()["results"]
    assert [r["index"] for r in results] == [0, 1, 2]
    assert results[0]["prediction"] is not None
    assert results[1] == {
        "index": 1,
        "prediction": None,
        "image": None,
        "error": "unsupported_type",
        "detail": "Only JPEG and PNG images are accepted",
    }
    assert results[2]["image"]["format"] == "jpeg"


def test_batch_size_is_limited(client: TestClient):
    files = [("files", (f"{i}.png", water_png())) for i in range(5)]
    response = client.post("/v1/predict/batch", files=files, headers=HEADERS)
    assert response.status_code == 413
    assert response.json()["code"] == "too_large"


def test_explain_returns_a_grid_and_a_png(client: TestClient):
    response = post_image(client, "/v1/explain", water_png(), model="synthetic-cnn", grid=4)
    assert response.status_code == 200
    body = response.json()
    assert len(body["grid"]) == 4
    assert all(len(row) == 4 for row in body["grid"])
    overlay = base64.b64decode(body["overlay_png_base64"])
    assert decode_image(overlay, max_bytes=10**7, max_pixels=10**7).shape == (256, 256, 3)
    assert 0 <= body["confidence"] <= 1


# ------------------------------------------------------------------------ hostile input
def test_hostile_uploads_get_client_errors(client: TestClient):
    bomb_header = struct.pack(">IIBBBBB", 60_000, 60_000, 8, 2, 0, 0, 0)

    def chunk(kind: bytes, body: bytes) -> bytes:
        return (
            struct.pack(">I", len(body)) + kind + body + struct.pack(">I", zlib.crc32(kind + body))
        )

    bomb = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", bomb_header) + chunk(b"IEND", b"")
    valid = encode_jpeg(np.random.default_rng(0).integers(0, 255, (64, 64, 3), dtype=np.uint8))
    cases = {
        "unsupported_type": b"<?php echo 'hi'; ?>",
        "too_many_pixels": bomb,
        "corrupt": valid[: len(valid) // 2],
        "too_small": encode_png(np.zeros((4, 4, 3), np.uint8)),
        "empty": b"",
    }
    for code, data in cases.items():
        response = post_image(client, "/v1/predict", data)
        assert response.status_code == 400, (code, response.text)
        assert response.json()["code"] == code


def test_upload_over_the_per_image_limit_is_413(client: TestClient):
    noise = np.random.default_rng(0).integers(0, 255, (400, 400, 3), dtype=np.uint8)
    big = encode_png(noise)
    assert len(big) > 200_000
    response = post_image(client, "/v1/predict", big)
    assert response.status_code == 413
    assert response.json()["code"] == "too_large"


def test_oversized_bodies_are_refused_before_parsing(client: TestClient):
    limit = 4 * (200_000 + 64 * 1024)
    declared = client.post(
        "/v1/predict",
        content=b"x",
        headers=HEADERS | {"Content-Length": str(limit + 1), "Content-Type": "multipart/form-data"},
    )
    assert declared.status_code == 413

    def stream():
        # A well-formed multipart part whose file never ends: only the running byte count
        # can stop it (no Content-Length is sent for a generator body).
        yield (
            b'--x\r\nContent-Disposition: form-data; name="file"; filename="a.png"\r\n'
            b"Content-Type: image/png\r\n\r\n"
        )
        for _ in range(20):
            yield b"0" * 100_000

    chunked = client.post(
        "/v1/predict",
        content=stream(),
        headers=HEADERS | {"Content-Type": "multipart/form-data; boundary=x"},
    )
    assert chunked.status_code == 413
    assert chunked.json()["code"] == "too_large"


def test_validation_errors(client: TestClient):
    assert post_image(client, "/v1/predict", water_png(), top_k=0).status_code == 422
    assert post_image(client, "/v1/explain", water_png(), grid=50).status_code == 422
    missing_file = client.post("/v1/predict", headers=HEADERS)
    assert missing_file.status_code == 422
    assert missing_file.json()["code"] == "invalid_input"
    unknown = post_image(client, "/v1/predict", water_png(), model="nope")
    assert unknown.status_code == 404
    assert unknown.json() == {"detail": "Model 'nope' not found", "code": "not_found"}


# ------------------------------------------------------------------------ access control
def test_api_key_is_required(client: TestClient):
    assert client.get("/v1/models").status_code == 401
    wrong = client.get("/v1/models", headers={"X-API-Key": "x" * 30})
    assert wrong.status_code == 401
    assert wrong.json()["code"] == "unauthorized"
    assert wrong.headers["WWW-Authenticate"] == "API-Key"
    no_key = client.post("/v1/predict", files={"file": ("x.png", water_png())})
    assert no_key.status_code == 401
    # Health checks stay open for orchestrators.
    assert client.get("/health").status_code == 200


def test_open_access_when_no_keys_are_configured(trained: Trained, models_copy, tmp_path):
    with make_client(models_copy, tmp_path, api_keys=[]) as test_client:
        assert test_client.get("/v1/models").status_code == 200


def test_rate_limit(trained: Trained, models_copy: Path, tmp_path: Path):
    with make_client(models_copy, tmp_path, rate_limit_per_minute=2) as test_client:
        statuses = [
            post_image(test_client, "/v1/predict", water_png()).status_code for _ in range(3)
        ]
        assert statuses == [200, 200, 429]
        limited = post_image(test_client, "/v1/predict", water_png())
        assert limited.json()["code"] == "rate_limited"
        assert int(limited.headers["Retry-After"]) >= 1


def test_rate_limiter_windows():
    limiter = RateLimiter(per_minute=1)
    assert limiter.hit("a", now=0) is None
    assert limiter.hit("a", now=10) == 50
    assert limiter.hit("b", now=10) is None
    assert limiter.hit("a", now=61) is None  # a new minute
    assert RateLimiter(0).hit("a") is None
    crowded = RateLimiter(5)
    for index in range(10_002):
        crowded.hit(str(index), now=0)
    crowded.hit("late", now=120)
    assert set(crowded.windows) == {"late"}


def test_security_headers_and_request_id(client: TestClient):
    response = client.get("/health", headers={"X-Request-ID": "abc-123"})
    assert response.headers["X-Request-ID"] == "abc-123"
    assert response.headers["X-Content-Type-Options"] == "nosniff"
    assert response.headers["Cache-Control"] == "no-store"
    generated = client.get("/health", headers={"X-Request-ID": "x" * 100})
    assert len(generated.headers["X-Request-ID"]) == 32


def test_tampered_and_unsigned_bundles_are_not_served(trained, models_copy, tmp_path):
    manifest_path = models_copy / "synthetic-cnn" / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["classes"] = list(reversed(manifest["classes"]))  # silently swap the labels
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with make_client(models_copy, tmp_path) as test_client:
        ready = test_client.get("/ready").json()
        assert ready["models"] == 2
        assert ready["failed"] == ["synthetic-cnn"]


def test_unexpected_errors_return_a_generic_500(client: TestClient, monkeypatch):
    registry = client.app.state.registry
    model = registry.models["synthetic-cnn"]

    def explode(*args, **kwargs):
        raise RuntimeError("secret internal detail")

    monkeypatch.setattr(model.predictor, "predict", explode)
    response = TestClient(client.app, raise_server_exceptions=False).post(
        "/v1/predict",
        params={"model": "synthetic-cnn"},
        files={"file": ("x.png", water_png())},
        headers=HEADERS,
    )
    assert response.status_code == 500
    assert response.json() == {"detail": "Internal server error", "code": "internal_error"}


def test_openapi_documents_the_contract(client: TestClient):
    spec = client.get("/openapi.json").json()
    assert {"/v1/predict", "/v1/predict/batch", "/v1/explain", "/v1/models"} <= set(spec["paths"])
    assert "413" in spec["paths"]["/v1/predict"]["post"]["responses"]


def test_the_api_never_imports_pytorch():
    code = (
        "import sys; import visionai.api.app, visionai.bundle, visionai.inference; "
        "print('torch' in sys.modules)"
    )
    result = subprocess.run(  # noqa: S603
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert result.stdout.strip() == "False"


def test_json_logs_at_info_carry_hashes_never_image_data(trained, models_copy, tmp_path, capsys):
    import logging

    with make_client(models_copy, tmp_path, log_json=True, log_level="INFO") as test_client:
        capsys.readouterr()
        data = water_png()
        response = test_client.post(
            "/v1/predict", files={"file": ("secret-name.png", data)}, headers=HEADERS
        )
        assert response.status_code == 200
        try:
            raise ValueError("boom")
        except ValueError:
            logging.getLogger("visionai.test").exception("with_traceback")
    lines = [json.loads(line) for line in capsys.readouterr().err.splitlines() if line]
    received = next(line for line in lines if line["message"] == "image_received")
    assert received["sha256"] == response.json()["image"]["sha256"][:16]
    assert received["bytes"] == len(data)
    request = next(line for line in lines if line["message"] == "request")
    assert request["status"] == 200
    assert request["path"] == "/v1/predict"
    assert (
        "ValueError: boom"
        in next(x for x in lines if x["message"] == "with_traceback")["exception"]
    )
    everything = json.dumps(lines)
    assert "secret-name" not in everything
    assert API_KEY not in everything
    logging.getLogger().setLevel(logging.WARNING)
