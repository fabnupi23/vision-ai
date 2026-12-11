"""HTTP client the interface uses to talk to the inference API.

The interface never loads models itself: it shows exactly what the deployed API answers.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import httpx

from visionai.config import Settings

SAMPLES_DIR = Path(__file__).resolve().parent / "samples"


class ApiError(RuntimeError):
    def __init__(self, status: int, code: str, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.code = code


def make_client(settings: Settings) -> httpx.Client:
    """Replaced in tests by a Starlette ``TestClient`` (an ``httpx.Client``) bound to the app."""
    headers = {"X-API-Key": settings.ui_api_key.get_secret_value()} if settings.ui_api_key else {}
    return httpx.Client(base_url=settings.api_url, headers=headers, timeout=30.0)


def _check(response: httpx.Response) -> Any:
    if response.is_success:
        return response.json()
    try:
        body = response.json()
        detail = body.get("detail", response.text)
        code = str(body.get("code", "error"))
    except ValueError:
        detail, code = response.text, "error"
    message = detail if isinstance(detail, str) else "The request was rejected"
    raise ApiError(response.status_code, code, message)


def list_models(client: httpx.Client) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = _check(client.get("/v1/models"))
    return result


def predict(
    client: httpx.Client, data: bytes, filename: str, model: str, top_k: int = 5
) -> dict[str, Any]:
    result: dict[str, Any] = _check(
        client.post(
            "/v1/predict",
            params={"model": model, "top_k": top_k},
            files={"file": (filename, data, "application/octet-stream")},
        )
    )
    return result


def explain(
    client: httpx.Client, data: bytes, filename: str, model: str, grid: int = 8
) -> dict[str, Any]:
    result: dict[str, Any] = _check(
        client.post(
            "/v1/explain",
            params={"model": model, "grid": grid},
            files={"file": (filename, data, "application/octet-stream")},
        )
    )
    return result


def samples() -> dict[str, Path]:
    """Bundled test-split examples, keyed by class name."""
    return {path.stem.rsplit("_", 1)[0]: path for path in sorted(SAMPLES_DIR.glob("*.jpg"))}
