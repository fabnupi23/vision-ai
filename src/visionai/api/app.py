"""FastAPI inference service.

Bundles are loaded from ``VISIONAI_MODELS_DIR`` once at startup (each one verified, see
:mod:`visionai.bundle`) and served read-only with ONNX Runtime; this module never imports
PyTorch. Inference is CPU-bound, so the endpoints are plain ``def`` functions that FastAPI
runs in its thread pool, and a semaphore caps concurrent inferences so a burst of requests
queues instead of oversubscribing the CPU.

Uploaded images are treated as hostile input (see :mod:`visionai.images`) and are never
stored or logged: logs carry the image's SHA-256 prefix and size only.

No ``from __future__ import annotations`` here: FastAPI must resolve the annotations of the
dependencies defined inside :func:`create_app` at runtime.
"""

import base64
import hashlib
import hmac
import logging
import threading
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Annotated, Any

from fastapi import Depends, FastAPI, File, HTTPException, Query, Request, Response, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.security import APIKeyHeader
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from visionai import __version__
from visionai.api.schemas import (
    BatchItem,
    BatchResponse,
    ClassScore,
    ErrorBody,
    ExplainResponse,
    Health,
    ImageMeta,
    ModelInfo,
    PredictionOut,
    PredictResponse,
    Readiness,
)
from visionai.bundle import BundleError, list_bundles, load_bundle
from visionai.config import Settings, get_settings
from visionai.images import ImageError, RGBImage, decode_image, encode_png, inspect_image
from visionai.inference import Prediction, Predictor
from visionai.logs import configure_logging

logger = logging.getLogger("visionai.api")

SECURITY_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "no-referrer",
    "Cache-Control": "no-store",
}
ERROR_CODES = {
    400: "invalid_image",
    401: "unauthorized",
    404: "not_found",
    413: "too_large",
    422: "invalid_input",
    429: "rate_limited",
}
ERROR_RESPONSES: dict[int | str, dict[str, Any]] = {
    code: {"model": ErrorBody} for code in (400, 401, 404, 413, 422, 429)
}


# --------------------------------------------------------------------------- registry
@dataclass
class LoadedModel:
    predictor: Predictor
    manifest: dict[str, Any]

    @property
    def macro_f1(self) -> float:
        evaluation = self.manifest.get("metadata", {}).get("evaluation") or {}
        return float(evaluation.get("macro_f1", 0.0))


@dataclass
class Registry:
    models: dict[str, LoadedModel] = field(default_factory=dict)
    failed: list[str] = field(default_factory=list)
    default: str | None = None

    @classmethod
    def load(cls, settings: Settings) -> "Registry":
        registry = cls()
        key = settings.model_signing_key.get_secret_value() if settings.model_signing_key else None
        for directory in list_bundles(settings.models_dir):
            try:
                predictor, manifest = load_bundle(
                    directory, signing_key=key, threads=settings.inference_threads
                )
            except (BundleError, OSError) as exc:
                registry.failed.append(directory.name)
                logger.error("model_rejected", extra={"model": directory.name, "reason": str(exc)})
                continue
            registry.models[manifest["name"]] = LoadedModel(predictor, manifest)
            logger.info("model_loaded", extra={"model": manifest["name"], "kind": manifest["kind"]})
        if settings.default_model in registry.models:
            registry.default = settings.default_model
        elif registry.models:
            if settings.default_model:
                logger.warning("default_model_missing", extra={"model": settings.default_model})
            registry.default = max(
                registry.models, key=lambda name: (registry.models[name].macro_f1, name)
            )
        return registry


def model_info(model: LoadedModel, default: bool) -> ModelInfo:
    manifest = model.manifest
    metadata = manifest.get("metadata", {})
    return ModelInfo(
        name=manifest["name"],
        kind=manifest["kind"],
        classes=manifest["classes"],
        input_size=manifest["preprocessing"]["input_size"],
        temperature=manifest["temperature"],
        confidence_threshold=manifest["confidence_threshold"],
        signed="signature" in manifest,
        default=default,
        created_at=manifest["created_at"],
        dataset=metadata.get("dataset"),
        evaluation=metadata.get("evaluation"),
        parameters=metadata.get("parameters"),
    )


# --------------------------------------------------------------------------- guards
class _BodyTooLargeError(Exception):
    pass


class BodyLimitMiddleware:
    """Refuses request bodies over ``max_bytes``: up front from ``Content-Length``, and while
    streaming for chunked uploads, before the multipart parser spools them to disk."""

    def __init__(self, app: ASGIApp, max_bytes: int) -> None:
        self.app = app
        self.max_bytes = max_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        headers = dict(scope.get("headers") or [])
        length = headers.get(b"content-length", b"")
        if length.isdigit() and int(length) > self.max_bytes:
            await self._reject(scope, receive, send)
            return
        received = 0
        started = False
        exceeded = False

        async def limited_receive() -> Message:
            nonlocal received, exceeded
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > self.max_bytes:
                    exceeded = True
                    raise _BodyTooLargeError
            return message

        async def tracking_send(message: Message) -> None:
            nonlocal started
            if exceeded:
                # FastAPI turns any failure while parsing a form into a 400; the real reason
                # is the size limit, so that response is replaced by the 413.
                if message["type"] == "http.response.start" and not started:
                    started = True
                    await self._reject(scope, receive, send)
                return
            if message["type"] == "http.response.start":
                started = True
            await send(message)

        try:
            await self.app(scope, limited_receive, tracking_send)
        except _BodyTooLargeError:
            if not started:
                await self._reject(scope, receive, send)

    async def _reject(self, scope: Scope, receive: Receive, send: Send) -> None:
        response = JSONResponse(
            status_code=413,
            content={"detail": f"Body larger than {self.max_bytes} bytes", "code": "too_large"},
            headers=SECURITY_HEADERS,
        )
        await response(scope, receive, send)


class RateLimiter:
    """Fixed one-minute windows per client address, in memory (one process)."""

    def __init__(self, per_minute: int) -> None:
        self.per_minute = per_minute
        self.windows: dict[str, tuple[int, int]] = {}
        self.lock = threading.Lock()

    def hit(self, client: str, now: float | None = None) -> int | None:
        """Records a request; returns seconds to wait if the client is over its limit."""
        if self.per_minute <= 0:
            return None
        moment = time.time() if now is None else now
        window = int(moment // 60)
        with self.lock:
            if len(self.windows) > 10_000:
                self.windows = {k: v for k, v in self.windows.items() if v[0] == window}
            start, count = self.windows.get(client, (window, 0))
            count = count + 1 if start == window else 1
            self.windows[client] = (window, count)
            if count > self.per_minute:
                return max(1, int((window + 1) * 60 - moment))
        return None


def _prediction_out(prediction: Prediction) -> PredictionOut:
    return PredictionOut(
        label=prediction.label,
        confidence=prediction.confidence,
        low_confidence=prediction.low_confidence,
        top=[ClassScore(label=s.label, probability=s.probability) for s in prediction.top],
    )


# --------------------------------------------------------------------------- app
def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()
    configure_logging(settings.log_level, settings.log_json)
    limiter = RateLimiter(settings.rate_limit_per_minute)
    inference_slots = threading.BoundedSemaphore(4)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.registry = Registry.load(settings)
        if not settings.api_keys:
            logger.warning("api_auth_disabled", extra={"environment": settings.environment})
        yield

    app = FastAPI(
        title="VisionAI API",
        version=__version__,
        description=(
            "Land-use classification of Sentinel-2 RGB image patches (EuroSAT classes). "
            "Upload JPEG or PNG images; the models were trained on 64x64 patches at 10 m "
            "resolution and give meaningless answers for other kinds of images."
        ),
        lifespan=lifespan,
    )
    if settings.cors_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=settings.cors_origins,
            allow_methods=["GET", "POST"],
            allow_headers=["X-API-Key", "Content-Type"],
        )
    # Multipart overhead per file is well under 64 KiB.
    app.add_middleware(
        BodyLimitMiddleware,
        max_bytes=settings.max_batch * (settings.max_upload_bytes + 64 * 1024),
    )

    @app.middleware("http")
    async def request_context(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        request_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex
        if len(request_id) > 64 or not request_id.isprintable():
            request_id = uuid.uuid4().hex
        started = time.perf_counter()
        response = await call_next(request)
        response.headers["X-Request-ID"] = request_id
        for name, value in SECURITY_HEADERS.items():
            response.headers.setdefault(name, value)
        logger.info(
            "request",
            extra={
                "request_id": request_id,
                "method": request.method,
                "path": request.url.path,
                "status": response.status_code,
                "ms": round((time.perf_counter() - started) * 1000, 2),
            },
        )
        return response

    @app.exception_handler(HTTPException)
    async def http_error(request: Request, exc: HTTPException) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content={"detail": exc.detail, "code": ERROR_CODES.get(exc.status_code, "error")},
            headers=exc.headers,
        )

    @app.exception_handler(ImageError)
    async def image_error(request: Request, exc: ImageError) -> JSONResponse:
        status = 413 if exc.code == "too_large" else 400
        return JSONResponse(status_code=status, content={"detail": str(exc), "code": exc.code})

    @app.exception_handler(RequestValidationError)
    async def validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
        errors = [
            {"loc": list(e.get("loc", ())), "msg": e.get("msg", ""), "type": e.get("type", "")}
            for e in exc.errors()[:20]
        ]
        return JSONResponse(status_code=422, content={"detail": errors, "code": "invalid_input"})

    @app.exception_handler(Exception)
    async def unhandled(request: Request, exc: Exception) -> JSONResponse:
        logger.exception("unhandled_error")
        return JSONResponse(
            status_code=500, content={"detail": "Internal server error", "code": "internal_error"}
        )

    # ------------------------------------------------------------------ dependencies
    api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)

    def require_api_key(key: Annotated[str | None, Depends(api_key_header)]) -> None:
        if not settings.api_keys:
            return
        if key is None or not any(
            hmac.compare_digest(key.encode(), k.get_secret_value().encode())
            for k in settings.api_keys
        ):
            raise HTTPException(
                status_code=401,
                detail="Missing or invalid API key",
                headers={"WWW-Authenticate": "API-Key"},
            )

    def rate_limit(request: Request) -> None:
        client = request.client.host if request.client else "unknown"
        retry_after = limiter.hit(client)
        if retry_after is not None:
            raise HTTPException(
                status_code=429,
                detail="Too many requests",
                headers={"Retry-After": str(retry_after)},
            )

    def registry(request: Request) -> Registry:
        return request.app.state.registry  # type: ignore[no-any-return]

    def resolve_model(
        reg: Annotated[Registry, Depends(registry)],
        model: Annotated[
            str | None,
            Query(max_length=64, description="Model name; the default model if omitted"),
        ] = None,
    ) -> tuple[str, LoadedModel]:
        name = model or reg.default
        if name is None or name not in reg.models:
            raise HTTPException(status_code=404, detail=f"Model '{name}' not found")
        return name, reg.models[name]

    def read_image(upload: UploadFile) -> tuple[RGBImage, ImageMeta]:
        data = upload.file.read(settings.max_upload_bytes + 1)
        image = decode_image(
            data, max_bytes=settings.max_upload_bytes, max_pixels=settings.max_pixels
        )
        info = inspect_image(data)
        digest = hashlib.sha256(data).hexdigest()
        logger.info("image_received", extra={"sha256": digest[:16], "bytes": len(data)})
        meta = ImageMeta(format=info.format, width=info.width, height=info.height, sha256=digest)
        return image, meta

    guarded = [Depends(require_api_key), Depends(rate_limit)]
    SelectedModel = Annotated[tuple[str, LoadedModel], Depends(resolve_model)]  # noqa: N806

    # ------------------------------------------------------------------ routes
    @app.get("/health", response_model=Health, tags=["health"])
    def health() -> Health:
        return Health(status="ok", version=__version__)

    @app.get("/ready", response_model=Readiness, tags=["health"])
    def ready(reg: Annotated[Registry, Depends(registry)], response: Response) -> Readiness:
        ok = bool(reg.models)
        if not ok:
            response.status_code = 503
        return Readiness(
            status="ready" if ok else "not_ready",
            models=len(reg.models),
            failed=reg.failed,
            default_model=reg.default,
        )

    @app.get(
        "/v1/models",
        response_model=list[ModelInfo],
        tags=["models"],
        dependencies=[Depends(require_api_key)],
        responses=ERROR_RESPONSES,
    )
    def list_models(reg: Annotated[Registry, Depends(registry)]) -> list[ModelInfo]:
        return [model_info(m, name == reg.default) for name, m in sorted(reg.models.items())]

    @app.get(
        "/v1/models/{name}",
        response_model=ModelInfo,
        tags=["models"],
        dependencies=[Depends(require_api_key)],
        responses=ERROR_RESPONSES,
    )
    def get_model(name: str, reg: Annotated[Registry, Depends(registry)]) -> ModelInfo:
        if name not in reg.models:
            raise HTTPException(status_code=404, detail=f"Model '{name}' not found")
        return model_info(reg.models[name], name == reg.default)

    @app.post(
        "/v1/predict",
        response_model=PredictResponse,
        tags=["inference"],
        dependencies=guarded,
        responses=ERROR_RESPONSES,
    )
    def predict(
        file: Annotated[UploadFile, File(description="JPEG or PNG image")],
        selected: SelectedModel,
        top_k: Annotated[int, Query(ge=1, le=10)] = 3,
    ) -> PredictResponse:
        name, model = selected
        started = time.perf_counter()
        image, meta = read_image(file)
        with inference_slots:
            prediction = model.predictor.predict([image], top_k=top_k)[0]
        return PredictResponse(
            model=name,
            prediction=_prediction_out(prediction),
            image=meta,
            elapsed_ms=round((time.perf_counter() - started) * 1000, 2),
        )

    @app.post(
        "/v1/predict/batch",
        response_model=BatchResponse,
        tags=["inference"],
        dependencies=guarded,
        responses=ERROR_RESPONSES,
    )
    def predict_batch(
        files: Annotated[list[UploadFile], File(description="Up to max_batch JPEG/PNG images")],
        selected: SelectedModel,
        top_k: Annotated[int, Query(ge=1, le=10)] = 3,
    ) -> BatchResponse:
        if len(files) > settings.max_batch:
            raise HTTPException(
                status_code=413, detail=f"At most {settings.max_batch} images per request"
            )
        name, model = selected
        started = time.perf_counter()
        results: list[BatchItem] = []
        valid: list[tuple[int, RGBImage, ImageMeta]] = []
        for index, upload in enumerate(files):
            try:
                image, meta = read_image(upload)
            except ImageError as exc:
                results.append(BatchItem(index=index, error=exc.code, detail=str(exc)))
                continue
            valid.append((index, image, meta))
        if valid:
            with inference_slots:
                predictions = model.predictor.predict([v[1] for v in valid], top_k=top_k)
            for (index, _, meta), prediction in zip(valid, predictions, strict=True):
                results.append(
                    BatchItem(index=index, prediction=_prediction_out(prediction), image=meta)
                )
        results.sort(key=lambda item: item.index)
        return BatchResponse(
            model=name,
            results=results,
            elapsed_ms=round((time.perf_counter() - started) * 1000, 2),
        )

    @app.post(
        "/v1/explain",
        response_model=ExplainResponse,
        tags=["inference"],
        dependencies=guarded,
        responses=ERROR_RESPONSES,
    )
    def explain(
        file: Annotated[UploadFile, File(description="JPEG or PNG image")],
        selected: SelectedModel,
        grid: Annotated[int, Query(ge=2, le=16, description="Occlusion grid size")] = 8,
    ) -> ExplainResponse:
        name, model = selected
        started = time.perf_counter()
        image, _ = read_image(file)
        with inference_slots:
            occlusion = model.predictor.occlusion(image, grid=grid)
            confidence = float(model.predictor.probabilities([image])[0].max())
        return ExplainResponse(
            model=name,
            label=occlusion.label,
            confidence=confidence,
            grid=[[round(float(v), 5) for v in row] for row in occlusion.grid],
            overlay_png_base64=base64.b64encode(encode_png(occlusion.overlay)).decode("ascii"),
            elapsed_ms=round((time.perf_counter() - started) * 1000, 2),
        )

    return app
