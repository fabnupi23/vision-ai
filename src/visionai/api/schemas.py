"""Response models of the inference API."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class Health(BaseModel):
    status: Literal["ok"]
    version: str


class Readiness(BaseModel):
    status: Literal["ready", "not_ready"]
    models: int
    failed: list[str]
    default_model: str | None


class ClassScore(BaseModel):
    label: str
    probability: float = Field(ge=0, le=1)


class PredictionOut(BaseModel):
    label: str
    confidence: float = Field(ge=0, le=1, description="Calibrated probability of the label")
    low_confidence: bool = Field(
        description="Confidence is below the model's threshold, chosen on the validation split "
        "for the target precision. Not an out-of-distribution detector."
    )
    top: list[ClassScore]


class ImageMeta(BaseModel):
    format: str
    width: int
    height: int
    sha256: str


class PredictResponse(BaseModel):
    model: str
    prediction: PredictionOut
    image: ImageMeta
    elapsed_ms: float


class BatchItem(BaseModel):
    index: int
    prediction: PredictionOut | None = None
    image: ImageMeta | None = None
    error: str | None = Field(default=None, description="Machine-readable reason, e.g. 'corrupt'")
    detail: str | None = None


class BatchResponse(BaseModel):
    model: str
    results: list[BatchItem]
    elapsed_ms: float


class ExplainResponse(BaseModel):
    model: str
    label: str
    confidence: float
    grid: list[list[float]] = Field(
        description="Drop in the label's probability when each cell is occluded (row-major)"
    )
    overlay_png_base64: str
    elapsed_ms: float


class ModelInfo(BaseModel):
    name: str
    kind: str
    classes: list[str]
    input_size: int
    temperature: float
    confidence_threshold: float
    signed: bool
    default: bool
    created_at: str
    dataset: dict[str, Any] | None
    evaluation: dict[str, Any] | None
    parameters: int | None


class ErrorBody(BaseModel):
    detail: Any
    code: str
