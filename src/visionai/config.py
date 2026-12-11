"""Typed settings loaded from ``VISIONAI_*`` environment variables."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="VISIONAI_", env_file=".env", env_file_encoding="utf-8", extra="ignore"
    )

    environment: Literal["development", "test", "production"] = "development"

    # --- Storage -------------------------------------------------------------------
    data_dir: Path = Path("data")
    runs_dir: Path = Path("runs")
    models_dir: Path = Path("models")

    # --- API -----------------------------------------------------------------------
    api_keys: Annotated[list[SecretStr], NoDecode] = Field(
        default_factory=list,
        description="Accepted X-API-Key values; required in production, optional otherwise",
    )
    default_model: str | None = Field(
        default=None,
        description="Model used when a request names none; the best by test F1 if unset",
    )
    max_upload_bytes: int = Field(default=5 * 1024 * 1024, ge=1024, le=50 * 1024 * 1024)
    max_pixels: int = Field(
        default=16_000_000, ge=4096, description="Decoded size limit (decompression bombs)"
    )
    max_batch: int = Field(default=16, ge=1, le=64)
    rate_limit_per_minute: int = Field(default=120, ge=0, description="Per client; 0 disables")
    inference_threads: int = Field(default=2, ge=1, le=32)
    cors_origins: list[str] = Field(default_factory=list)

    # --- Model integrity -----------------------------------------------------------
    model_signing_key: SecretStr | None = Field(
        default=None,
        description="When set, bundles are signed on save and unsigned or tampered bundles "
        "are refused on load (HMAC-SHA256 over the manifest)",
    )

    # --- User interface ------------------------------------------------------------
    api_url: str = Field(default="http://127.0.0.1:8000", description="API used by the UI")
    ui_api_key: SecretStr | None = Field(
        default=None, description="X-API-Key the UI sends to the API"
    )

    log_level: str = "INFO"
    log_json: bool = True

    @field_validator("api_keys", mode="before")
    @classmethod
    def _split_keys(cls, value: object) -> object:
        if isinstance(value, str):
            return [part.strip() for part in value.split(",") if part.strip()]
        return value

    @field_validator("api_keys")
    @classmethod
    def _strong_keys(cls, value: list[SecretStr]) -> list[SecretStr]:
        for key in value:
            if len(key.get_secret_value()) < 24:
                raise ValueError("API keys must be at least 24 characters long")
        return value

    @field_validator("model_signing_key")
    @classmethod
    def _strong_signing_key(cls, value: SecretStr | None) -> SecretStr | None:
        if value is not None and len(value.get_secret_value()) < 32:
            raise ValueError("the model signing key must be at least 32 characters long")
        return value

    @model_validator(mode="after")
    def _production_guards(self) -> Settings:
        if self.environment == "production":
            if not self.api_keys:
                raise ValueError("VISIONAI_API_KEYS is required in production")
            if self.model_signing_key is None:
                raise ValueError("VISIONAI_MODEL_SIGNING_KEY is required in production")
        return self


@lru_cache
def get_settings() -> Settings:
    return Settings()
