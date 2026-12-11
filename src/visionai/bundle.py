"""Model bundles: everything needed to serve a model, in one verifiable directory.

```
models/<name>/
├── manifest.json   name, kind, classes, preprocessing, temperature, confidence threshold,
│                   evaluation summary, SHA-256 of every file, optional HMAC signature
└── model.onnx | linear.npz
```

Neither file format executes code when loaded (ONNX is a protobuf graph; the baseline is a
NumPy archive opened with ``allow_pickle=False``), but a swapped model still serves wrong
answers. Loading therefore verifies every checksum, and with ``VISIONAI_MODEL_SIGNING_KEY``
set the manifest itself must carry a valid HMAC-SHA256 signature.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import re
import shutil
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np

from visionai import __version__
from visionai.images import RGBImage
from visionai.inference import (
    Classifier,
    LinearClassifier,
    LinearModel,
    OnnxClassifier,
    Predictor,
)
from visionai.preprocess import Preprocessing

FORMAT_VERSION = 1
MANIFEST = "manifest.json"
NAME_PATTERN = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")
Kind = Literal["onnx", "linear"]
MODEL_FILES: dict[Kind, str] = {"onnx": "model.onnx", "linear": "linear.npz"}


class BundleError(RuntimeError):
    """A bundle is missing, malformed, tampered with or unsigned."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical(manifest: dict[str, Any]) -> bytes:
    body = {k: v for k, v in manifest.items() if k != "signature"}
    return json.dumps(body, sort_keys=True, separators=(",", ":")).encode()


def _sign(manifest: dict[str, Any], key: str) -> str:
    return hmac.new(key.encode(), _canonical(manifest), hashlib.sha256).hexdigest()


def validate_name(name: str) -> str:
    if not NAME_PATTERN.fullmatch(name):
        raise BundleError(
            "bundle names use lowercase letters, digits, '-' and '_' (max 64 characters)"
        )
    return name


@dataclass(frozen=True)
class BundleSpec:
    name: str
    kind: Kind
    classes: list[str]
    preprocessing: Preprocessing
    temperature: float = 1.0
    confidence_threshold: float = 0.5
    metadata: dict[str, Any] | None = None


def save_bundle(
    spec: BundleSpec,
    write_model: Callable[[Path], None],
    models_dir: Path,
    *,
    signing_key: str | None = None,
) -> Path:
    """Writes the bundle atomically: a staging directory renamed into place.

    ``write_model`` receives the path the model file must be written to.
    """
    validate_name(spec.name)
    if len(spec.classes) < 2 or len(set(spec.classes)) != len(spec.classes):
        raise BundleError("a classifier needs at least two distinct classes")
    models_dir.mkdir(parents=True, exist_ok=True)
    target = models_dir / spec.name
    staging = Path(tempfile.mkdtemp(prefix=f".{spec.name}-", dir=models_dir))
    try:
        filename = MODEL_FILES[spec.kind]
        write_model(staging / filename)
        manifest: dict[str, Any] = {
            "format_version": FORMAT_VERSION,
            "name": spec.name,
            "kind": spec.kind,
            "classes": list(spec.classes),
            "preprocessing": spec.preprocessing.to_dict(),
            "temperature": float(spec.temperature),
            "confidence_threshold": float(spec.confidence_threshold),
            "metadata": spec.metadata or {},
            "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "visionai_version": __version__,
            "files": {filename: _sha256(staging / filename)},
        }
        if signing_key:
            manifest["signature"] = _sign(manifest, signing_key)
        (staging / MANIFEST).write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        if target.exists():
            shutil.rmtree(target)
        staging.replace(target)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return target


def read_manifest(directory: Path) -> dict[str, Any]:
    path = directory / MANIFEST
    if not path.is_file():
        raise BundleError(f"no manifest in {directory}")
    try:
        manifest: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise BundleError(f"invalid manifest in {directory}: {exc}") from exc
    if manifest.get("format_version") != FORMAT_VERSION:
        raise BundleError(f"unsupported bundle format in {directory}")
    return manifest


def verify_bundle(directory: Path, *, signing_key: str | None = None) -> dict[str, Any]:
    manifest = read_manifest(directory)
    if signing_key:
        signature = manifest.get("signature")
        if not isinstance(signature, str) or not hmac.compare_digest(
            signature, _sign(manifest, signing_key)
        ):
            raise BundleError(f"bundle {directory.name} is unsigned or its signature is invalid")
    kind = manifest.get("kind")
    if kind not in MODEL_FILES:
        raise BundleError(f"unknown model kind {kind!r}")
    files = manifest.get("files")
    expected = MODEL_FILES[kind]
    if not isinstance(files, dict) or set(files) != {expected}:
        raise BundleError(f"bundle {directory.name} must list exactly {expected}")
    path = directory / expected
    if not path.is_file():
        raise BundleError(f"bundle {directory.name} is missing {expected}")
    if not hmac.compare_digest(_sha256(path), str(files[expected])):
        raise BundleError(f"checksum mismatch for {directory.name}/{expected}")
    return manifest


def load_bundle(
    directory: Path, *, signing_key: str | None = None, threads: int = 2
) -> tuple[Predictor, dict[str, Any]]:
    manifest = verify_bundle(directory, signing_key=signing_key)
    try:
        preprocessing = Preprocessing.from_dict(manifest["preprocessing"])
        classes = [str(c) for c in manifest["classes"]]
        classifier: Classifier
        if manifest["kind"] == "onnx":
            classifier = OnnxClassifier(directory / "model.onnx", preprocessing, threads)
        else:
            classifier = LinearClassifier(LinearModel.load(directory / "linear.npz"))
        predictor = Predictor(
            classifier,
            preprocessing,
            classes,
            temperature=float(manifest["temperature"]),
            confidence_threshold=float(manifest["confidence_threshold"]),
        )
        # A smoke inference catches a graph or array that does not match the manifest.
        probe = predictor.probabilities([_probe(preprocessing)])
    except BundleError:
        raise
    except Exception as exc:
        raise BundleError(f"bundle {directory.name} could not be loaded: {exc}") from exc
    if probe.shape != (1, len(classes)):  # pragma: no cover - guarded inside Predictor
        raise BundleError(f"bundle {directory.name} returns the wrong number of classes")
    return predictor, manifest


def _probe(preprocessing: Preprocessing) -> RGBImage:
    size = preprocessing.input_size
    return np.full((size, size, 3), 128, dtype=np.uint8)


def list_bundles(models_dir: Path) -> list[Path]:
    if not models_dir.is_dir():
        return []
    return sorted(
        p
        for p in models_dir.iterdir()
        if p.is_dir() and not p.name.startswith(".") and (p / MANIFEST).is_file()
    )
