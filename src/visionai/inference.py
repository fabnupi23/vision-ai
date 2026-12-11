"""Serving-side classifiers: ONNX Runtime networks and the NumPy linear baseline.

Nothing here imports PyTorch. A :class:`Classifier` turns prepared images (see
:mod:`visionai.preprocess`) into logits; :class:`Predictor` adds what a caller needs on top:
temperature-scaled probabilities, the top-k classes, the low-confidence flag and occlusion
maps.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np
import onnxruntime as ort
from numpy.typing import NDArray

from visionai.features import batch_features
from visionai.images import RGBImage
from visionai.preprocess import Preprocessing

FloatArray = NDArray[np.float32]


class Classifier(Protocol):
    def logits(self, prepared: Sequence[RGBImage]) -> FloatArray:
        """``(N, C)`` raw scores for images already passed through ``Preprocessing.prepare``."""
        ...


class OnnxClassifier:
    def __init__(self, path: Path, preprocessing: Preprocessing, threads: int = 2) -> None:
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        options.log_severity_level = 3
        self.session = ort.InferenceSession(
            str(path), sess_options=options, providers=["CPUExecutionProvider"]
        )
        self.input_name: str = self.session.get_inputs()[0].name
        self.preprocessing = preprocessing

    def logits(self, prepared: Sequence[RGBImage]) -> FloatArray:
        batch = self.preprocessing.normalize(prepared)
        (scores,) = self.session.run(None, {self.input_name: batch})
        return np.asarray(scores, dtype=np.float32)


@dataclass(frozen=True)
class LinearModel:
    """Standardisation followed by a multinomial logistic regression, as plain arrays."""

    mean: FloatArray
    scale: FloatArray
    coef: FloatArray
    intercept: FloatArray

    def __post_init__(self) -> None:
        features = self.mean.shape[0]
        if (
            self.scale.shape != (features,)
            or self.coef.ndim != 2
            or self.coef.shape[1] != features
            or self.intercept.shape != (self.coef.shape[0],)
        ):
            raise ValueError("inconsistent linear model shapes")

    def save(self, path: Path) -> None:
        np.savez(path, mean=self.mean, scale=self.scale, coef=self.coef, intercept=self.intercept)

    @classmethod
    def load(cls, path: Path) -> LinearModel:
        # allow_pickle=False: the archive may only contain plain numeric arrays.
        with np.load(path, allow_pickle=False) as archive:
            return cls(
                *(
                    np.asarray(archive[name], dtype=np.float32)
                    for name in ("mean", "scale", "coef", "intercept")
                )
            )

    def decision(self, features: FloatArray) -> FloatArray:
        standardized = (features - self.mean) / self.scale
        return np.asarray(standardized @ self.coef.T + self.intercept, dtype=np.float32)


class LinearClassifier:
    def __init__(self, model: LinearModel) -> None:
        self.model = model

    def logits(self, prepared: Sequence[RGBImage]) -> FloatArray:
        return self.model.decision(batch_features(prepared))


def softmax(logits: FloatArray) -> FloatArray:
    shifted = logits - logits.max(axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return np.asarray(exp / exp.sum(axis=-1, keepdims=True), dtype=np.float32)


@dataclass(frozen=True)
class ClassScore:
    label: str
    probability: float


@dataclass(frozen=True)
class Prediction:
    label: str
    confidence: float
    low_confidence: bool
    top: list[ClassScore]


@dataclass(frozen=True)
class OcclusionMap:
    label: str
    grid: FloatArray  # (G, G) drop in the predicted class's probability per occluded cell
    overlay: RGBImage  # heat map blended over the prepared image


class Predictor:
    def __init__(
        self,
        classifier: Classifier,
        preprocessing: Preprocessing,
        classes: Sequence[str],
        *,
        temperature: float = 1.0,
        confidence_threshold: float = 0.5,
    ) -> None:
        if temperature <= 0:
            raise ValueError("temperature must be positive")
        self.classifier = classifier
        self.preprocessing = preprocessing
        self.classes = list(classes)
        self.temperature = temperature
        self.confidence_threshold = confidence_threshold

    def probabilities(self, images: Sequence[RGBImage]) -> FloatArray:
        prepared = [self.preprocessing.prepare(image) for image in images]
        return self._probabilities(prepared)

    def _probabilities(self, prepared: Sequence[RGBImage]) -> FloatArray:
        logits = self.classifier.logits(prepared)
        if logits.shape != (len(prepared), len(self.classes)):
            raise ValueError(f"model returned shape {logits.shape}")
        return softmax(logits / np.float32(self.temperature))

    def predict(self, images: Sequence[RGBImage], top_k: int = 3) -> list[Prediction]:
        top_k = max(1, min(top_k, len(self.classes)))
        results = []
        for row in self.probabilities(images):
            order = np.argsort(-row, kind="stable")[:top_k]
            best = float(row[order[0]])
            results.append(
                Prediction(
                    label=self.classes[order[0]],
                    confidence=best,
                    low_confidence=best < self.confidence_threshold,
                    top=[ClassScore(self.classes[i], float(row[i])) for i in order],
                )
            )
        return results

    def occlusion(self, image: RGBImage, grid: int = 8) -> OcclusionMap:
        """Model-agnostic explanation: grey out each cell of a ``grid x grid`` lattice and
        measure how much the predicted class's probability drops.

        It needs ``grid**2 + 1`` forward passes but no gradients, so it works the same for
        the ONNX networks and the linear baseline. Cells are filled with the image's mean
        colour, which removes the cell's content without introducing a strong new edge.
        """
        prepared = self.preprocessing.prepare(image)
        size = prepared.shape[0]
        grid = max(2, min(grid, size // 2))
        edges = np.linspace(0, size, grid + 1).round().astype(int)
        fill = prepared.reshape(-1, 3).mean(axis=0).astype(np.uint8)
        variants = [prepared]
        for row in range(grid):
            for col in range(grid):
                occluded = prepared.copy()
                occluded[edges[row] : edges[row + 1], edges[col] : edges[col + 1]] = fill
                variants.append(occluded)
        probabilities = self._probabilities(variants)
        target = int(np.argmax(probabilities[0]))
        drops = (probabilities[0, target] - probabilities[1:, target]).reshape(grid, grid)
        drops = np.clip(drops, 0.0, None).astype(np.float32)
        return OcclusionMap(self.classes[target], drops, overlay_heatmap(prepared, drops, edges))


def overlay_heatmap(
    prepared: RGBImage, grid: FloatArray, edges: NDArray[np.int_], alpha: float = 0.45
) -> RGBImage:
    """Blends the occlusion grid (scaled to its own maximum) over the image, upsampled so
    small inputs remain legible."""
    size = prepared.shape[0]
    peak = float(grid.max())
    normalized = grid / peak if peak > 0 else np.zeros_like(grid)
    cells = np.zeros((size, size), dtype=np.float32)
    for row in range(grid.shape[0]):
        for col in range(grid.shape[1]):
            cells[edges[row] : edges[row + 1], edges[col] : edges[col + 1]] = normalized[row, col]
    heat_bgr = cv2.applyColorMap((cells * 255).astype(np.uint8), cv2.COLORMAP_VIRIDIS)
    heat = cv2.cvtColor(heat_bgr, cv2.COLOR_BGR2RGB)
    blended = cv2.addWeighted(prepared, 1 - alpha, heat, alpha, 0)
    scale = max(1, 256 // size)
    if scale == 1:
        return np.asarray(blended, dtype=np.uint8)
    enlarged = cv2.resize(blended, (size * scale, size * scale), interpolation=cv2.INTER_NEAREST)
    return np.asarray(enlarged, dtype=np.uint8)
