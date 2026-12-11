"""The one preprocessing path, shared by training, evaluation and serving.

Training/serving skew is the classic silent failure of deployed vision models: images are
resized one way in a training notebook and another way in the service. Here both sides call
the same two functions, and the parameters travel inside the model bundle:

* :meth:`Preprocessing.prepare` - centre-crop to a square and resize with OpenCV to the
  model's input size (``INTER_AREA`` when shrinking, ``INTER_LINEAR`` when enlarging),
  still ``uint8`` RGB. Occlusion maps are drawn on this image.
* :meth:`Preprocessing.normalize` - scale to ``[0, 1]``, standardise per channel and move
  channels first, giving the ``float32`` ``(N, 3, S, S)`` tensor the networks expect.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray

from visionai.images import RGBImage

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def center_crop_square(rgb: RGBImage) -> RGBImage:
    height, width = rgb.shape[:2]
    side = min(height, width)
    top = (height - side) // 2
    left = (width - side) // 2
    return rgb[top : top + side, left : left + side]


@dataclass(frozen=True)
class Preprocessing:
    input_size: int = 64
    mean: tuple[float, float, float] = field(default=IMAGENET_MEAN)
    std: tuple[float, float, float] = field(default=IMAGENET_STD)

    def __post_init__(self) -> None:
        if not 16 <= self.input_size <= 512:
            raise ValueError("input_size must be between 16 and 512")
        if len(self.mean) != 3 or len(self.std) != 3 or min(self.std) <= 0:
            raise ValueError("mean and std need three values; std must be positive")

    def prepare(self, rgb: RGBImage) -> RGBImage:
        if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
            raise ValueError("expected an (H, W, 3) uint8 RGB image")
        square = center_crop_square(rgb)
        side = square.shape[0]
        if side == self.input_size:
            return np.ascontiguousarray(square)
        interpolation = cv2.INTER_AREA if side > self.input_size else cv2.INTER_LINEAR
        resized = cv2.resize(
            square, (self.input_size, self.input_size), interpolation=interpolation
        )
        return np.asarray(resized, dtype=np.uint8)

    def normalize(self, prepared: Sequence[RGBImage] | NDArray[np.uint8]) -> NDArray[np.float32]:
        batch = np.asarray(prepared, dtype=np.float32) / np.float32(255.0)
        if batch.ndim == 3:
            batch = batch[None]
        mean = np.asarray(self.mean, dtype=np.float32)
        std = np.asarray(self.std, dtype=np.float32)
        standardized = (batch - mean) / std
        return np.ascontiguousarray(standardized.transpose(0, 3, 1, 2), dtype=np.float32)

    def to_dict(self) -> dict[str, Any]:
        return {"input_size": self.input_size, "mean": list(self.mean), "std": list(self.std)}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Preprocessing:
        mean = tuple(float(v) for v in data["mean"])
        std = tuple(float(v) for v in data["std"])
        if len(mean) != 3 or len(std) != 3:
            raise ValueError("mean and std need three values")
        return cls(int(data["input_size"]), (mean[0], mean[1], mean[2]), (std[0], std[1], std[2]))
