"""A tiny synthetic stand-in for EuroSAT, for tests, CI and the Docker smoke test.

Same archive layout (``<root>/<class>/<class>_<n>.jpg``, 64x64 JPEG), so every stage of the
pipeline - manifest, grouping, split, training, export, bundle, API - runs unchanged without
downloading the real dataset. The four classes differ in colour and texture so that a small
model learns them in seconds. Numbers measured on it say nothing about EuroSAT.
"""

from __future__ import annotations

import zipfile
from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray

from visionai.images import RGBImage, encode_jpeg

SIZE = 64
Generator = Callable[[np.random.Generator], RGBImage]


def _noise(rng: np.random.Generator, base: tuple[int, int, int], spread: float) -> RGBImage:
    field = rng.normal(0, spread, (SIZE, SIZE, 1)) + rng.normal(0, spread / 3, (SIZE, SIZE, 3))
    tint = np.asarray(base, dtype=np.float32) + rng.normal(0, 12, 3)
    return np.clip(field + tint, 0, 255).astype(np.uint8)


def water(rng: np.random.Generator) -> RGBImage:
    image = _noise(rng, (30, 60, 110), 4)
    return np.asarray(cv2.GaussianBlur(image, (5, 5), 0), dtype=np.uint8)


def vegetation(rng: np.random.Generator) -> RGBImage:
    image = _noise(rng, (50, 110, 45), 18)
    return np.asarray(cv2.GaussianBlur(image, (3, 3), 0), dtype=np.uint8)


def urban(rng: np.random.Generator) -> RGBImage:
    image = _noise(rng, (135, 130, 125), 10)
    step = int(rng.integers(8, 14))
    offset = int(rng.integers(0, step))
    for position in range(offset, SIZE, step):
        image[position : position + 2, :] = 210
        image[:, position : position + 2] = 210
    return image


def bare_soil(rng: np.random.Generator) -> RGBImage:
    image = _noise(rng, (180, 150, 105), 14)
    rows = np.arange(SIZE)[:, None] + np.zeros((1, SIZE))
    stripes = (np.sin(rows / rng.uniform(2.5, 4.0)) * 12).astype(np.int16)
    striped = np.clip(image.astype(np.int16) + stripes[..., None], 0, 255)
    return np.asarray(striped, dtype=np.uint8)


CLASSES: dict[str, Generator] = {
    "BareSoil": bare_soil,
    "Urban": urban,
    "Vegetation": vegetation,
    "Water": water,
}


def generate_images(per_class: int, seed: int = 0) -> dict[str, list[NDArray[np.uint8]]]:
    rng = np.random.default_rng(seed)
    return {name: [make(rng) for _ in range(per_class)] for name, make in CLASSES.items()}


def write_archive(path: Path, *, per_class: int = 40, seed: int = 0) -> Path:
    """Writes the synthetic archive. Deterministic for a given ``per_class`` and ``seed``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_STORED) as archive:
        for name, images in generate_images(per_class, seed).items():
            for index, image in enumerate(images):
                info = zipfile.ZipInfo(
                    f"Synthetic/{name}/{name}_{index}.jpg", (2024, 1, 1, 0, 0, 0)
                )
                archive.writestr(info, encode_jpeg(image))
    return path
