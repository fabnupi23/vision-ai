"""Hand-crafted OpenCV features for the classical baseline.

The baseline answers a question every deep-learning result should be measured against: how
far do colour and simple texture statistics get without learning any filters? Each image
becomes a 150-value vector:

* a joint HSV colour histogram, 8 hue x 4 saturation x 4 value bins (128), L1-normalised;
* a histogram of Sobel gradient magnitudes on the grey image, 16 bins (texture: fields and
  water are smooth, residential areas and highways are edge-dense), L1-normalised;
* per-channel RGB mean and standard deviation (6).
"""

from __future__ import annotations

from collections.abc import Sequence

import cv2
import numpy as np
from numpy.typing import NDArray

from visionai.images import RGBImage

HSV_BINS = (8, 4, 4)
GRADIENT_BINS = 16
# Sobel magnitudes of 8-bit images rarely exceed this; larger values share the last bin.
GRADIENT_RANGE = 400.0
FEATURE_SIZE = int(np.prod(HSV_BINS)) + GRADIENT_BINS + 6


def image_features(rgb: RGBImage) -> NDArray[np.float32]:
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    counts = np.asarray(
        cv2.calcHist([hsv], [0, 1, 2], None, list(HSV_BINS), [0, 180, 0, 256, 0, 256]),
        dtype=np.float64,
    ).ravel()
    colour = counts / max(float(counts.sum()), 1.0)

    grey = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    magnitude = cv2.magnitude(
        cv2.Sobel(grey, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(grey, cv2.CV_32F, 0, 1, ksize=3)
    )
    edges, _ = np.histogram(
        np.minimum(magnitude, GRADIENT_RANGE - 1e-3), bins=GRADIENT_BINS, range=(0, GRADIENT_RANGE)
    )
    gradient = edges / max(int(edges.sum()), 1)

    pixels = rgb.reshape(-1, 3).astype(np.float32) / 255.0
    stats = np.concatenate([pixels.mean(axis=0), pixels.std(axis=0)])
    return np.concatenate([colour, gradient, stats]).astype(np.float32)


def batch_features(images: Sequence[RGBImage]) -> NDArray[np.float32]:
    if not images:
        return np.zeros((0, FEATURE_SIZE), dtype=np.float32)
    return np.stack([image_features(image) for image in images])
