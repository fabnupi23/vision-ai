"""Paired comparison of two bundles on the test split (exact McNemar test).

    python scripts/compare_models.py eurosat-cnn eurosat-mobilenet

Accuracy differences of a fraction of a point on a few thousand images are often noise. The
McNemar test looks only at the images on which the two models disagree: if each is right on
about as many of them as the other, the difference is not evidence of a better model.
Requires the prepared manifest and the cached test split (`visionai prepare`, `visionai train`).
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np

from visionai.bundle import load_bundle
from visionai.data.dataset import Manifest, labels_of, load_split
from visionai.preprocess import Preprocessing


def exact_mcnemar(only_a: int, only_b: int) -> float:
    """Two-sided exact binomial test on the discordant pairs."""
    n, k = only_a + only_b, min(only_a, only_b)
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2**n)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("model_a")
    parser.add_argument("model_b")
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    parser.add_argument("--archive", type=Path, default=Path("data/raw/EuroSAT_RGB.zip"))
    parser.add_argument(
        "--manifest", type=Path, default=Path("data/processed/EuroSAT_RGB.manifest.json")
    )
    args = parser.parse_args()
    manifest = Manifest.load(args.manifest)
    records = manifest.split("test")
    labels = labels_of(records, manifest.classes)
    correct = {}
    for name in (args.model_a, args.model_b):
        predictor, bundle = load_bundle(args.models_dir / name)
        size = bundle["preprocessing"]["input_size"]
        images = load_split(args.archive, records, Preprocessing(input_size=size))
        predicted = np.concatenate(
            [
                predictor.probabilities(list(images[i : i + 512])).argmax(1)
                for i in range(0, len(images), 512)
            ]
        )
        correct[name] = predicted == labels
        print(f"{name}: accuracy {correct[name].mean():.4f} on {len(labels)} test images")
    a, b = correct[args.model_a], correct[args.model_b]
    only_a, only_b = int((a & ~b).sum()), int((~a & b).sum())
    print(f"only {args.model_a} right: {only_a}; only {args.model_b} right: {only_b}")
    print(f"exact McNemar p = {exact_mcnemar(only_a, only_b):.3g}")


if __name__ == "__main__":
    main()
