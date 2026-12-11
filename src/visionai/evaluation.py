"""Classification metrics, calibration and confidence thresholds (NumPy only).

* Accuracy hides weak classes, so macro F1 (every class weighs the same) is the headline
  metric, with per-class precision, recall and F1 and the confusion matrix beside it.
* Expected calibration error (ECE, 15 equal-width bins): the gap between how confident the
  model says it is and how often it is right. Measured before and after temperature scaling.
* Temperature scaling (Guo et al., 2017) divides the logits by one scalar ``T`` fitted on the
  validation split by minimising the negative log-likelihood. It changes the probabilities,
  never the predicted class.
* The low-confidence threshold is chosen on the validation split too: the lowest confidence
  above which validation accuracy reaches ``target_precision`` (0.99 by default: the target
  must exceed the model's overall accuracy, or the threshold falls to 0 and nothing is ever
  flagged). Test coverage and accuracy at that threshold are then reported, never tuned on
  the test split.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float32] | NDArray[np.float64]
IntArray = NDArray[np.int64]


def softmax(logits: FloatArray) -> NDArray[np.float64]:
    shifted = np.asarray(logits, dtype=np.float64)
    shifted = shifted - shifted.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return np.asarray(exp / exp.sum(axis=1, keepdims=True))


def confusion_matrix(labels: IntArray, predicted: IntArray, classes: int) -> IntArray:
    matrix = np.zeros((classes, classes), dtype=np.int64)
    np.add.at(matrix, (labels, predicted), 1)
    return matrix


def per_class(matrix: IntArray, names: Sequence[str]) -> list[dict[str, Any]]:
    rows = []
    for index, name in enumerate(names):
        tp = int(matrix[index, index])
        support = int(matrix[index].sum())
        predicted = int(matrix[:, index].sum())
        precision = tp / predicted if predicted else 0.0
        recall = tp / support if support else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        rows.append(
            {
                "class": name,
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "support": support,
            }
        )
    return rows


def nll(probabilities: FloatArray, labels: IntArray) -> float:
    picked = np.clip(probabilities[np.arange(len(labels)), labels], 1e-12, 1.0)
    return float(-np.log(picked).mean())


def expected_calibration_error(
    probabilities: FloatArray, labels: IntArray, bins: int = 15
) -> float:
    confidence = probabilities.max(axis=1)
    correct = probabilities.argmax(axis=1) == labels
    edges = np.linspace(0.0, 1.0, bins + 1)
    error = 0.0
    for low, high in itertools.pairwise(edges):
        mask = (confidence > low) & (confidence <= high)
        if mask.any():
            error += mask.mean() * abs(float(correct[mask].mean()) - float(confidence[mask].mean()))
    return float(error)


def fit_temperature(logits: FloatArray, labels: IntArray) -> float:
    """Golden-section search for the ``T`` in ``[0.05, 20]`` minimising validation NLL
    (the objective is unimodal in ``log T``)."""

    def objective(log_t: float) -> float:
        return nll(softmax(np.asarray(logits, dtype=np.float64) / math.exp(log_t)), labels)

    low, high = math.log(0.05), math.log(20.0)
    ratio = (math.sqrt(5) - 1) / 2
    a = high - ratio * (high - low)
    b = low + ratio * (high - low)
    fa, fb = objective(a), objective(b)
    for _ in range(80):
        if fa < fb:
            high, b, fb = b, a, fa
            a = high - ratio * (high - low)
            fa = objective(a)
        else:
            low, a, fa = a, b, fb
            b = low + ratio * (high - low)
            fb = objective(b)
    return float(math.exp((low + high) / 2))


def choose_threshold(
    probabilities: FloatArray, labels: IntArray, target_precision: float = 0.99
) -> float:
    """Lowest confidence ``t`` (0.01 grid) at which predictions with confidence >= ``t``
    reach ``target_precision`` accuracy; 0.99 if no threshold reaches it."""
    confidence = probabilities.max(axis=1)
    correct = probabilities.argmax(axis=1) == labels
    for threshold in np.round(np.arange(0.0, 1.0, 0.01), 2):
        accepted = confidence >= threshold
        if accepted.any() and float(correct[accepted].mean()) >= target_precision:
            return float(threshold)
    return 0.99


def selective(probabilities: FloatArray, labels: IntArray, threshold: float) -> dict[str, float]:
    confidence = probabilities.max(axis=1)
    accepted = confidence >= threshold
    correct = probabilities.argmax(axis=1) == labels
    return {
        "threshold": threshold,
        "coverage": float(accepted.mean()),
        "accuracy_on_accepted": float(correct[accepted].mean()) if accepted.any() else 0.0,
        "accuracy_on_flagged": float(correct[~accepted].mean()) if (~accepted).any() else 0.0,
    }


def evaluate(
    logits: FloatArray,
    labels: IntArray,
    classes: Sequence[str],
    *,
    temperature: float = 1.0,
    threshold: float = 0.5,
) -> dict[str, Any]:
    raw = softmax(logits)
    calibrated = softmax(np.asarray(logits, dtype=np.float64) / temperature)
    predicted = raw.argmax(axis=1)
    matrix = confusion_matrix(labels, predicted, len(classes))
    rows = per_class(matrix, classes)
    return {
        "samples": len(labels),
        "accuracy": float((predicted == labels).mean()),
        "macro_f1": float(np.mean([row["f1"] for row in rows])),
        "nll": nll(calibrated, labels),
        "ece_before_calibration": expected_calibration_error(raw, labels),
        "ece": expected_calibration_error(calibrated, labels),
        "temperature": temperature,
        "selective": selective(calibrated, labels, threshold),
        "per_class": rows,
        "confusion_matrix": matrix.tolist(),
    }
