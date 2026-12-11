from __future__ import annotations

import numpy as np
import pytest

from visionai.evaluation import (
    choose_threshold,
    confusion_matrix,
    evaluate,
    expected_calibration_error,
    fit_temperature,
    nll,
    per_class,
    selective,
    softmax,
)


def test_confusion_and_per_class_metrics():
    labels = np.array([0, 0, 1, 1, 2, 2])
    predicted = np.array([0, 1, 1, 1, 2, 0])
    matrix = confusion_matrix(labels, predicted, 3)
    assert matrix.tolist() == [[1, 1, 0], [0, 2, 0], [1, 0, 1]]
    rows = per_class(matrix, ["a", "b", "c"])
    assert rows[1]["precision"] == pytest.approx(2 / 3)
    assert rows[1]["recall"] == 1.0
    assert rows[2]["f1"] == pytest.approx(2 / 3)
    empty = per_class(np.zeros((2, 2), dtype=np.int64), ["x", "y"])
    assert empty[0] == {"class": "x", "precision": 0.0, "recall": 0.0, "f1": 0.0, "support": 0}


def test_ece_is_zero_for_a_perfectly_calibrated_model():
    probabilities = np.array([[1.0, 0.0], [0.0, 1.0]])
    assert expected_calibration_error(probabilities, np.array([0, 1])) == pytest.approx(0.0)
    # Always 90 % sure, right half the time: ECE 0.4.
    overconfident = np.tile([0.9, 0.1], (10, 1))
    labels = np.array([0, 1] * 5)
    assert expected_calibration_error(overconfident, labels) == pytest.approx(0.4)


def test_temperature_scaling_recovers_the_true_temperature():
    rng = np.random.default_rng(0)
    true_logits = rng.normal(0, 2, (4000, 5))
    labels = np.array([rng.choice(5, p=p) for p in softmax(true_logits)])
    # The model is overconfident by a factor of 3; the fitted T should undo it.
    fitted = fit_temperature(true_logits * 3, labels)
    assert fitted == pytest.approx(3.0, rel=0.1)
    calibrated = softmax(true_logits * 3 / fitted)
    assert nll(calibrated, labels) < nll(softmax(true_logits * 3), labels)


def test_threshold_reaches_target_precision_or_falls_back():
    probabilities = np.array([[0.95, 0.05], [0.9, 0.1], [0.6, 0.4], [0.55, 0.45]])
    labels = np.array([0, 0, 1, 0])  # the 0.6 prediction is wrong
    threshold = choose_threshold(probabilities, labels, target_precision=0.99)
    assert threshold == pytest.approx(0.61)
    assert choose_threshold(probabilities, np.array([1, 1, 1, 1]), 0.99) == 0.99
    report = selective(probabilities, labels, threshold)
    assert report["coverage"] == 0.5
    assert report["accuracy_on_accepted"] == 1.0
    assert report["accuracy_on_flagged"] == 0.5
    nothing = selective(probabilities, labels, 1.0)
    assert nothing["coverage"] == 0.0
    assert nothing["accuracy_on_accepted"] == 0.0


def test_evaluate_summarises_everything():
    logits = np.array([[3.0, 0.0], [0.0, 3.0], [2.0, 0.0], [0.0, 1.0]])
    labels = np.array([0, 1, 1, 1])
    report = evaluate(logits, labels, ["a", "b"], temperature=2.0, threshold=0.6)
    assert report["accuracy"] == 0.75
    assert report["samples"] == 4
    assert report["temperature"] == 2.0
    assert report["confusion_matrix"] == [[1, 0], [1, 2]]
    assert report["ece"] != report["ece_before_calibration"]
    assert 0 <= report["macro_f1"] <= 1
