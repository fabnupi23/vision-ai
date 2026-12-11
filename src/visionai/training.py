"""Training pipeline: one split, three model families, the same evaluation for all.

For every model the run is:

1. load the split from the manifest and prepare the images with the bundle's
   :class:`~visionai.preprocess.Preprocessing` (cached per input size);
2. fit - a logistic regression on OpenCV features, or a PyTorch network with early stopping
   on validation macro F1;
3. for networks, export to ONNX and verify that ONNX Runtime reproduces the PyTorch logits;
4. compute validation and test logits *with the serving classifier* (ONNX Runtime or the NumPy
   baseline), so the reported numbers are those of the model that is deployed;
5. fit the temperature and the low-confidence threshold on validation, evaluate on test;
6. measure single-image latency through the full :class:`~visionai.inference.Predictor`;
7. write the signed bundle and the run report.
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import logging
import os
import time
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from visionai.bundle import BundleSpec, save_bundle
from visionai.data import eurosat
from visionai.data.dataset import SPLITS, Manifest, Record, Split, labels_of, load_split
from visionai.evaluation import choose_threshold, evaluate, fit_temperature, softmax
from visionai.features import batch_features
from visionai.inference import Classifier, LinearClassifier, LinearModel, OnnxClassifier, Predictor
from visionai.preprocess import Preprocessing

logger = logging.getLogger("visionai.training")

ModelKind = Literal["baseline", "cnn", "mobilenet"]
ImageArray = NDArray[np.uint8]


@dataclass(frozen=True)
class TrainConfig:
    model: ModelKind
    input_size: int = 64
    epochs: int = 30
    batch_size: int = 128
    learning_rate: float = 2e-3
    weight_decay: float = 1e-4
    patience: int = 5
    seed: int = 42
    pretrained: bool = True
    threads: int = field(default_factory=lambda: max(1, (os.cpu_count() or 2) // 2))
    target_precision: float = 0.99  # accuracy required above the low-confidence threshold
    max_train: int | None = None  # cap for quick experiments; None = whole split


PRESETS: dict[ModelKind, TrainConfig] = {
    "baseline": TrainConfig(model="baseline"),
    "cnn": TrainConfig(model="cnn", epochs=20, learning_rate=2e-3),
    "mobilenet": TrainConfig(model="mobilenet", epochs=15, learning_rate=1e-3, patience=4),
}


@dataclass
class RunResult:
    name: str
    bundle: Path
    report: dict[str, Any]


@dataclass
class SplitData:
    train: ImageArray
    val: ImageArray
    test: ImageArray
    y_train: NDArray[np.int64]
    y_val: NDArray[np.int64]
    y_test: NDArray[np.int64]
    test_records: list[Record]


# --------------------------------------------------------------------------- data
def _cached_split(
    archive: Path, manifest: Manifest, split: Split, preprocessing: Preprocessing, cache: Path
) -> ImageArray:
    records = manifest.split(split)
    key = hashlib.sha256(
        "|".join(
            [manifest.archive_sha256, str(preprocessing.input_size), split]
            + [r.sha256 for r in records]
        ).encode()
    ).hexdigest()[:16]
    path = cache / f"{split}-{preprocessing.input_size}-{key}.npy"
    if path.is_file():
        array: ImageArray = np.load(path, allow_pickle=False)
        return array
    array = load_split(archive, records, preprocessing)
    cache.mkdir(parents=True, exist_ok=True)
    np.save(path, array, allow_pickle=False)
    return array


def load_data(
    archive: Path, manifest: Manifest, preprocessing: Preprocessing, cache: Path
) -> SplitData:
    arrays = {s: _cached_split(archive, manifest, s, preprocessing, cache) for s in SPLITS}
    labels = {s: labels_of(manifest.split(s), manifest.classes) for s in SPLITS}
    return SplitData(
        arrays["train"],
        arrays["val"],
        arrays["test"],
        labels["train"],
        labels["val"],
        labels["test"],
        manifest.split("test"),
    )


def _subsample(
    images: ImageArray, labels: NDArray[np.int64], limit: int | None, seed: int
) -> tuple[ImageArray, NDArray[np.int64]]:
    if limit is None or limit >= len(labels):
        return images, labels
    index = np.sort(np.random.default_rng(seed).choice(len(labels), limit, replace=False))
    return images[index], labels[index]


# --------------------------------------------------------------------------- baseline
def fit_baseline(data: SplitData, config: TrainConfig) -> tuple[LinearClassifier, dict[str, Any]]:
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    started = time.perf_counter()
    train, y_train = _subsample(data.train, data.y_train, config.max_train, config.seed)
    X_train = batch_features(list(train))
    X_val = batch_features(list(data.val))
    scaler = StandardScaler().fit(X_train)
    scale = np.where(scaler.scale_ > 0, scaler.scale_, 1.0)
    best: tuple[float, float, Any] | None = None
    history = []
    for alpha in (10.0, 1.0, 0.1):  # L2 strength (alpha = 1/C), picked on validation macro F1
        model = LogisticRegression(alpha=alpha, max_iter=3000, random_state=config.seed)
        model.fit(scaler.transform(X_train), y_train)
        predicted = model.predict(scaler.transform(X_val))
        f1 = _macro_f1(data.y_val, predicted, len(np.unique(data.y_train)))
        history.append({"alpha": alpha, "val_macro_f1": f1})
        if best is None or f1 > best[0]:
            best = (f1, alpha, model)
    assert best is not None
    _, chosen_alpha, model = best
    linear = LinearModel(
        mean=scaler.mean_.astype(np.float32),
        scale=scale.astype(np.float32),
        coef=model.coef_.astype(np.float32),
        intercept=model.intercept_.astype(np.float32),
    )
    return LinearClassifier(linear), {
        "history": history,
        "alpha": chosen_alpha,
        "train_seconds": time.perf_counter() - started,
        "parameters": linear.coef.size + linear.intercept.size,
    }


def _macro_f1(labels: NDArray[np.int64], predicted: NDArray[np.int64], classes: int) -> float:
    scores = []
    for c in range(classes):
        tp = float(np.sum((predicted == c) & (labels == c)))
        fp = float(np.sum((predicted == c) & (labels != c)))
        fn = float(np.sum((predicted != c) & (labels == c)))
        scores.append(2 * tp / (2 * tp + fp + fn) if tp else 0.0)
    return float(np.mean(scores))


# --------------------------------------------------------------------------- networks
def _augment(batch: ImageArray, rng: np.random.Generator) -> ImageArray:
    """Random element of the dihedral group (flips and 90-degree rotations): satellite
    images have no canonical "up", so these are label-preserving."""
    out = batch.copy()
    for index in range(len(out)):
        image = out[index]
        if rng.random() < 0.5:
            image = image[:, ::-1]
        out[index] = np.rot90(image, int(rng.integers(0, 4)))
    return out


def fit_network(
    data: SplitData, config: TrainConfig, preprocessing: Preprocessing, classes: int, work: Path
) -> tuple[Path, dict[str, Any]]:
    import torch
    from torch import nn

    from visionai.models.networks import SmallCNN, count_parameters, mobilenet_v3_small

    torch.manual_seed(config.seed)
    torch.set_num_threads(config.threads)
    rng = np.random.default_rng(config.seed)
    model: nn.Module = (
        SmallCNN(classes)
        if config.model == "cnn"
        else mobilenet_v3_small(classes, pretrained=config.pretrained)
    )
    train, y_train = _subsample(data.train, data.y_train, config.max_train, config.seed)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )
    steps = max(1, -(-len(y_train) // config.batch_size)) * config.epochs
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=config.learning_rate, total_steps=steps, pct_start=0.15
    )
    loss_fn = nn.CrossEntropyLoss()
    val_tensor = torch.from_numpy(preprocessing.normalize(data.val))

    def val_logits() -> NDArray[np.float32]:
        model.eval()
        with torch.no_grad():
            chunks = [model(val_tensor[i : i + 512]) for i in range(0, len(val_tensor), 512)]
        return torch.cat(chunks).numpy()

    best_f1, best_state, stale = -1.0, None, 0
    history: list[dict[str, float]] = []
    started = time.perf_counter()
    for epoch in range(1, config.epochs + 1):
        model.train()
        order = rng.permutation(len(y_train))
        total, seen = 0.0, 0
        epoch_start = time.perf_counter()
        for start in range(0, len(order), config.batch_size):
            index = order[start : start + config.batch_size]
            if len(index) < 2:  # BatchNorm needs more than one sample
                continue
            inputs = torch.from_numpy(preprocessing.normalize(_augment(train[index], rng)))
            targets = torch.from_numpy(y_train[index])
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(inputs), targets)
            loss.backward()
            optimizer.step()
            scheduler.step()
            total += float(loss.item()) * len(index)
            seen += len(index)
        logits = val_logits()
        f1 = _macro_f1(data.y_val, logits.argmax(axis=1), classes)
        accuracy = float((logits.argmax(axis=1) == data.y_val).mean())
        history.append(
            {
                "epoch": epoch,
                "train_loss": total / max(seen, 1),
                "val_accuracy": accuracy,
                "val_macro_f1": f1,
                "seconds": time.perf_counter() - epoch_start,
            }
        )
        logger.info("epoch", extra=history[-1] | {"model": config.model})
        if f1 > best_f1:
            best_f1, stale = f1, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
            if stale >= config.patience:
                break
    assert best_state is not None
    model.load_state_dict(best_state)
    model.eval()

    onnx_path = work / "model.onnx"
    export_onnx(model, preprocessing.input_size, onnx_path)
    with torch.no_grad():
        reference = model(torch.from_numpy(preprocessing.normalize(data.test[:256]))).numpy()
    info = {
        "history": history,
        "epochs_run": len(history),
        "best_val_macro_f1": best_f1,
        "train_seconds": time.perf_counter() - started,
        "parameters": count_parameters(model),
        "reference_logits": reference,
    }
    return onnx_path, info


def export_onnx(model: Any, input_size: int, path: Path) -> None:
    import torch

    example = torch.zeros(2, 3, input_size, input_size)
    batch = torch.export.Dim("batch", min=1, max=1024)
    # The exporter prints progress with emoji; on a cp1252 Windows console that raises
    # UnicodeEncodeError, so its output is captured.
    with contextlib.redirect_stdout(io.StringIO()):
        torch.onnx.export(
            model,
            (example,),
            str(path),
            input_names=["image"],
            output_names=["logits"],
            dynamic_shapes={"x": {0: batch}},
            dynamo=True,
            external_data=False,
            verbose=False,
        )


# --------------------------------------------------------------------------- run
def _latency(predictor: Predictor, images: ImageArray, samples: int = 200) -> dict[str, float]:
    timings = []
    for image in images[:samples]:
        start = time.perf_counter()
        predictor.predict([image])
        timings.append((time.perf_counter() - start) * 1000)
    batch = images[:64]
    start = time.perf_counter()
    predictor.predict(list(batch))
    batch_ms = (time.perf_counter() - start) * 1000
    return {
        "single_p50_ms": float(np.percentile(timings, 50)),
        "single_p95_ms": float(np.percentile(timings, 95)),
        "batch64_images_per_second": len(batch) / (batch_ms / 1000),
    }


def _logits(classifier: Classifier, images: ImageArray, chunk: int = 512) -> NDArray[np.float32]:
    parts = [classifier.logits(list(images[i : i + chunk])) for i in range(0, len(images), chunk)]
    return np.concatenate(parts).astype(np.float32)


def train_model(
    config: TrainConfig,
    *,
    archive: Path,
    manifest: Manifest,
    models_dir: Path,
    runs_dir: Path,
    cache_dir: Path,
    name: str | None = None,
    signing_key: str | None = None,
    dataset_label: str = "EuroSAT RGB",
) -> RunResult:
    name = name or f"{dataset_label.split()[0].lower()}-{config.model}"
    preprocessing = Preprocessing(input_size=config.input_size)
    data = load_data(archive, manifest, preprocessing, cache_dir)
    run_dir = runs_dir / name
    run_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()

    parity: dict[str, Any] | None = None
    classifier: Classifier
    if config.model == "baseline":
        baseline, info = fit_baseline(data, config)
        classifier = baseline
        kind: Literal["onnx", "linear"] = "linear"

        def write(path: Path) -> None:
            baseline.model.save(path)
    else:
        onnx_path, info = fit_network(data, config, preprocessing, len(manifest.classes), run_dir)
        classifier = OnnxClassifier(onnx_path, preprocessing, threads=config.threads)
        kind = "onnx"
        reference = info.pop("reference_logits")
        served = _logits(classifier, data.test[: len(reference)])
        parity = {
            "images": len(reference),
            "max_abs_logit_diff": float(np.abs(served - reference).max()),
            "same_predictions": bool((served.argmax(1) == reference.argmax(1)).all()),
        }

        def write(path: Path) -> None:
            path.write_bytes(onnx_path.read_bytes())

    val_logits = _logits(classifier, data.val)
    test_logits = _logits(classifier, data.test)
    temperature = fit_temperature(val_logits, data.y_val)
    threshold = choose_threshold(
        softmax(val_logits / temperature), data.y_val, config.target_precision
    )
    test_metrics = evaluate(
        test_logits, data.y_test, manifest.classes, temperature=temperature, threshold=threshold
    )
    val_metrics = evaluate(
        val_logits, data.y_val, manifest.classes, temperature=temperature, threshold=threshold
    )
    predictor = Predictor(
        classifier,
        preprocessing,
        manifest.classes,
        temperature=temperature,
        confidence_threshold=threshold,
    )
    latency = _latency(predictor, data.test)

    calibrated = softmax(test_logits / temperature)
    wrong = np.nonzero(calibrated.argmax(1) != data.y_test)[0]
    worst = wrong[np.argsort(-calibrated[wrong].max(1))][:24]
    errors = [
        {
            "member": data.test_records[i].member,
            "label": manifest.classes[int(data.y_test[i])],
            "predicted": manifest.classes[int(calibrated[i].argmax())],
            "confidence": float(calibrated[i].max()),
        }
        for i in worst
    ]

    summary = {
        "accuracy": test_metrics["accuracy"],
        "macro_f1": test_metrics["macro_f1"],
        "ece": test_metrics["ece"],
        "ece_before_calibration": test_metrics["ece_before_calibration"],
        "selective": test_metrics["selective"],
        "latency": latency,
        "per_class": test_metrics["per_class"],
        "confusion_matrix": test_metrics["confusion_matrix"],
    }
    effective = config if config.model != "baseline" else replace(config, epochs=0)
    metadata = {
        "dataset": {
            "name": dataset_label,
            "archive_sha256": manifest.archive_sha256,
            "split_seed": manifest.seed,
            "train": len(data.y_train),
            "val": len(data.y_val),
            "test": len(data.y_test),
            "license": eurosat.LICENSE if dataset_label.startswith("EuroSAT") else "synthetic",
        },
        "model": config.model,
        "parameters": info.get("parameters"),
        "evaluation": summary,
        "onnx_parity": parity,
    }
    bundle = save_bundle(
        BundleSpec(
            name=name,
            kind=kind,
            classes=manifest.classes,
            preprocessing=preprocessing,
            temperature=temperature,
            confidence_threshold=threshold,
            metadata=metadata,
        ),
        write,
        models_dir,
        signing_key=signing_key,
    )
    (run_dir / "model.onnx").unlink(missing_ok=True)
    report = {
        "name": name,
        "config": asdict(effective),
        "training": info,
        "onnx_parity": parity,
        "temperature": temperature,
        "confidence_threshold": threshold,
        "validation": val_metrics,
        "test": test_metrics,
        "latency": latency,
        "worst_errors": errors,
        "seconds": time.perf_counter() - started,
        "dataset": metadata["dataset"],
    }
    (run_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    logger.info(
        "run_complete",
        extra={"run": name, "accuracy": summary["accuracy"], "macro_f1": summary["macro_f1"]},
    )
    return RunResult(name, bundle, report)
