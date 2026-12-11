from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from tests.conftest import SIGNING_KEY
from visionai.bundle import (
    BundleError,
    BundleSpec,
    list_bundles,
    load_bundle,
    read_manifest,
    save_bundle,
    validate_name,
    verify_bundle,
)
from visionai.inference import LinearModel, Predictor, softmax
from visionai.preprocess import Preprocessing

CLASSES = ["dark", "bright"]


class BrightCornerClassifier:
    """Scores 'bright' by the mean brightness of the top-left quarter only."""

    def logits(self, prepared):
        scores = []
        for image in prepared:
            corner = image[: image.shape[0] // 2, : image.shape[1] // 2].mean() / 255.0
            scores.append([0.0, 8 * (corner - 0.5)])
        return np.asarray(scores, dtype=np.float32)


def predictor(threshold: float = 0.5, temperature: float = 1.0) -> Predictor:
    return Predictor(
        BrightCornerClassifier(),
        Preprocessing(input_size=32),
        CLASSES,
        temperature=temperature,
        confidence_threshold=threshold,
    )


def bright_corner_image() -> np.ndarray:
    image = np.full((64, 64, 3), 30, np.uint8)
    image[:32, :32] = 250
    return image


def linear_model(features: int = 150, classes: int = 2, seed: int = 0) -> LinearModel:
    rng = np.random.default_rng(seed)
    return LinearModel(
        mean=rng.normal(size=features).astype(np.float32),
        scale=np.ones(features, np.float32),
        coef=rng.normal(size=(classes, features)).astype(np.float32),
        intercept=np.zeros(classes, np.float32),
    )


# ------------------------------------------------------------------------ predictor
def test_softmax_is_stable_and_normalised():
    probabilities = softmax(np.array([[1000.0, 1000.0, -1000.0]], dtype=np.float32))
    np.testing.assert_allclose(probabilities, [[0.5, 0.5, 0.0]], atol=1e-6)


def test_predict_returns_ranked_top_k_and_flags_low_confidence():
    result = predictor().predict([bright_corner_image()], top_k=5)[0]
    assert result.label == "bright"
    assert [s.label for s in result.top] == ["bright", "dark"]  # top_k is capped
    assert result.confidence == pytest.approx(result.top[0].probability)
    assert not result.low_confidence
    uncertain = predictor(threshold=0.999).predict([bright_corner_image()])[0]
    assert uncertain.low_confidence


def test_temperature_softens_probabilities_without_changing_the_label():
    sharp = predictor(temperature=1.0).predict([bright_corner_image()])[0]
    soft = predictor(temperature=5.0).predict([bright_corner_image()])[0]
    assert soft.label == sharp.label
    assert soft.confidence < sharp.confidence
    with pytest.raises(ValueError, match="temperature"):
        predictor(temperature=0.0)


def test_occlusion_points_at_the_evidence():
    result = predictor().occlusion(bright_corner_image(), grid=4)
    assert result.label == "bright"
    assert result.grid.shape == (4, 4)
    top_left = result.grid[:2, :2].mean()
    elsewhere = result.grid[2:, 2:].mean()
    assert top_left > 0.02
    assert elsewhere == pytest.approx(0.0, abs=1e-6)
    assert result.overlay.shape == (256, 256, 3)  # 32 px enlarged 8x


def test_predictor_rejects_a_model_with_the_wrong_output_shape():
    class Broken:
        def logits(self, prepared):
            return np.zeros((len(prepared), 3), np.float32)

    broken = Predictor(Broken(), Preprocessing(input_size=32), CLASSES)
    with pytest.raises(ValueError, match="shape"):
        broken.predict([bright_corner_image()])


def test_linear_model_round_trip_and_shape_checks(tmp_path: Path):
    model = linear_model()
    model.save(tmp_path / "linear.npz")
    loaded = LinearModel.load(tmp_path / "linear.npz")
    np.testing.assert_array_equal(loaded.coef, model.coef)
    with pytest.raises(ValueError, match="inconsistent"):
        LinearModel(model.mean, model.scale, model.coef[:, :10], model.intercept)


# ------------------------------------------------------------------------ bundles
def save_linear(models_dir: Path, name: str = "lin", key: str | None = SIGNING_KEY) -> Path:
    spec = BundleSpec(
        name=name,
        kind="linear",
        classes=CLASSES,
        preprocessing=Preprocessing(input_size=64),
        temperature=1.5,
        confidence_threshold=0.7,
        metadata={"note": "test"},
    )
    return save_bundle(spec, linear_model().save, models_dir, signing_key=key)


def test_signed_bundle_round_trip(tmp_path: Path):
    directory = save_linear(tmp_path)
    loaded, manifest = load_bundle(directory, signing_key=SIGNING_KEY)
    assert manifest["classes"] == CLASSES
    assert manifest["temperature"] == 1.5
    assert "signature" in manifest
    assert loaded.confidence_threshold == 0.7
    assert loaded.predict([bright_corner_image()])[0].label in CLASSES
    assert list_bundles(tmp_path) == [directory]
    assert list_bundles(tmp_path / "missing") == []


def test_saving_replaces_an_existing_bundle_atomically(tmp_path: Path):
    save_linear(tmp_path)
    save_linear(tmp_path)
    assert [p.name for p in tmp_path.iterdir()] == ["lin"]


def test_failed_save_leaves_no_staging_directory(tmp_path: Path):
    def explode(path: Path) -> None:
        raise OSError("disk full")

    spec = BundleSpec("x", "linear", CLASSES, Preprocessing())
    with pytest.raises(OSError, match="disk full"):
        save_bundle(spec, explode, tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_tampered_model_file_is_refused(tmp_path: Path):
    directory = save_linear(tmp_path)
    with (directory / "linear.npz").open("ab") as handle:
        handle.write(b"x")
    with pytest.raises(BundleError, match="checksum mismatch"):
        load_bundle(directory)


def test_unsigned_or_resigned_manifest_is_refused_when_a_key_is_set(tmp_path: Path):
    unsigned = save_linear(tmp_path, "unsigned", key=None)
    with pytest.raises(BundleError, match="unsigned or its signature is invalid"):
        load_bundle(unsigned, signing_key=SIGNING_KEY)
    # Unsigned bundles load when no key is configured (development).
    load_bundle(unsigned)
    signed = save_linear(tmp_path, "signed")
    manifest = json.loads((signed / "manifest.json").read_text())
    manifest["confidence_threshold"] = 0.0  # an edit the attacker hopes goes unnoticed
    (signed / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(BundleError, match="signature is invalid"):
        load_bundle(signed, signing_key=SIGNING_KEY)
    with pytest.raises(BundleError, match="signature is invalid"):
        load_bundle(signed, signing_key="another-signing-key-0123456789abcdef")


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"kind": "pickle"}, "unknown model kind"),
        ({"files": {"linear.npz": "0", "extra.bin": "0"}}, "must list exactly"),
        ({"format_version": 2}, "unsupported bundle format"),
    ],
)
def test_malformed_manifests_are_refused(tmp_path: Path, change, message):
    directory = save_linear(tmp_path, key=None)
    manifest = json.loads((directory / "manifest.json").read_text())
    manifest.update(change)
    (directory / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(BundleError, match=message):
        verify_bundle(directory)


def test_missing_files_and_invalid_json_are_refused(tmp_path: Path):
    directory = save_linear(tmp_path, key=None)
    (directory / "linear.npz").unlink()
    with pytest.raises(BundleError, match="is missing"):
        verify_bundle(directory)
    (directory / "manifest.json").write_text("{not json")
    with pytest.raises(BundleError, match="invalid manifest"):
        read_manifest(directory)
    with pytest.raises(BundleError, match="no manifest"):
        read_manifest(tmp_path / "nowhere")


def test_model_that_does_not_match_its_manifest_is_refused(tmp_path: Path):
    spec = BundleSpec("bad", "linear", CLASSES, Preprocessing())
    # 3 output classes for a manifest declaring 2.
    directory = save_bundle(spec, linear_model(classes=3).save, tmp_path)
    with pytest.raises(BundleError, match="could not be loaded"):
        load_bundle(directory)
    garbage = save_bundle(
        BundleSpec("garbage", "onnx", CLASSES, Preprocessing()),
        lambda path: path.write_bytes(b"not an onnx graph"),
        tmp_path,
    )
    with pytest.raises(BundleError, match="could not be loaded"):
        load_bundle(garbage)


def test_names_and_classes_are_validated(tmp_path: Path):
    for bad in ("", "Upper", "../escape", "a" * 65, "-leading"):
        with pytest.raises(BundleError):
            validate_name(bad)
    with pytest.raises(BundleError, match="two distinct"):
        save_bundle(BundleSpec("x", "linear", ["a", "a"], Preprocessing()), print, tmp_path)
