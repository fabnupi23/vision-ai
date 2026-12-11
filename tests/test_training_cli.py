from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

from tests.conftest import SIGNING_KEY, Trained, make_settings
from visionai import cli
from visionai.bundle import load_bundle
from visionai.config import Settings
from visionai.data import eurosat
from visionai.data.synthetic import write_archive
from visionai.images import encode_png
from visionai.reporting import collect, markdown, write_leaderboard
from visionai.training import PRESETS, _augment, _subsample, export_onnx


# ------------------------------------------------------------------------ training
def test_every_family_produces_a_signed_servable_bundle(trained: Trained):
    for kind, result in trained.results.items():
        predictor, manifest = load_bundle(result.bundle, signing_key=SIGNING_KEY)
        assert manifest["kind"] == ("linear" if kind == "baseline" else "onnx")
        assert manifest["classes"] == trained.manifest.classes
        evaluation = manifest["metadata"]["evaluation"]
        assert set(evaluation) >= {"accuracy", "macro_f1", "ece", "latency", "confusion_matrix"}
        assert manifest["metadata"]["dataset"]["license"] == "synthetic"
        assert predictor.temperature == pytest.approx(result.report["temperature"])


def test_models_learn_the_synthetic_classes(trained: Trained):
    # Four colour/texture classes: the baseline and the small CNN must separate them.
    assert trained.results["baseline"].report["test"]["accuracy"] >= 0.9
    assert trained.results["cnn"].report["test"]["accuracy"] >= 0.75


def test_onnx_export_matches_pytorch(trained: Trained):
    for kind in ("cnn", "mobilenet"):
        parity = trained.results[kind].report["onnx_parity"]
        assert parity["same_predictions"]
        assert parity["max_abs_logit_diff"] < 1e-3
    assert trained.results["baseline"].report["onnx_parity"] is None


def test_run_report_is_complete_and_the_test_split_is_untouched(trained: Trained):
    report = json.loads((trained.runs_dir / "synthetic-cnn" / "report.json").read_text())
    assert report["training"]["epochs_run"] >= 1
    assert len(report["training"]["history"]) == report["training"]["epochs_run"]
    assert report["dataset"]["test"] == len(trained.manifest.split("test"))
    assert 0 <= report["confidence_threshold"] <= 0.99
    assert report["latency"]["single_p50_ms"] > 0
    assert not (trained.runs_dir / "synthetic-cnn" / "model.onnx").exists()
    for error in report["worst_errors"]:
        assert error["label"] != error["predicted"]


def test_preprocessed_splits_are_cached(trained: Trained):
    cache = trained.root / "data" / "processed" / "cache"
    assert sorted(p.name.split("-")[0] for p in cache.glob("*.npy")) == ["test", "train", "val"]


def test_augmentation_only_flips_and_rotates():
    rng = np.random.default_rng(0)
    batch = np.random.default_rng(1).integers(0, 255, (8, 16, 16, 3), dtype=np.uint8)
    augmented = _augment(batch, rng)
    for original, changed in zip(batch, augmented, strict=True):
        variants = [np.rot90(v, k) for v in (original, original[:, ::-1]) for k in range(4)]
        assert any(np.array_equal(changed, v) for v in variants)


def test_subsample_caps_the_training_set():
    images = np.zeros((10, 4, 4, 3), np.uint8)
    labels = np.arange(10)
    small, small_labels = _subsample(images, labels, 4, seed=0)
    assert len(small) == len(small_labels) == 4
    same, _ = _subsample(images, labels, None, seed=0)
    assert same is images


def test_export_handles_any_batch_size(tmp_path: Path):
    import onnxruntime as ort
    import torch

    from visionai.models.networks import SmallCNN, count_parameters

    model = SmallCNN(3).eval()
    assert count_parameters(model) > 100_000
    export_onnx(model, 32, tmp_path / "m.onnx")
    session = ort.InferenceSession(str(tmp_path / "m.onnx"), providers=["CPUExecutionProvider"])
    for batch in (1, 7):
        x = np.random.default_rng(batch).normal(size=(batch, 3, 32, 32)).astype(np.float32)
        with torch.no_grad():
            expected = model(torch.from_numpy(x)).numpy()
        (actual,) = session.run(None, {"image": x})
        np.testing.assert_allclose(actual, expected, atol=1e-4)


def test_leaderboard(trained: Trained, tmp_path: Path):
    rows = collect(trained.runs_dir)
    scores = [r["macro_f1"] for r in rows]
    assert scores == sorted(scores, reverse=True)
    table = markdown(rows)
    assert sum(line.startswith("| synthetic-") for line in table.splitlines()) == len(rows)
    assert "synthetic-baseline" in table
    json_path, md_path = write_leaderboard(trained.runs_dir, tmp_path / "results")
    assert len(json.loads(json_path.read_text())) == 3
    assert md_path.read_text(encoding="utf-8") == table


def test_leaderboard_marks_fallback_thresholds():
    row = {
        "name": "m",
        "parameters": None,
        "accuracy": 0.8,
        "macro_f1": 0.8,
        "ece_before_calibration": 0.02,
        "ece": 0.03,
        "coverage": 0.15,
        "confidence_threshold": 0.99,
        "accuracy_on_accepted": 0.98,
        "latency_p50_ms": 0.2,
        "latency_p95_ms": 0.4,
        "train_seconds": None,
        "threshold_target_reached": False,
    }
    table = markdown([row])
    assert "0.150 @ 0.99 *" in table
    assert "0.99 fallback" in table
    assert "| m | - |" in table
    reached = markdown([row | {"threshold_target_reached": True}])
    assert "fallback" not in reached


# ------------------------------------------------------------------------ CLI
def test_cli_end_to_end_on_the_synthetic_archive(tmp_path: Path, capsys):
    settings = make_settings(tmp_path, model_signing_key=SIGNING_KEY)
    archive = settings.data_dir / "raw" / "synthetic.zip"
    assert cli.main(["synth", "--per-class", "10"], settings) == 0
    assert archive.is_file()
    assert cli.main(["prepare", "--archive", str(archive)], settings) == 0
    assert (settings.data_dir / "processed" / "synthetic.manifest.json").is_file()
    assert (
        cli.main(["train", "baseline", "--archive", str(archive), "--max-train", "20"], settings)
        == 0
    )
    capsys.readouterr()

    assert cli.main(["models"], settings) == 0
    assert "synthetic-baseline: linear, 4 classes" in capsys.readouterr().out

    image = tmp_path / "water.png"
    image.write_bytes(encode_png(np.full((64, 64, 3), (30, 60, 110), np.uint8)))
    assert cli.main(["predict", str(image), "--top-k", "2"], settings) == 0
    out = capsys.readouterr().out
    assert out.startswith("synthetic-baseline: ")
    assert out.count("\n") == 3

    assert cli.main(["predict", str(image), "--model", "nope"], settings) == 1
    assert cli.main(["report", "--out-dir", str(tmp_path / "results")], settings) == 0
    assert (tmp_path / "results" / "leaderboard.md").is_file()

    # A tampered bundle is reported and makes `models` fail.
    (settings.models_dir / "synthetic-baseline" / "linear.npz").write_bytes(b"x")
    capsys.readouterr()
    assert cli.main(["models"], settings) == 1
    assert "REJECTED" in capsys.readouterr().out


def test_cli_train_applies_overrides(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    settings = make_settings(tmp_path)
    archive = write_archive(settings.data_dir / "raw" / "synthetic.zip", per_class=8)
    cli.main(["prepare", "--archive", str(archive)], settings)
    seen = {}

    def fake_train(config, **kwargs):
        seen["config"] = config
        seen["label"] = kwargs["dataset_label"]
        raise SystemExit(0)

    monkeypatch.setattr("visionai.training.train_model", fake_train)
    with pytest.raises(SystemExit):
        cli.main(
            [
                "train",
                "mobilenet",
                "--archive",
                str(archive),
                "--epochs",
                "2",
                "--input-size",
                "96",
                "--threads",
                "1",
                "--no-pretrained",
                "--learning-rate",
                "0.01",
                "--batch-size",
                "8",
                "--seed",
                "3",
            ],
            settings,
        )
    expected = replace(
        PRESETS["mobilenet"],
        epochs=2,
        input_size=96,
        threads=1,
        pretrained=False,
        learning_rate=0.01,
        batch_size=8,
        seed=3,
    )
    assert seen == {"config": expected, "label": "Synthetic"}


def test_cli_predict_without_models(tmp_path: Path, capsys):
    settings = make_settings(tmp_path)
    assert cli.main(["predict", str(tmp_path / "x.png")], settings) == 1
    assert "No model bundles" in capsys.readouterr().err


def test_cli_download_uses_the_pinned_archive(tmp_path: Path, monkeypatch, capsys):
    settings = make_settings(tmp_path)
    calls = []
    monkeypatch.setattr(eurosat, "download", lambda data_dir: calls.append(data_dir) or data_dir)
    assert cli.main(["download"], settings) == 0
    assert calls == [settings.data_dir]
    assert "verified" in capsys.readouterr().out


# ------------------------------------------------------------------------ settings
def test_settings_validation(monkeypatch: pytest.MonkeyPatch):
    keys = make_settings(Path("."), api_keys="a" * 24 + ", " + "b" * 30).api_keys
    assert [k.get_secret_value() for k in keys] == ["a" * 24, "b" * 30]
    with pytest.raises(ValidationError, match="at least 24"):
        make_settings(Path("."), api_keys="short")
    with pytest.raises(ValidationError, match="at least 32"):
        make_settings(Path("."), model_signing_key="short")
    with pytest.raises(ValidationError, match="VISIONAI_API_KEYS is required"):
        make_settings(Path("."), environment="production")
    with pytest.raises(ValidationError, match="SIGNING_KEY is required"):
        make_settings(Path("."), environment="production", api_keys="a" * 24)
    production = make_settings(
        Path("."), environment="production", api_keys="a" * 24, model_signing_key=SIGNING_KEY
    )
    assert production.environment == "production"
    monkeypatch.setenv("VISIONAI_MAX_BATCH", "4")
    assert Settings(_env_file=None).max_batch == 4  # type: ignore[call-arg]


def test_ui_command_runs_the_packaged_streamlit_script():
    command = cli.ui_command("127.0.0.1", 9000)
    assert command[1:4] == ["-m", "streamlit", "run"]
    assert Path(command[4]).name == "app.py"
    assert Path(command[4]).is_file()
    assert command[command.index("--server.port") + 1] == "9000"
