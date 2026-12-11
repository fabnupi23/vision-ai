from __future__ import annotations

import shutil
from dataclasses import dataclass
from pathlib import Path

import pytest

from visionai.config import Settings
from visionai.data.dataset import Manifest, build_manifest
from visionai.data.synthetic import write_archive
from visionai.training import RunResult, TrainConfig, train_model

API_KEY = "test-api-key-0123456789abcdef"
SIGNING_KEY = "test-signing-key-0123456789abcdef0123"


def make_settings(root: Path, **overrides: object) -> Settings:
    values: dict[str, object] = {
        "environment": "test",
        "data_dir": root / "data",
        "models_dir": root / "models",
        "runs_dir": root / "runs",
        "log_json": False,
        "log_level": "WARNING",
    }
    values.update(overrides)
    return Settings(_env_file=None, **values)  # type: ignore[call-arg]


@dataclass
class Trained:
    root: Path
    archive: Path
    manifest: Manifest
    models_dir: Path
    runs_dir: Path
    results: dict[str, RunResult]


@pytest.fixture(scope="session")
def trained(tmp_path_factory: pytest.TempPathFactory) -> Trained:
    """Synthetic archive, manifest and one signed bundle per model family (trained once)."""
    root = tmp_path_factory.mktemp("trained")
    archive = write_archive(root / "data" / "raw" / "synthetic.zip", per_class=40, seed=0)
    manifest = build_manifest(archive, seed=7)
    configs = {
        "baseline": TrainConfig(model="baseline", threads=2),
        "cnn": TrainConfig(
            model="cnn", epochs=6, batch_size=16, learning_rate=3e-3, patience=6, threads=2
        ),
        "mobilenet": TrainConfig(
            model="mobilenet", epochs=1, batch_size=32, pretrained=False, threads=2
        ),
    }
    results = {
        kind: train_model(
            config,
            archive=archive,
            manifest=manifest,
            models_dir=root / "models",
            runs_dir=root / "runs",
            cache_dir=root / "data" / "processed" / "cache",
            name=f"synthetic-{kind}",
            signing_key=SIGNING_KEY,
            dataset_label="Synthetic",
        )
        for kind, config in configs.items()
    }
    return Trained(root, archive, manifest, root / "models", root / "runs", results)


@pytest.fixture
def models_copy(trained: Trained, tmp_path: Path) -> Path:
    """A private copy of the trained bundles that a test may tamper with."""
    target = tmp_path / "models"
    shutil.copytree(trained.models_dir, target)
    return target
