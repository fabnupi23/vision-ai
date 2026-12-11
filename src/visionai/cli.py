"""Command line: ``visionai <command>``.

```
visionai download                      fetch and verify EuroSAT RGB
visionai synth                         write the small synthetic archive (tests, CI, Docker)
visionai prepare [--archive A]         hash, group near-duplicates, split -> manifest
visionai train baseline|cnn|mobilenet  train, calibrate, evaluate, export, bundle
visionai report                        leaderboard (JSON + Markdown) from the run reports
visionai models                        list and verify the bundles in the models directory
visionai predict IMAGE [--model M]     classify one image with a local bundle
visionai serve [--host H] [--port P]   run the inference API
visionai ui [--port P]                 run the Streamlit interface (talks to the API)
```
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

from visionai.config import Settings, get_settings
from visionai.logs import configure_logging

SYNTHETIC = "synthetic.zip"


def _default_archive(settings: Settings) -> Path:
    from visionai.data import eurosat

    return eurosat.archive_path(settings.data_dir)


def manifest_path(settings: Settings, archive: Path) -> Path:
    return settings.data_dir / "processed" / f"{archive.stem}.manifest.json"


def _signing_key(settings: Settings) -> str | None:
    return settings.model_signing_key.get_secret_value() if settings.model_signing_key else None


def cmd_download(args: argparse.Namespace, settings: Settings) -> int:
    from visionai.data import eurosat

    path = eurosat.download(settings.data_dir)
    print(f"EuroSAT RGB verified at {path}")
    return 0


def cmd_synth(args: argparse.Namespace, settings: Settings) -> int:
    from visionai.data.synthetic import write_archive

    path = write_archive(
        args.out or settings.data_dir / "raw" / SYNTHETIC, per_class=args.per_class, seed=args.seed
    )
    print(f"Synthetic archive written to {path}")
    return 0


def cmd_prepare(args: argparse.Namespace, settings: Settings) -> int:
    from visionai.data.dataset import build_manifest

    archive = args.archive or _default_archive(settings)
    manifest = build_manifest(archive, seed=args.seed)
    target = manifest_path(settings, archive)
    manifest.save(target)
    report = {k: v for k, v in manifest.report.items() if k != "near_duplicate_examples"}
    print(json.dumps(report, indent=2))
    print(f"Manifest written to {target}")
    return 0


def cmd_train(args: argparse.Namespace, settings: Settings) -> int:
    from visionai.data.dataset import Manifest
    from visionai.training import PRESETS, train_model

    archive = args.archive or _default_archive(settings)
    manifest = Manifest.load(manifest_path(settings, archive))
    config = PRESETS[args.model]
    overrides: dict[str, Any] = {
        key: value
        for key, value in {
            "epochs": args.epochs,
            "input_size": args.input_size,
            "batch_size": args.batch_size,
            "learning_rate": args.learning_rate,
            "threads": args.threads,
            "max_train": args.max_train,
            "seed": args.seed,
        }.items()
        if value is not None
    }
    if args.no_pretrained:
        overrides["pretrained"] = False
    config = replace(config, **overrides)
    synthetic = archive.name == SYNTHETIC
    result = train_model(
        config,
        archive=archive,
        manifest=manifest,
        models_dir=settings.models_dir,
        runs_dir=settings.runs_dir,
        cache_dir=settings.data_dir / "processed" / "cache",
        name=args.name,
        signing_key=_signing_key(settings),
        dataset_label="Synthetic" if synthetic else "EuroSAT RGB",
    )
    test = result.report["test"]
    print(
        f"{result.name}: accuracy {test['accuracy']:.4f}, macro F1 {test['macro_f1']:.4f}, "
        f"ECE {test['ece_before_calibration']:.4f} -> {test['ece']:.4f} "
        f"(T={result.report['temperature']:.3f}); bundle {result.bundle}"
    )
    return 0


def cmd_report(args: argparse.Namespace, settings: Settings) -> int:
    from visionai.reporting import write_leaderboard

    json_path, markdown_path = write_leaderboard(settings.runs_dir, args.out_dir)
    print(f"Leaderboard written to {json_path} and {markdown_path}")
    return 0


def cmd_models(args: argparse.Namespace, settings: Settings) -> int:
    from visionai.bundle import BundleError, list_bundles, verify_bundle

    status = 0
    for directory in list_bundles(settings.models_dir):
        try:
            manifest = verify_bundle(directory, signing_key=_signing_key(settings))
        except BundleError as exc:
            print(f"{directory.name}: REJECTED ({exc})")
            status = 1
            continue
        evaluation = manifest.get("metadata", {}).get("evaluation", {})
        signed = "signed" if "signature" in manifest else "unsigned"
        print(
            f"{manifest['name']}: {manifest['kind']}, {len(manifest['classes'])} classes, "
            f"test macro F1 {evaluation.get('macro_f1', float('nan')):.4f}, {signed}"
        )
    return status


def cmd_predict(args: argparse.Namespace, settings: Settings) -> int:
    from visionai.bundle import list_bundles, load_bundle
    from visionai.images import decode_image

    bundles = {d.name: d for d in list_bundles(settings.models_dir)}
    if not bundles:
        print("No model bundles found; run `visionai train` first", file=sys.stderr)
        return 1
    name = args.model or sorted(bundles)[0]
    if name not in bundles:
        print(f"Unknown model {name!r}; available: {', '.join(sorted(bundles))}", file=sys.stderr)
        return 1
    predictor, _ = load_bundle(bundles[name], signing_key=_signing_key(settings))
    image = decode_image(
        args.image.read_bytes(),
        max_bytes=settings.max_upload_bytes,
        max_pixels=settings.max_pixels,
    )
    prediction = predictor.predict([image], top_k=args.top_k)[0]
    flag = " (low confidence)" if prediction.low_confidence else ""
    print(f"{name}: {prediction.label} {prediction.confidence:.3f}{flag}")
    for score in prediction.top:
        print(f"  {score.label:<22} {score.probability:.3f}")
    return 0


def cmd_serve(args: argparse.Namespace, settings: Settings) -> int:  # pragma: no cover
    import uvicorn

    from visionai.api.app import create_app

    uvicorn.run(create_app(settings), host=args.host, port=args.port, log_config=None)
    return 0


def ui_command(host: str, port: int) -> list[str]:
    from visionai.ui import app

    return [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        app.__file__ or "",
        "--server.address",
        host,
        "--server.port",
        str(port),
        "--server.headless",
        "true",
        "--client.toolbarMode",
        "minimal",
        "--browser.gatherUsageStats",
        "false",
    ]


def cmd_ui(args: argparse.Namespace, settings: Settings) -> int:  # pragma: no cover
    import subprocess

    return subprocess.call(ui_command(args.host, args.port))  # noqa: S603


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="visionai", description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)

    commands.add_parser("download", help="download and verify EuroSAT RGB")

    synth = commands.add_parser("synth", help="write the synthetic archive")
    synth.add_argument("--out", type=Path)
    synth.add_argument("--per-class", type=int, default=40)
    synth.add_argument("--seed", type=int, default=0)

    prepare = commands.add_parser("prepare", help="build the dataset manifest")
    prepare.add_argument("--archive", type=Path)
    prepare.add_argument("--seed", type=int, default=42)

    train = commands.add_parser("train", help="train, evaluate and bundle a model")
    train.add_argument("model", choices=["baseline", "cnn", "mobilenet"])
    train.add_argument("--archive", type=Path)
    train.add_argument("--name")
    train.add_argument("--epochs", type=int)
    train.add_argument("--input-size", type=int)
    train.add_argument("--batch-size", type=int)
    train.add_argument("--learning-rate", type=float)
    train.add_argument("--threads", type=int)
    train.add_argument("--max-train", type=int)
    train.add_argument("--seed", type=int)
    train.add_argument("--no-pretrained", action="store_true")

    report = commands.add_parser("report", help="write the leaderboard")
    report.add_argument("--out-dir", type=Path, default=Path("docs/results"))

    commands.add_parser("models", help="list and verify model bundles")

    predict = commands.add_parser("predict", help="classify one image")
    predict.add_argument("image", type=Path)
    predict.add_argument("--model")
    predict.add_argument("--top-k", type=int, default=3)

    serve = commands.add_parser("serve", help="run the inference API")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)

    ui = commands.add_parser("ui", help="run the Streamlit interface")
    ui.add_argument("--host", default="127.0.0.1")
    ui.add_argument("--port", type=int, default=8501)
    return parser


HANDLERS = {
    "download": cmd_download,
    "synth": cmd_synth,
    "prepare": cmd_prepare,
    "train": cmd_train,
    "report": cmd_report,
    "models": cmd_models,
    "predict": cmd_predict,
    "serve": cmd_serve,
    "ui": cmd_ui,
}


def main(argv: list[str] | None = None, settings: Settings | None = None) -> int:
    args = build_parser().parse_args(argv)
    settings = settings or get_settings()
    configure_logging(settings.log_level, json_lines=False)
    return HANDLERS[args.command](args, settings)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
