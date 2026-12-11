"""Leaderboard: the run reports condensed into one JSON file and one Markdown table."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def collect(runs_dir: Path) -> list[dict[str, Any]]:
    rows = []
    for path in sorted(runs_dir.glob("*/report.json")):
        report = json.loads(path.read_text(encoding="utf-8"))
        test = report["test"]
        rows.append(
            {
                "name": report["name"],
                "model": report["config"]["model"],
                "input_size": report["config"]["input_size"],
                "parameters": report["training"].get("parameters"),
                "epochs_run": report["training"].get("epochs_run", 0),
                "train_seconds": report["training"].get("train_seconds"),
                "accuracy": test["accuracy"],
                "macro_f1": test["macro_f1"],
                "ece_before_calibration": test["ece_before_calibration"],
                "ece": test["ece"],
                "temperature": report["temperature"],
                "confidence_threshold": report["confidence_threshold"],
                # False: no threshold reached the target on validation; 0.99 is the fallback.
                "threshold_target_reached": report["validation"]["selective"][
                    "accuracy_on_accepted"
                ]
                >= report["config"]["target_precision"],
                "coverage": test["selective"]["coverage"],
                "accuracy_on_accepted": test["selective"]["accuracy_on_accepted"],
                "latency_p50_ms": report["latency"]["single_p50_ms"],
                "latency_p95_ms": report["latency"]["single_p95_ms"],
                "images_per_second_batch64": report["latency"]["batch64_images_per_second"],
                "onnx_max_abs_diff": (report.get("onnx_parity") or {}).get("max_abs_logit_diff"),
                "dataset": report["dataset"],
            }
        )
    rows.sort(key=lambda row: row["macro_f1"], reverse=True)
    return rows


def _fmt(value: Any, spec: str) -> str:
    return "-" if value is None else format(value, spec)


def markdown(rows: list[dict[str, Any]]) -> str:
    lines = [
        "| Model | Params | Accuracy | Macro F1 | ECE raw → calibrated | Coverage @ threshold "
        "| Acc. on accepted | Latency p50 / p95 (ms) | Train time (s) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['name']} | {_fmt(row['parameters'], ',')} | {row['accuracy']:.4f} "
            f"| {row['macro_f1']:.4f} | {row['ece_before_calibration']:.4f} → {row['ece']:.4f} "
            f"| {row['coverage']:.3f} @ {row['confidence_threshold']:.2f}"
            f"{'' if row['threshold_target_reached'] else ' *'} "
            f"| {row['accuracy_on_accepted']:.4f} "
            f"| {row['latency_p50_ms']:.2f} / {row['latency_p95_ms']:.2f} "
            f"| {_fmt(row['train_seconds'], '.0f')} |"
        )
    if not all(row["threshold_target_reached"] for row in rows):
        lines += [
            "",
            "\\* No confidence threshold reached the precision target on the validation split; "
            "the threshold is the 0.99 fallback.",
        ]
    return "\n".join(lines) + "\n"


def write_leaderboard(runs_dir: Path, out_dir: Path) -> tuple[Path, Path]:
    rows = collect(runs_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "leaderboard.json"
    markdown_path = out_dir / "leaderboard.md"
    json_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    markdown_path.write_text(markdown(rows), encoding="utf-8")
    return json_path, markdown_path
