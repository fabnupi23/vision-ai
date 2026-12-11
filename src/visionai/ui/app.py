"""VisionAI interface (``streamlit run src/visionai/ui/app.py``).

Every number on screen comes from the inference API: the interface uploads the image,
shows the API's answer and renders the evaluation stored in each model bundle.
"""

from __future__ import annotations

import base64
from typing import Any

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from visionai import __version__
from visionai.config import Settings
from visionai.ui import charts, client

PAGES = ("Classify an image", "Compare models", "About the data")
KIND = {"linear": "Linear baseline (OpenCV features)", "onnx": "Neural network (ONNX)"}

st.set_page_config(page_title="VisionAI", layout="wide")


@st.cache_resource(show_spinner=False)
def _settings() -> Settings:
    return Settings()


def _client() -> Any:
    return client.make_client(_settings())


@st.cache_data(ttl=60, show_spinner=False)
def _models() -> list[dict[str, Any]]:
    return client.list_models(_client())


def _enlarge(data: bytes, size: int = 256) -> np.ndarray[Any, Any]:
    """Small satellite patches are shown enlarged without smoothing, so the pixels the
    model sees stay visible."""
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if image is None:  # the API already rejected it; show nothing rather than crash
        return np.zeros((size, size, 3), np.uint8)
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    scale = max(1, size // max(rgb.shape[:2]))
    return cv2.resize(rgb, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)


def _label(model: dict[str, Any]) -> str:
    suffix = " (default)" if model["default"] else ""
    return f"{model['name']}{suffix}"


def page_classify(models: list[dict[str, Any]]) -> None:
    st.header("Classify a satellite image")
    st.caption(
        "The models recognise ten land-use classes in Sentinel-2 RGB patches (64x64 pixels, "
        "10 m per pixel). Other kinds of photos get a confident-looking but meaningless answer."
    )
    names = [m["name"] for m in models]
    default = next((i for i, m in enumerate(models) if m["default"]), 0)
    left, right = st.columns([1, 2])
    with left:
        choice = st.selectbox(
            "Model",
            names,
            index=default,
            format_func=lambda n: _label(models[names.index(n)]),
            key="model",
        )
        source = st.radio(
            "Image", ("Sample from the test split", "Upload"), horizontal=True, key="source"
        )
        data: bytes | None = None
        filename = "image"
        if source == "Upload":
            upload = st.file_uploader("JPEG or PNG", type=["jpg", "jpeg", "png"])
            if upload is not None:
                data, filename = upload.getvalue(), upload.name
        else:
            samples = client.samples()
            picked = st.selectbox("Sample", sorted(samples), key="sample")
            data, filename = samples[picked].read_bytes(), samples[picked].name
        explain = st.toggle("Explain with an occlusion map", value=True, key="explain")

    if data is None:
        with right:
            st.info("Upload an image to classify it.")
        return
    model = models[names.index(choice)]
    try:
        result = client.predict(_client(), data, filename, choice, top_k=5)
        occlusion = client.explain(_client(), data, filename, choice) if explain else None
    except client.ApiError as exc:
        with right:
            st.error(f"The API rejected the image ({exc.code}): {exc}")
        return

    prediction = result["prediction"]
    with right:
        st.subheader(prediction["label"])
        st.metric("Calibrated confidence", f"{prediction['confidence']:.1%}")
        if prediction["low_confidence"]:
            st.warning(
                f"Low confidence: below this model's threshold of "
                f"{model['confidence_threshold']:.2f}. Treat the label as uncertain."
            )
        st.altair_chart(
            charts.probabilities(prediction["top"], model["confidence_threshold"]),
            width="stretch",
        )
        image_col, map_col = st.columns(2)
        image_col.image(
            _enlarge(data),
            caption=f"Input ({result['image']['width']}x{result['image']['height']})",
        )
        if occlusion is not None:
            map_col.image(
                base64.b64decode(occlusion["overlay_png_base64"]),
                caption="Occlusion map: brighter cells lowered the probability of "
                f"'{occlusion['label']}' the most when hidden",
            )
        st.caption(f"Answered by {result['model']} in {result['elapsed_ms']:.1f} ms.")


def page_models(models: list[dict[str, Any]]) -> None:
    st.header("Compare models")
    st.caption(
        "All models were trained on the same split and evaluated on the same held-out test "
        "images. Numbers come from each model's bundle."
    )
    rows = []
    for model in models:
        evaluation = model.get("evaluation") or {}
        selective = evaluation.get("selective") or {}
        latency = evaluation.get("latency") or {}
        rows.append(
            {
                "model": model["name"],
                "kind": KIND.get(model["kind"], model["kind"]),
                "parameters": model.get("parameters"),
                "accuracy": evaluation.get("accuracy"),
                "macro F1": evaluation.get("macro_f1"),
                "ECE": evaluation.get("ece"),
                "coverage": selective.get("coverage"),
                "p50 ms": latency.get("single_p50_ms"),
            }
        )
    frame = pd.DataFrame(rows).sort_values("macro F1", ascending=False)
    st.dataframe(
        frame,
        hide_index=True,
        width="stretch",
        column_config={
            "accuracy": st.column_config.NumberColumn(format="%.4f"),
            "macro F1": st.column_config.NumberColumn(format="%.4f"),
            "ECE": st.column_config.NumberColumn(format="%.4f"),
            "coverage": st.column_config.NumberColumn(
                format="%.3f", help="Share of test images above the confidence threshold"
            ),
            "p50 ms": st.column_config.NumberColumn(format="%.2f"),
        },
    )
    names = frame["model"].tolist()
    chosen = st.selectbox("Details for", names, key="details")
    model = next(m for m in models if m["name"] == chosen)
    evaluation = model.get("evaluation") or {}
    if "per_class" not in evaluation:
        st.info("This bundle has no per-class evaluation.")
        return
    left, right = st.columns(2)
    with left:
        st.subheader("F1 per class")
        st.altair_chart(charts.per_class_f1(evaluation["per_class"]), width="stretch")
    with right:
        st.subheader("Confusion matrix")
        st.altair_chart(
            charts.confusion(evaluation["confusion_matrix"], model["classes"]),
            width="stretch",
        )
    with st.expander("Table view"):
        st.dataframe(pd.DataFrame(evaluation["per_class"]), hide_index=True)


def page_about(models: list[dict[str, Any]]) -> None:
    st.header("About the data")
    dataset = next((m.get("dataset") for m in models if m.get("dataset")), None) or {}
    st.markdown(
        """
**EuroSAT RGB** — 27,000 Sentinel-2 image patches (64x64 pixels, 10 m resolution) in ten
land-use and land-cover classes, by Helber, Bischke, Dengel and Borth (2019), MIT License,
[doi:10.5281/zenodo.7711810](https://doi.org/10.5281/zenodo.7711810).
Contains modified Copernicus Sentinel data.

**Split.** Stratified 70 / 15 / 15 by class with a fixed seed. Images whose bytes match, or
that look near-identical (perceptual hash and thumbnail distance), are kept in the same split
so no scene is seen in training and again in testing.

**Limits.** The models only know these ten classes at this scale. The low-confidence flag
marks uncertain answers among these classes; it does not detect images of something else.
"""
    )
    if dataset:
        st.caption(
            f"Models currently served were trained on {dataset.get('name')}: "
            f"{dataset.get('train')} training, {dataset.get('val')} validation and "
            f"{dataset.get('test')} test images."
        )


def main() -> None:
    st.sidebar.title("VisionAI")
    st.sidebar.caption(f"Land-use classification of satellite images · v{__version__}")
    page = st.sidebar.radio("Page", PAGES, key="page")
    try:
        models = _models()
    except client.ApiError as exc:
        st.error(f"The API refused the request ({exc.code}): {exc}")
        return
    except Exception:
        st.error(f"The inference API at {_settings().api_url} is not reachable.")
        return
    if not models:
        st.warning("The API has no models loaded. Train one with `visionai train`.")
        return
    {"Classify an image": page_classify, "Compare models": page_models}.get(page, page_about)(
        models
    )


main()
