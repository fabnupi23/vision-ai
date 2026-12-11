from __future__ import annotations

from pathlib import Path

import httpx
import pytest
import streamlit as st
from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

from tests.conftest import API_KEY, SIGNING_KEY, Trained, make_settings
from visionai.api.app import create_app
from visionai.config import Settings
from visionai.ui import charts, client

APP = str(Path(__file__).resolve().parents[1] / "src" / "visionai" / "ui" / "app.py")


@pytest.fixture
def api(trained: Trained, models_copy: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    settings = make_settings(
        tmp_path, models_dir=models_copy, api_keys=API_KEY, model_signing_key=SIGNING_KEY
    )
    with TestClient(create_app(settings), headers={"X-API-Key": API_KEY}) as test_client:
        monkeypatch.setattr(client, "make_client", lambda settings: test_client)
        st.cache_data.clear()
        yield test_client
    st.cache_data.clear()


def run(page: str | None = None) -> AppTest:
    app = AppTest.from_file(APP, default_timeout=60)
    app.run()
    if page is not None:
        app.radio(key="page").set_value(page).run()
    return app


def test_classify_a_sample_with_explanation(api):
    app = run()
    assert not app.exception
    assert app.selectbox(key="model").value.startswith("synthetic-")
    app.selectbox(key="model").set_value("synthetic-baseline").run()
    sample = app.selectbox(key="sample").value
    assert sample in client.samples()
    assert app.subheader[0].value  # the predicted label
    assert app.metric[0].label == "Calibrated confidence"
    assert len(app.get("vega_lite_chart")) == 1
    captions = " ".join(c.value for c in app.caption)
    assert "Answered by synthetic-baseline" in captions
    assert len(app.get("image")) == 2  # input and occlusion map


def test_classify_without_explanation_and_upload_prompt(api):
    app = run()
    app.toggle(key="explain").set_value(False).run()
    assert len(app.get("image")) == 1
    app.radio(key="source").set_value("Upload").run()
    assert "Upload an image" in app.info[0].value


def test_compare_models_page(api):
    app = run("Compare models")
    assert not app.exception
    frame = app.dataframe[0].value
    assert set(frame["model"]) == {"synthetic-baseline", "synthetic-cnn", "synthetic-mobilenet"}
    assert len(app.get("vega_lite_chart")) == 2
    app.selectbox(key="details").set_value("synthetic-cnn").run()
    assert not app.exception


def test_about_page(api):
    app = run("About the data")
    assert "EuroSAT RGB" in app.markdown[0].value
    assert any("trained on Synthetic" in c.value for c in app.caption)


def test_api_errors_are_shown(api, monkeypatch):
    def reject(*args, **kwargs):
        raise client.ApiError(400, "corrupt", "The image could not be decoded")

    monkeypatch.setattr(client, "predict", reject)
    app = run()
    assert "corrupt" in app.error[0].value


def test_unreachable_api_and_empty_registry(monkeypatch, tmp_path):
    def unreachable(settings: Settings) -> httpx.Client:
        return httpx.Client(base_url="http://127.0.0.1:9", timeout=0.5)

    monkeypatch.setattr(client, "make_client", unreachable)
    st.cache_data.clear()
    assert "not reachable" in run().error[0].value

    with TestClient(create_app(make_settings(tmp_path, models_dir=tmp_path / "none"))) as empty:
        monkeypatch.setattr(client, "make_client", lambda settings: empty)
        st.cache_data.clear()
        assert "no models" in run().warning[0].value

    with TestClient(create_app(make_settings(tmp_path, api_keys=API_KEY))) as locked:
        monkeypatch.setattr(client, "make_client", lambda settings: locked)
        st.cache_data.clear()
        assert "unauthorized" in run().error[0].value
    st.cache_data.clear()


def test_client_error_parsing():
    def respond(status: int, **kwargs) -> httpx.Client:
        transport = httpx.MockTransport(lambda request: httpx.Response(status, **kwargs))
        return httpx.Client(transport=transport, base_url="http://api")

    with pytest.raises(client.ApiError) as info:
        client.list_models(respond(502, text="Bad gateway"))
    assert (info.value.status, info.value.code, str(info.value)) == (502, "error", "Bad gateway")
    with pytest.raises(client.ApiError) as info:
        client.predict(
            respond(422, json={"detail": [{"msg": "x"}], "code": "invalid_input"}),
            b"x",
            "x.png",
            "m",
        )
    assert str(info.value) == "The request was rejected"
    made = client.make_client(make_settings(Path("."), ui_api_key="k" * 24))
    assert made.headers["X-API-Key"] == "k" * 24
    assert "X-API-Key" not in client.make_client(make_settings(Path("."))).headers


def test_charts_build_valid_specs():
    top = [{"label": "Forest", "probability": 0.8}, {"label": "River", "probability": 0.2}]
    assert charts.probabilities(top, 0.5).to_dict()["layer"]
    rows = [{"class": "a", "precision": 1, "recall": 0.5, "f1": 0.67, "support": 2}]
    assert charts.per_class_f1(rows).to_dict()["layer"]
    spec = charts.confusion([[3, 1], [0, 0]], ["a", "b"]).to_dict()
    values = next(iter(spec["datasets"].values()))
    assert {v["share"] for v in values if v["true"] == "b"} == {0.0}  # empty class, no NaN
