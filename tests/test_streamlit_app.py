"""Smoke test demo Streamlit dengan streamlit.testing (tanpa browser dan tanpa server API).

SENTIMENT_API_URL dikosongkan supaya app memakai model lokal. Baseline selalu ada di git;
IndoBERT ikut dimuat kalau tersedia, jadi tes hanya memeriksa hasil baseline.
"""
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parent.parent / "app" / "streamlit_app.py")
LABELS = {"negative", "neutral", "positive"}
TIMEOUT = 120  # run pertama memuat model (dan IndoBERT di CPU kalau ada)


@pytest.fixture
def app(monkeypatch):
    monkeypatch.setenv("SENTIMENT_API_URL", "")
    at = AppTest.from_file(APP, default_timeout=TIMEOUT)
    at.run()
    assert not at.exception, at.exception
    return at


def test_app_renders(app):
    assert len(app.tabs) == 3
    assert app.text_area(key="text").value  # contoh pertama terisi otomatis
    pred = app.session_state.single_res["baseline"]["predictions"][0]
    assert pred["label"] in LABELS


def test_single_prediction(app):
    app.text_area(key="text").set_value("pesanan telat dan makanannya dingin. kecewa.").run()
    assert not app.exception, app.exception
    assert app.session_state.single_res["baseline"]["predictions"][0]["label"] == "negative"


def test_empty_text_shows_hint(app):
    app.text_area(key="text").set_value("   ").run()
    assert not app.exception, app.exception
    assert any("Tulis sebuah review" in i.value for i in app.info)


def test_batch_prediction(app):
    primary = [b for b in app.button if b.proto.type == "primary"]
    assert len(primary) == 1
    primary[0].click().run()
    assert not app.exception, app.exception
    df = app.session_state.batch["df"]
    assert len(df) > 0
    assert set(df["baseline_label"]) <= LABELS
