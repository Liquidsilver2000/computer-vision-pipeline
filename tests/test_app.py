"""Streamlit cold start, controls, reset and empty-state checks."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_app_opens_populated_without_exception() -> None:
    app = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=120)
    app.run()
    assert not app.exception
    assert app.title[0].value == "Computer Vision Pipeline"
    assert len(app.metric) == 4
    assert app.session_state["seed"] == 42
    assert app.session_state["occlusion_fraction"] == 0.20
    labels = [button.label for button in app.button]
    assert "View Case Study" in labels
    assert "Reset to default scenario" in labels


def test_controls_and_reset_restore_default_scenario() -> None:
    app = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=120)
    app.run()
    initial_selection = app.session_state["selected_image"]
    app.slider(key="occlusion_fraction").set_value(0.35).run()
    assert app.session_state["occlusion_fraction"] == 0.35
    assert not app.exception
    app.number_input(key="seed").set_value(43)
    app.selectbox(key="dataset_scale").set_value("Small · 480 images / 160 sources").run()
    assert app.session_state["seed"] == 43
    assert app.session_state["dataset_scale"] == "Small · 480 images / 160 sources"
    assert len(app.metric) == 4
    assert not app.exception
    app.button(key="default_scenario_main").click().run()
    assert app.session_state["seed"] == 42
    assert app.session_state["dataset_scale"] == "Default · 1,200 images / 400 sources"
    assert app.session_state["occlusion_fraction"] == 0.20
    assert app.session_state["selected_image"] == initial_selection
    assert not app.exception


def test_empty_class_filter_has_helpful_gallery_state() -> None:
    app = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=120)
    app.run()
    app.multiselect(key="classes").set_value([]).run()
    assert not app.exception
    assert any("No test samples match" in warning.value for warning in app.warning)
