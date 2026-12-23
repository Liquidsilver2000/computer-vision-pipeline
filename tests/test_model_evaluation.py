"""Linear model, baseline, independent metrics and export checks."""

from __future__ import annotations

import io
import json

import numpy as np
import pandas as pd
import pytest

from data.generate_data import CLASSES
from src.evaluation import (
    class_recall_comparison,
    classification_metrics,
    confusion_frame,
    filter_results,
    result_records,
    results_to_csv,
    settings_to_json,
)
from src.model import predict_labels


def test_validation_tuning_and_fixed_clean_predictions(default_run: dict[str, object]) -> None:
    model = default_run["model"]
    assert list(model.validation_scores["alpha"]) == [0.0001, 0.001]
    assert model.selected_alpha in {0.0001, 0.001}
    repeated = predict_labels(model, default_run["features"]["test"])
    np.testing.assert_array_equal(repeated, default_run["clean_predicted"])
    assert len(default_run["occluded_predicted"]) == len(repeated)


def test_majority_baseline_matches_independent_arithmetic(default_run: dict[str, object]) -> None:
    labels = default_run["labels"]
    predicted = default_run["baseline_predicted"]
    model = default_run["model"]
    assert set(predicted) == {model.majority_class}
    metrics = classification_metrics(labels, predicted, condition="Majority baseline")
    assert metrics.accuracy == pytest.approx(0.25)
    assert metrics.macro_f1 == pytest.approx(0.10)
    assert metrics.errors == 135


def test_default_metrics_match_independent_macro_f1(default_run: dict[str, object]) -> None:
    labels = default_run["labels"]
    for condition in ["clean_predicted", "occluded_predicted"]:
        predicted = default_run[condition]
        metrics = classification_metrics(labels, predicted, condition=condition)
        class_f1 = []
        for class_name in CLASSES:
            true_positive = int(np.sum((labels == class_name) & (predicted == class_name)))
            false_positive = int(np.sum((labels != class_name) & (predicted == class_name)))
            false_negative = int(np.sum((labels == class_name) & (predicted != class_name)))
            precision = true_positive / max(true_positive + false_positive, 1)
            recall = true_positive / max(true_positive + false_negative, 1)
            class_f1.append(2 * precision * recall / max(precision + recall, 1e-12))
        assert metrics.macro_f1 == pytest.approx(float(np.mean(class_f1)), abs=1e-12)
        assert metrics.accuracy == pytest.approx(float(np.mean(labels == predicted)))
        assert metrics.errors == int(np.sum(labels != predicted))


def test_occlusion_degrades_default_macro_f1(default_run: dict[str, object]) -> None:
    labels = default_run["labels"]
    clean = classification_metrics(labels, default_run["clean_predicted"], condition="Clean")
    occluded = classification_metrics(
        labels, default_run["occluded_predicted"], condition="Occluded"
    )
    assert clean.samples == occluded.samples == 180
    assert occluded.macro_f1 < clean.macro_f1
    assert occluded.errors > clean.errors


def test_class_recalls_and_confusion_totals(default_run: dict[str, object]) -> None:
    labels = default_run["labels"]
    recalls = class_recall_comparison(
        labels, default_run["clean_predicted"], default_run["occluded_predicted"]
    )
    for class_name in CLASSES:
        mask = labels == class_name
        expected_clean = np.mean(default_run["clean_predicted"][mask] == class_name)
        actual = recalls.loc[recalls["class_name"] == class_name, "clean_recall"].iloc[0]
        assert actual == pytest.approx(expected_clean)
    assert confusion_frame(labels, default_run["clean_predicted"]).to_numpy().sum() == 180
    assert confusion_frame(labels, default_run["occluded_predicted"]).to_numpy().sum() == 180


def test_error_filters_csv_and_json_exports(default_run: dict[str, object]) -> None:
    results = result_records(
        default_run["parts"]["test"][1],
        default_run["clean_predicted"],
        default_run["occluded_predicted"],
    )
    newly = filter_results(results, error_view="New errors after occlusion")
    assert newly["newly_misclassified"].all()
    circles = filter_results(results, classes=["circle"], error_view="Occluded errors")
    assert set(circles["class_name"]) == {"circle"}
    assert not circles["occluded_correct"].any()
    restored = pd.read_csv(io.StringIO(results_to_csv(circles)))
    assert len(restored) == len(circles)
    assert set(restored["class_name"]) == {"circle"}
    settings = json.loads(settings_to_json({"seed": 42, "occlusion": 0.20}))
    assert settings == {"seed": 42, "occlusion": 0.20}
