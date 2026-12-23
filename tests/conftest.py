"""Shared default vision pipeline fixture."""

from __future__ import annotations

import numpy as np
import pytest

from data.generate_data import generate_vision_dataset
from src.model import majority_predictions, predict_labels, train_linear_classifier
from src.preprocessing import extract_gradient_features, occlude_test_images, split_dataset


@pytest.fixture(scope="session")
def default_run() -> dict[str, object]:
    dataset = generate_vision_dataset()
    parts = split_dataset(dataset)
    features = {name: extract_gradient_features(value[0]) for name, value in parts.items()}
    model = train_linear_classifier(
        features["train"],
        parts["train"][1],
        features["validation"],
        parts["validation"][1],
        seed=42,
    )
    clean = parts["test"][0]
    occluded = occlude_test_images(clean, occlusion_fraction=0.20, corruption_seed=2025)
    clean_predicted = predict_labels(model, features["test"])
    occluded_predicted = predict_labels(model, extract_gradient_features(occluded))
    baseline_predicted = majority_predictions(parts["test"][1], model.majority_class)
    return {
        "dataset": dataset,
        "parts": parts,
        "features": features,
        "model": model,
        "clean": clean,
        "occluded": occluded,
        "clean_predicted": clean_predicted,
        "occluded_predicted": occluded_predicted,
        "baseline_predicted": baseline_predicted,
        "labels": parts["test"][1]["class_name"].to_numpy(),
        "clean_before": np.array(clean, copy=True),
    }
