"""Pixel, source-isolation, feature and corruption correctness checks."""

from __future__ import annotations

import numpy as np
import pytest

from data.generate_data import CLASSES, VisionConfig, generate_vision_dataset
from src.preprocessing import (
    FEATURE_WIDTH,
    occlude_test_images,
    quality_report,
)


def test_default_schema_pixel_ranges_and_source_counts(default_run: dict[str, object]) -> None:
    dataset = default_run["dataset"]
    assert dataset.images.shape == (1200, 64, 64)
    assert dataset.images.dtype == np.float32
    assert dataset.images.min() >= 0.0
    assert dataset.images.max() <= 1.0
    assert np.isfinite(dataset.images).all()
    assert dataset.metadata["source_id"].nunique() == 400
    assert set(dataset.metadata["class_name"]) == set(CLASSES)
    assert not dataset.metadata.isna().any().any()


def test_generation_reproducibility_and_seed_sensitivity() -> None:
    first = generate_vision_dataset(VisionConfig(n_images=480, seed=42))
    second = generate_vision_dataset(VisionConfig(n_images=480, seed=42))
    changed = generate_vision_dataset(VisionConfig(n_images=480, seed=43))
    np.testing.assert_array_equal(first.images, second.images)
    assert first.metadata.equals(second.metadata)
    assert not np.array_equal(first.images, changed.images)
    with pytest.raises(ValueError, match="n_images"):
        generate_vision_dataset(VisionConfig(n_images=100))


def test_source_ids_are_assigned_before_isolated_augmentation(
    default_run: dict[str, object],
) -> None:
    metadata = default_run["dataset"].metadata
    assert (metadata.groupby("source_id")["split"].nunique() == 1).all()
    assert (metadata.groupby("source_id")["variant"].nunique() == 3).all()
    parts = default_run["parts"]
    train_sources = set(parts["train"][1]["source_id"])
    validation_sources = set(parts["validation"][1]["source_id"])
    test_sources = set(parts["test"][1]["source_id"])
    assert train_sources.isdisjoint(validation_sources)
    assert train_sources.isdisjoint(test_sources)
    assert validation_sources.isdisjoint(test_sources)
    assert (parts["test"][1]["occlusion_pixels"] == 0).all()
    assert (parts["train"][1]["occlusion_pixels"] > 0).any()


def test_split_sizes_and_class_coverage(default_run: dict[str, object]) -> None:
    parts = default_run["parts"]
    assert {name: len(value[0]) for name, value in parts.items()} == {
        "train": 840,
        "validation": 180,
        "test": 180,
    }
    for _, metadata in parts.values():
        assert set(metadata["class_name"]) == set(CLASSES)
    assert (parts["test"][1]["class_name"].value_counts() == 45).all()


def test_fixed_feature_width_and_normalization(default_run: dict[str, object]) -> None:
    features = default_run["features"]
    assert FEATURE_WIDTH == 576
    assert features["train"].shape == (840, 576)
    assert features["validation"].shape == (180, 576)
    assert features["test"].shape == (180, 576)
    assert np.isfinite(features["test"]).all()
    norms = np.linalg.norm(features["test"], axis=1)
    np.testing.assert_allclose(norms, 1.0, atol=1e-6)


def test_corruption_preserves_clean_test_and_is_reproducible(
    default_run: dict[str, object],
) -> None:
    clean = default_run["clean"]
    occluded = default_run["occluded"]
    np.testing.assert_array_equal(clean, default_run["clean_before"])
    assert not np.array_equal(clean, occluded)
    repeated = occlude_test_images(clean, occlusion_fraction=0.20, corruption_seed=2025)
    np.testing.assert_array_equal(occluded, repeated)
    assert occluded.min() >= 0 and occluded.max() <= 1


def test_zero_corruption_copies_without_pixel_changes(default_run: dict[str, object]) -> None:
    clean = default_run["clean"]
    output = occlude_test_images(clean, occlusion_fraction=0.0)
    np.testing.assert_array_equal(output, clean)
    assert output is not clean
    with pytest.raises(ValueError, match="occlusion_fraction"):
        occlude_test_images(clean, occlusion_fraction=0.75)


def test_quality_report_has_no_source_or_pixel_violations(default_run: dict[str, object]) -> None:
    report = quality_report(default_run["dataset"])
    values = dict(zip(report["Check"], report["Value"]))
    assert values["Sources crossing splits"] == 0
    assert values["Non-finite pixels"] == 0
    assert values["Missing metadata fields"] == 0
