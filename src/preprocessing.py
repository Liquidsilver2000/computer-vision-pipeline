"""Gradient extraction, source-safe views and deterministic test corruption."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.ndimage import sobel

from data.generate_data import IMAGE_SIZE, VARIANTS_PER_SOURCE, VisionDataset

N_CELLS = 8
N_BINS = 9
FEATURE_WIDTH = N_CELLS * N_CELLS * N_BINS


def split_dataset(dataset: VisionDataset) -> dict[str, tuple[np.ndarray, pd.DataFrame]]:
    """Return aligned image/metadata views without splitting individual sources."""

    output: dict[str, tuple[np.ndarray, pd.DataFrame]] = {}
    for split in ["train", "validation", "test"]:
        indexes = np.flatnonzero(dataset.metadata["split"].to_numpy() == split)
        output[split] = (
            dataset.images[indexes],
            dataset.metadata.iloc[indexes].reset_index(drop=True),
        )
    return output


def gradient_maps(image: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute horizontal derivative, vertical derivative and gradient magnitude."""

    dx = sobel(image, axis=1, mode="reflect") / 8.0
    dy = sobel(image, axis=0, mode="reflect") / 8.0
    magnitude = np.hypot(dx, dy)
    return dx, dy, magnitude


def extract_gradient_features(images: np.ndarray) -> np.ndarray:
    """Extract fixed-width 8×8-cell, nine-bin unsigned gradient histograms.

    Each 64×64 image produces 8×8 spatial cells × 9 orientation bins = 576
    features. Histograms are magnitude-weighted and each full vector is L2-normalized.
    """

    if images.ndim != 3 or images.shape[1:] != (IMAGE_SIZE, IMAGE_SIZE):
        raise ValueError("Expected images with shape (n, 64, 64)")
    dx = sobel(images, axis=2, mode="reflect") / 8.0
    dy = sobel(images, axis=1, mode="reflect") / 8.0
    magnitude = np.hypot(dx, dy)
    angles = np.mod(np.arctan2(dy, dx), np.pi) * (180.0 / np.pi)
    bins = np.minimum((angles / 20.0).astype(int), N_BINS - 1)
    cell_magnitude = magnitude.reshape(len(images), 8, 8, 8, 8).transpose(0, 1, 3, 2, 4)
    cell_bins = bins.reshape(len(images), 8, 8, 8, 8).transpose(0, 1, 3, 2, 4)
    blocks = []
    for orientation in range(N_BINS):
        weighted = cell_magnitude * (cell_bins == orientation)
        blocks.append(weighted.sum(axis=(3, 4)))
    features = np.stack(blocks, axis=-1).reshape(len(images), FEATURE_WIDTH)
    norms = np.linalg.norm(features, axis=1, keepdims=True)
    return (features / np.maximum(norms, 1e-12)).astype(np.float32)


def occlude_test_images(
    clean_images: np.ndarray,
    *,
    occlusion_fraction: float,
    corruption_seed: int = 2025,
) -> np.ndarray:
    """Return a corrupted copy while leaving the clean test array byte-identical.

    A square with area approximately `occlusion_fraction` of each image is placed
    deterministically within the frame. Zero disables corruption but still copies.
    """

    if not 0.0 <= occlusion_fraction <= 0.50:
        raise ValueError("occlusion_fraction must be between 0 and 0.50")
    if clean_images.ndim != 3 or clean_images.shape[1:] != (64, 64):
        raise ValueError("Expected clean test images with shape (n, 64, 64)")
    corrupted = clean_images.copy()
    if occlusion_fraction == 0:
        return corrupted
    rng = np.random.default_rng(corruption_seed)
    side = max(1, int(round(np.sqrt(occlusion_fraction) * IMAGE_SIZE)))
    for index in range(len(corrupted)):
        x0 = int(rng.integers(0, IMAGE_SIZE - side + 1))
        y0 = int(rng.integers(0, IMAGE_SIZE - side + 1))
        fill = float(rng.uniform(0.02, 0.12))
        corrupted[index, y0 : y0 + side, x0 : x0 + side] = fill
    return np.clip(corrupted, 0.0, 1.0).astype(np.float32)


def quality_report(dataset: VisionDataset) -> pd.DataFrame:
    metadata = dataset.metadata
    source_splits = metadata.groupby("source_id")["split"].nunique()
    return pd.DataFrame(
        [
            ("Images", len(dataset.images)),
            ("Sources", metadata["source_id"].nunique()),
            ("Image dimensions", "64 × 64 grayscale"),
            ("Classes", metadata["class_name"].nunique()),
            ("Variants per source", VARIANTS_PER_SOURCE),
            ("Sources crossing splits", int((source_splits > 1).sum())),
            ("Minimum pixel", float(dataset.images.min())),
            ("Maximum pixel", float(dataset.images.max())),
            ("Non-finite pixels", int((~np.isfinite(dataset.images)).sum())),
            ("Missing metadata fields", int(metadata.isna().sum().sum())),
        ],
        columns=["Check", "Value"],
    )
