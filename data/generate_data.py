"""Procedural grayscale shape rendering with source-safe augmentation."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter

CLASSES = ["circle", "square", "triangle", "cross"]
IMAGE_SIZE = 64
VARIANTS_PER_SOURCE = 3


@dataclass(frozen=True)
class VisionConfig:
    n_images: int = 1200
    seed: int = 42
    image_size: int = IMAGE_SIZE

    def validate(self) -> None:
        if self.n_images not in {480, 1200, 2400}:
            raise ValueError("n_images must be one of 480, 1200 or 2400")
        if self.n_images % (len(CLASSES) * VARIANTS_PER_SOURCE):
            raise ValueError("n_images must support balanced classes and three variants")
        if not 0 <= self.seed <= 9999:
            raise ValueError("seed must be between 0 and 9999")
        if self.image_size != 64:
            raise ValueError("This project uses fixed 64 by 64 grayscale images")

    def to_dict(self) -> dict[str, int]:
        return asdict(self)


@dataclass
class VisionDataset:
    images: np.ndarray
    metadata: pd.DataFrame


def _triangle_mask(x: np.ndarray, y: np.ndarray, vertices: np.ndarray) -> np.ndarray:
    crosses = []
    for index in range(3):
        start = vertices[index]
        end = vertices[(index + 1) % 3]
        crosses.append((end[0] - start[0]) * (y - start[1]) - (end[1] - start[1]) * (x - start[0]))
    return np.logical_or(
        np.logical_and.reduce([value >= 0 for value in crosses]),
        np.logical_and.reduce([value <= 0 for value in crosses]),
    )


def _render_shape(
    class_name: str,
    *,
    center_x: float,
    center_y: float,
    size: float,
    rotation_deg: float,
    brightness: float,
) -> tuple[np.ndarray, np.ndarray]:
    coordinates = np.arange(IMAGE_SIZE, dtype=float)
    x, y = np.meshgrid(coordinates, coordinates)
    angle = np.deg2rad(rotation_deg)
    dx = x - center_x
    dy = y - center_y
    xr = np.cos(angle) * dx + np.sin(angle) * dy
    yr = -np.sin(angle) * dx + np.cos(angle) * dy

    if class_name == "circle":
        shape = dx**2 + dy**2 <= (size / 2) ** 2
    elif class_name == "square":
        shape = (np.abs(xr) <= size / 2) & (np.abs(yr) <= size / 2)
    elif class_name == "cross":
        thickness = max(2.0, size * 0.16)
        shape = ((np.abs(xr) <= thickness) & (np.abs(yr) <= size / 2)) | (
            (np.abs(yr) <= thickness) & (np.abs(xr) <= size / 2)
        )
    elif class_name == "triangle":
        angles = angle + np.deg2rad([90, 210, 330])
        vertices = np.column_stack(
            [
                center_x + size * 0.62 * np.cos(angles),
                center_y + size * 0.62 * np.sin(angles),
            ]
        )
        shape = _triangle_mask(x, y, vertices)
    else:
        raise ValueError(f"Unknown class: {class_name}")

    background = 0.035 + 0.025 * x / (IMAGE_SIZE - 1)
    image = background + shape.astype(float) * (0.82 * brightness)
    return image, shape


def generate_vision_dataset(config: VisionConfig = VisionConfig()) -> VisionDataset:
    """Generate labeled shapes, assigning source IDs before three augmentations.

    Each source belongs to exactly one stratified split. Test sources are rendered
    as clean references with low noise and no random occlusion. Train/validation
    sources include varied occlusion and stronger noise. All pixels are clipped
    to the unit interval after noise is added.
    """

    config.validate()
    rng = np.random.default_rng(config.seed)
    source_count = config.n_images // VARIANTS_PER_SOURCE
    split_by_source: dict[int, str] = {}
    per_class = source_count // len(CLASSES)
    for class_number, class_name in enumerate(CLASSES):
        indices = np.arange(class_number, source_count, len(CLASSES))
        assert len(indices) == per_class
        shuffled = rng.permutation(indices)
        train_end = int(per_class * 0.70)
        validation_end = train_end + int(per_class * 0.15)
        for source_index in shuffled[:train_end]:
            split_by_source[int(source_index)] = "train"
        for source_index in shuffled[train_end:validation_end]:
            split_by_source[int(source_index)] = "validation"
        for source_index in shuffled[validation_end:]:
            split_by_source[int(source_index)] = "test"

    images: list[np.ndarray] = []
    records: list[dict[str, object]] = []
    image_number = 0
    for source_index in range(source_count):
        source_id = f"SRC-{source_index + 1:04d}"
        class_name = CLASSES[source_index % len(CLASSES)]
        split = split_by_source[source_index]
        center_x = float(rng.uniform(25, 39))
        center_y = float(rng.uniform(25, 39))
        size = float(rng.uniform(18, 31))
        rotation = float(rng.uniform(0, 360))
        source_occludes = split != "test" and bool(rng.random() < 0.42)
        occlusion_width = int(rng.integers(6, 15))
        occlusion_height = int(rng.integers(8, 23))
        occlusion_x = int(rng.integers(16, 42))
        occlusion_y = int(rng.integers(14, 40))

        for variant in range(VARIANTS_PER_SOURCE):
            image_number += 1
            image_id = f"IMG-{image_number:05d}"
            variant_rotation = rotation + [-6.0, 0.0, 6.0][variant]
            variant_size = size * [0.96, 1.0, 1.04][variant]
            variant_center_x = center_x + [-1.2, 0.0, 1.2][variant]
            variant_center_y = center_y + [0.8, 0.0, -0.8][variant]
            brightness = [0.92, 1.0, 1.06][variant]
            noise_sigma = (
                0.012 + variant * 0.003
                if split == "test" or variant == 0
                else 0.025 + variant * 0.018 + float(rng.uniform(0.0, 0.012))
            )
            image, _ = _render_shape(
                class_name,
                center_x=variant_center_x,
                center_y=variant_center_y,
                size=variant_size,
                rotation_deg=variant_rotation,
                brightness=brightness,
            )
            occlusion_pixels = 0
            if source_occludes and variant > 0:
                x0 = max(0, occlusion_x + variant - 1)
                y0 = max(0, occlusion_y)
                x1 = min(IMAGE_SIZE, x0 + occlusion_width)
                y1 = min(IMAGE_SIZE, y0 + occlusion_height)
                image[y0:y1, x0:x1] = 0.055
                occlusion_pixels = (y1 - y0) * (x1 - x0)
            image = gaussian_filter(image, sigma=0.55)
            image = np.clip(image + rng.normal(0.0, noise_sigma, image.shape), 0.0, 1.0)
            images.append(image.astype(np.float32))
            records.append(
                {
                    "image_id": image_id,
                    "source_id": source_id,
                    "class_name": class_name,
                    "split": split,
                    "variant": variant,
                    "rotation_deg": round(variant_rotation, 4),
                    "size_px": round(variant_size, 4),
                    "noise_sigma": round(noise_sigma, 6),
                    "occlusion_pixels": occlusion_pixels,
                    "brightness": brightness,
                }
            )

    dataset = VisionDataset(
        images=np.stack(images).astype(np.float32),
        metadata=pd.DataFrame.from_records(records),
    )
    validate_vision_dataset(dataset)
    return dataset


def validate_vision_dataset(dataset: VisionDataset) -> None:
    """Check schema, unit pixel range, source isolation and balanced class coverage."""

    metadata = dataset.metadata
    images = dataset.images
    if images.ndim != 3 or images.shape[1:] != (64, 64):
        raise ValueError("Images must have shape (n, 64, 64)")
    if len(images) != len(metadata) or metadata["image_id"].duplicated().any():
        raise ValueError("Image IDs must be unique and aligned with the image array")
    if not np.isfinite(images).all() or images.min() < 0 or images.max() > 1:
        raise ValueError("Pixels must be finite and within [0, 1]")
    if set(metadata["class_name"]) != set(CLASSES):
        raise ValueError("All four geometric classes are required")
    source_splits = metadata.groupby("source_id")["split"].nunique()
    if source_splits.max() != 1:
        raise ValueError("Variants of one source must remain in one split")
    variant_counts = metadata.groupby("source_id")["variant"].nunique()
    if variant_counts.max() != VARIANTS_PER_SOURCE:
        raise ValueError("Every source must have three variants")
