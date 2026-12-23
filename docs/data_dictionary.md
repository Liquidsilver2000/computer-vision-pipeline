# Data dictionary

## Image array

`images` is a float32 NumPy array with shape `(n_images, 64, 64)`. Values are finite grayscale intensities in `[0, 1]`; there is no color channel. Array rows align exactly with metadata rows after each split view is applied.

## Image metadata: `data/generate_data.py`

| Field | Type | Units / values | Description |
|---|---|---|---|
| `image_id` | string | `IMG-00001` … | Unique image identifier used in the gallery, selection and export. |
| `source_id` | string | `SRC-0001` … | Source assigned before augmentation; all variants share one split. |
| `class_name` | string | circle / square / triangle / cross | Simulator label and true class. |
| `split` | string | train / validation / test | Source-level data partition. |
| `variant` | integer | 0, 1, 2 | Augmentation index within a source. |
| `rotation_deg` | float | degrees | Shape rotation after variant adjustment. |
| `size_px` | float | pixels | Characteristic shape size after variant adjustment. |
| `noise_sigma` | float | intensity standard deviation | Gaussian noise scale before clipping. |
| `occlusion_pixels` | integer | pixels | Source-occlusion rectangle area; always zero for clean test sources. |
| `brightness` | float | multiplier | Variant foreground brightness factor. |

## Prepared features and displays

| Field | Units / values | Description |
|---|---|---|
| `dx` | intensity/pixel | Horizontal Sobel derivative divided by eight; display normalization is separate. |
| `dy` | intensity/pixel | Vertical Sobel derivative divided by eight. |
| `magnitude` | intensity/pixel | Euclidean gradient magnitude. |
| Feature vector | 576 float32 values | 8×8 spatial cells × 9 unsigned orientation bins, L2-normalized per image. |
| `selected_sgd_alpha` | positive float | Regularization selected by validation macro F1. |
| `test_occlusion_area_fraction` | 0–0.50 | Approximate occluding-square area relative to the full image. |
| `corruption_seed` | integer | Fixed seed 2025 for deterministic test-only rectangle placement. |

## Prediction and evaluation fields

| Field | Type | Description |
|---|---|---|
| `clean_predicted` | string | Fixed-model class prediction for the clean test image. |
| `occluded_predicted` | string | Fixed-model class prediction after current test corruption. |
| `clean_correct` | boolean | Whether clean prediction equals `class_name`. |
| `occluded_correct` | boolean | Whether occluded prediction equals `class_name`. |
| `newly_misclassified` | boolean | Clean correct and occluded incorrect. |
| `clean_recall` | 0–1 | Per-class true-positive rate under clean prediction. |
| `occluded_recall` | 0–1 | Per-class true-positive rate under occlusion. |
| `recall_change` | fraction | Occluded recall minus clean recall; displayed as percentage points. |

## Filtered CSV export

The CSV contains `image_id`, `source_id`, `class_name`, `variant`, `rotation_deg`, `size_px`, `noise_sigma`, both predictions, both correctness flags and `newly_misclassified`. It contains every record matching the class and error filters, not only the 150-row screen preview. Images themselves are regenerated from settings rather than embedded in CSV.

## Settings JSON export

The JSON records seed, image count and shape, grayscale range, variants, source split fractions, feature type/width, selected alpha, occlusion fraction, corruption seed, gallery/export classes and confirmation that test data was not used for training or tuning. It contains no credentials or personal paths.
