"""Classification metrics, condition comparisons, error filters and exports."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score

from data.generate_data import CLASSES


@dataclass(frozen=True)
class ClassificationMetrics:
    condition: str
    samples: int
    accuracy: float
    macro_f1: float
    errors: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def classification_metrics(
    labels: np.ndarray,
    predicted: np.ndarray,
    *,
    condition: str,
) -> ClassificationMetrics:
    return ClassificationMetrics(
        condition=condition,
        samples=len(labels),
        accuracy=float(accuracy_score(labels, predicted)),
        macro_f1=float(f1_score(labels, predicted, average="macro", zero_division=0)),
        errors=int(np.sum(labels != predicted)),
    )


def confusion_frame(labels: np.ndarray, predicted: np.ndarray) -> pd.DataFrame:
    matrix = confusion_matrix(labels, predicted, labels=CLASSES)
    return pd.DataFrame(matrix, index=pd.Index(CLASSES, name="true_class"), columns=CLASSES)


def class_recall_comparison(
    labels: np.ndarray,
    clean_predicted: np.ndarray,
    occluded_predicted: np.ndarray,
) -> pd.DataFrame:
    clean = recall_score(labels, clean_predicted, labels=CLASSES, average=None, zero_division=0)
    occluded = recall_score(
        labels, occluded_predicted, labels=CLASSES, average=None, zero_division=0
    )
    return pd.DataFrame(
        {
            "class_name": CLASSES,
            "clean_recall": clean,
            "occluded_recall": occluded,
            "recall_change": occluded - clean,
        }
    )


def result_records(
    metadata: pd.DataFrame,
    clean_predicted: np.ndarray,
    occluded_predicted: np.ndarray,
) -> pd.DataFrame:
    output = metadata.copy()
    output["clean_predicted"] = clean_predicted
    output["occluded_predicted"] = occluded_predicted
    output["clean_correct"] = output["class_name"] == output["clean_predicted"]
    output["occluded_correct"] = output["class_name"] == output["occluded_predicted"]
    output["newly_misclassified"] = output["clean_correct"] & ~output["occluded_correct"]
    return output


def filter_results(
    results: pd.DataFrame,
    *,
    classes: list[str] | None = None,
    error_view: str = "All test samples",
) -> pd.DataFrame:
    output = results
    if classes:
        output = output[output["class_name"].isin(classes)]
    if error_view == "Occluded errors":
        output = output[~output["occluded_correct"]]
    elif error_view == "New errors after occlusion":
        output = output[output["newly_misclassified"]]
    elif error_view == "Clean errors":
        output = output[~output["clean_correct"]]
    elif error_view != "All test samples":
        raise ValueError("Unknown error view")
    return output.sort_values(["class_name", "image_id"]).reset_index(drop=True)


def results_to_csv(results: pd.DataFrame) -> str:
    columns = [
        "image_id",
        "source_id",
        "class_name",
        "variant",
        "rotation_deg",
        "size_px",
        "noise_sigma",
        "clean_predicted",
        "occluded_predicted",
        "clean_correct",
        "occluded_correct",
        "newly_misclassified",
    ]
    return results[columns].to_csv(index=False)


def settings_to_json(settings: dict[str, Any]) -> str:
    return json.dumps(settings, indent=2, sort_keys=True) + "\n"
