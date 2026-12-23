"""Validation-tuned linear classification and fixed prediction scoring."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from data.generate_data import CLASSES


@dataclass
class TrainedVisionModel:
    pipeline: Pipeline
    selected_alpha: float
    validation_scores: pd.DataFrame
    majority_class: str
    seed: int


def train_linear_classifier(
    train_features: np.ndarray,
    train_metadata: pd.DataFrame,
    validation_features: np.ndarray,
    validation_metadata: pd.DataFrame,
    *,
    seed: int = 42,
) -> TrainedVisionModel:
    """Select SGD log-loss regularization on validation macro F1, never test data."""

    train_labels = train_metadata["class_name"].to_numpy()
    validation_labels = validation_metadata["class_name"].to_numpy()
    majority = pd.Series(train_labels).value_counts().index[0]
    candidates = [0.0001, 0.001]
    scores: list[dict[str, float]] = []
    fitted: dict[float, Pipeline] = {}
    for alpha in candidates:
        pipeline = Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "classifier",
                    SGDClassifier(
                        loss="log_loss",
                        alpha=alpha,
                        max_iter=2000,
                        tol=1e-4,
                        class_weight="balanced",
                        random_state=seed,
                    ),
                ),
            ]
        )
        pipeline.fit(train_features, train_labels)
        predicted = pipeline.predict(validation_features)
        score = float(f1_score(validation_labels, predicted, average="macro"))
        scores.append({"alpha": alpha, "validation_macro_f1": score})
        fitted[alpha] = pipeline
    validation_scores = pd.DataFrame(scores).sort_values("alpha").reset_index(drop=True)
    best_row = max(scores, key=lambda row: (row["validation_macro_f1"], -row["alpha"]))
    return TrainedVisionModel(
        pipeline=fitted[best_row["alpha"]],
        selected_alpha=float(best_row["alpha"]),
        validation_scores=validation_scores,
        majority_class=str(majority),
        seed=seed,
    )


def predict_labels(model: TrainedVisionModel, features: np.ndarray) -> np.ndarray:
    """Apply the fixed classifier without refitting on clean or corrupted test data."""

    return model.pipeline.predict(features).astype(str)


def class_weight_summary(model: TrainedVisionModel) -> pd.DataFrame:
    classifier = model.pipeline.named_steps["classifier"]
    weights = np.abs(classifier.coef_)
    return pd.DataFrame(
        {
            "class_name": classifier.classes_,
            "mean_absolute_weight": weights.mean(axis=1),
            "maximum_absolute_weight": weights.max(axis=1),
            "linear_features": weights.shape[1],
        }
    )


def majority_predictions(metadata: pd.DataFrame, majority_class: str) -> np.ndarray:
    if majority_class not in CLASSES:
        raise ValueError("Unknown majority class")
    return np.full(len(metadata), majority_class, dtype=object).astype(str)
