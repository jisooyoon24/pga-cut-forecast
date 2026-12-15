"""Evaluates the PGA Tour cut forecast on the validation tournaments"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.metrics import balanced_accuracy_score, brier_score_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from dsm_project.algorithms.registry import create_student_algorithm
from dsm_project.algorithms.student.trees import GiniTreeClassifier

FEATURE_COLUMNS = ["round1_to_par"]
KNN_PROFILE_COLUMNS = ["round1_to_par", "birdies", "bogeys_or_worse"]
KNN_NEIGHBOR_COUNTS = (15, 45, 90)


@dataclass(frozen=True)
class CutValidationResult:
    """Validation results and the tree fitted on the training tournaments."""

    metrics: pd.DataFrame
    predictions: pd.DataFrame
    train_rows: int
    training_make_cut_rate: float
    classification_tree: GiniTreeClassifier


def evaluate_cut_validation(
    dataset: pd.DataFrame, *, compare_neighbors: bool = False
) -> CutValidationResult:
    """Compare cut-probability forecasts on the existing tournament split.

    Parameters:
    dataset : pandas.DataFrame
    - Round 1 table with event-level partitions and a nullable cut label.
    compare_neighbors : bool, default=False
    - Evaluate score-only and scaled Round 1 profile neighbors with
    15, 45, and 90 neighbors. Requires at least 90 labeled training
    rows and the columns in "KNN_PROFILE_COLUMNS".

    Returns:
    CutValidationResult
    - Validation probabilities and metrics, training summaries, and the
    fitted tree. Only labeled training rows are used for fitting.
    """
    train = dataset.loc[dataset["partition"].eq("train")].dropna(subset=["made_cut"])
    validation = dataset.loc[dataset["partition"].eq("validation")].dropna(
        subset=["made_cut"]
    )
    if train.empty or validation.empty:
        raise ValueError("Training and validation must each contain labeled golfers.")
    minimum_rows = max(KNN_NEIGHBOR_COUNTS)
    if compare_neighbors and len(train) < minimum_rows:
        raise ValueError(f"KNN comparison needs {minimum_rows} labeled training rows.")

    train_y = train["made_cut"].to_numpy(dtype=int)
    observed = validation["made_cut"].to_numpy(dtype=int)
    base_rate = float(train_y.mean())
    model = make_pipeline(
        StandardScaler(), create_student_algorithm("batch_logistic_regression")
    )
    #logistic model scales training scores, tree splits in stroke units
    train_scores = train[FEATURE_COLUMNS]
    validation_scores = validation[FEATURE_COLUMNS]
    model.fit(train_scores, train_y)
    tree = create_student_algorithm(
        "gini_classification_tree", max_depth=2, min_samples_leaf=20
    ).fit(train_scores, train_y)
    forecasts = {
        "Training make-cut rate": np.full(len(validation), base_rate),
        "Student logistic regression": model.predict_proba(validation_scores)[:, 1],
        "Student classification tree": tree.predict_proba(validation_scores)[:, 1],
    }
    if compare_neighbors:
        forecasts.update(_neighbor_forecasts(train, validation, train_y))

    predictions = validation[
        ["tournament_id", "player_id", "round1_to_par", "made_cut"]
    ].copy()
    records = []
    for name, probabilities in forecasts.items():
        predictions[name] = probabilities
        records.append(
            {
                "model": name,
                "brier_score": brier_score_loss(observed, probabilities),
                "balanced_accuracy_at_0_5": balanced_accuracy_score(
                    observed, probabilities >= 0.5
                ),
                "validation_rows": len(validation),
            }
        )
    return CutValidationResult(
        pd.DataFrame.from_records(records), predictions, len(train), base_rate, tree
    )


def _neighbor_forecasts(
    train: pd.DataFrame, validation: pd.DataFrame, train_y: NDArray[np.int_]
) -> dict[str, NDArray[np.float64]]:
    forecasts = {}
    for k in KNN_NEIGHBOR_COUNTS:
        score_model = create_student_algorithm("uniform_knn_classifier", n_neighbors=k)
        score_model.fit(train[FEATURE_COLUMNS], train_y)
        forecasts[f"KNN score only (k={k})"] = score_model.predict_proba(
            validation[FEATURE_COLUMNS]
        )[:, 1]

        profile_model = make_pipeline(
            StandardScaler(),
            create_student_algorithm("uniform_knn_classifier", n_neighbors=k),
        ).fit(train[KNN_PROFILE_COLUMNS], train_y)
        forecasts[f"KNN Round 1 profile (k={k})"] = profile_model.predict_proba(
            validation[KNN_PROFILE_COLUMNS]
        )[:, 1]
    return forecasts
