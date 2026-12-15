"""Evaluates the PGA Tour cut forecast on the validation tournaments"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, brier_score_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from dsm_project.algorithms.registry import create_student_algorithm
from dsm_project.algorithms.student.trees import GiniTreeClassifier

FEATURE_COLUMNS = ["round1_to_par"]


@dataclass(frozen=True)
class CutValidationResult:
    """Validation results and the tree fitted on the training tournaments."""

    metrics: pd.DataFrame
    predictions: pd.DataFrame
    train_rows: int
    training_make_cut_rate: float
    classification_tree: GiniTreeClassifier


def evaluate_cut_validation(dataset: pd.DataFrame) -> CutValidationResult:
    """Compare the training-rate baseline, logistic regression, and a Gini tree.

    Parameters:
    dataset : pandas.DataFrame
    - Round 1 table with event-level partitions and a nullable cut label.

    Returns:
    CutValidationResult
    - Validation probabilities and metrics, training summaries, and the
    fitted tree. Only the labeled training rows are used for fitting.
    """
    train = dataset.loc[dataset["partition"].eq("train")].dropna(subset=["made_cut"])
    validation = dataset.loc[dataset["partition"].eq("validation")].dropna(
        subset=["made_cut"]
    )
    if train.empty or validation.empty:
        raise ValueError("Training and validation must each contain labeled golfers.")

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
