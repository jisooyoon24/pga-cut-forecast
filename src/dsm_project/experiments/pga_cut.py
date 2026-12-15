"""Evaluates the PGA Tour cut forecast on the validation tournaments"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, brier_score_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from dsm_project.algorithms.registry import create_student_algorithm

FEATURE_COLUMNS = ["round1_to_par"]


@dataclass(frozen=True)
class CutValidationResult:
    """Validation scores and golfer-level predictions for the two forecasts"""

    metrics: pd.DataFrame
    predictions: pd.DataFrame
    train_rows: int
    training_make_cut_rate: float


def evaluate_cut_validation(dataset: pd.DataFrame) -> CutValidationResult:
    """Compares the training-rate baseline and logistic classifier on validation

    Parameters:
    dataset : pandas.DataFrame
    - Round 1 table with event-level partitions and a nullable cut label

    Returns:
    CutValidationResult
    - Brier score, balanced accuracy at 0.5, and probabilities for each 
    labeled validation golfer 
    - scaler and model fit on training rows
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
    model.fit(train[FEATURE_COLUMNS], train_y)
    forecasts = {
        "Training make-cut rate": np.full(len(validation), base_rate),
        "Student logistic regression": model.predict_proba(validation[FEATURE_COLUMNS])[
            :, 1
        ],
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
        pd.DataFrame.from_records(records), predictions, len(train), base_rate
    )
