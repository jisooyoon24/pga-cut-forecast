"""Compare Round 2 scoring forecasts on chronological validation data."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from dsm_project.algorithms.registry import create_student_algorithm
from dsm_project.data.pga_season import ROUND_TWO_TARGET


@dataclass(frozen=True)
class RoundTwoValidationResult:
    """Validation metrics, golfer-level forecasts, and training summaries."""

    metrics: pd.DataFrame
    predictions: pd.DataFrame
    train_rows: int
    training_median: float


def evaluate_round_two_validation(dataset: pd.DataFrame) -> RoundTwoValidationResult:
    """Evaluate the training median, linear regression, and a shallow tree.

    Parameters:
    dataset : pandas.DataFrame
    - Tournament table with Round 1 score to par, partition, and a nullable
    - Round 2 score relative to the field.

    Returns:
    RoundTwoValidationResult
    - MAE and RMSE in strokes, predictions for labeled validation golfers,
    and the training sample count and median.
    """

    train = dataset.loc[dataset["partition"].eq("train")].dropna(
        subset=[ROUND_TWO_TARGET]
    )
    validation = dataset.loc[dataset["partition"].eq("validation")].dropna(
        subset=[ROUND_TWO_TARGET]
    )
    if train.empty or validation.empty:
        raise ValueError("Training and validation each need labeled Round 2 outcomes.")

    #use same available-at-forecast-time feature for all fitted models
    train_scores = train[["round1_to_par"]]
    validation_scores = validation[["round1_to_par"]]
    train_targets = train[ROUND_TWO_TARGET].to_numpy(dtype=float)
    observed = validation[ROUND_TWO_TARGET].to_numpy(dtype=float)
    median = float(np.median(train_targets))

    linear = make_pipeline(
        StandardScaler(), create_student_algorithm("batch_linear_regression")
    ).fit(train_scores, train_targets)
    tree = create_student_algorithm(
        "squared_error_regression_tree", max_depth=2, min_samples_leaf=20
    ).fit(train_scores, train_targets)
    forecasts = {
        "Training median": np.full(len(validation), median),
        "Linear regression": linear.predict(validation_scores),
        "Regression tree": tree.predict(validation_scores),
    }

    predictions = validation[
        ["tournament_id", "player_id", "round1_to_par", ROUND_TWO_TARGET]
    ].assign(**forecasts)
    metrics = pd.DataFrame(
        {
            "model": name,
            "mae_strokes": mean_absolute_error(observed, prediction),
            "rmse_strokes": root_mean_squared_error(observed, prediction),
            "validation_rows": len(validation),
        }
        for name, prediction in forecasts.items()
    )
    return RoundTwoValidationResult(metrics, predictions, len(train), median)
