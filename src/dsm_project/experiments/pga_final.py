"""Lock the PGA validation choices and score the reserved tournaments."""

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.metrics import (
    balanced_accuracy_score,
    brier_score_loss,
    mean_absolute_error,
    root_mean_squared_error,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from dsm_project.algorithms.registry import create_student_algorithm
from dsm_project.data.pga_season import ROUND_TWO_TARGET
from dsm_project.experiments.pga_cut import evaluate_cut_validation
from dsm_project.experiments.pga_round_two import evaluate_round_two_validation


@dataclass(frozen=True)
class FinalCutForecast:
    """Refitted cut model, feature order, and development-event baseline."""

    model: BaseEstimator
    features: tuple[str, ...]
    threshold: float
    make_cut_rate: float
    train_rows: int


@dataclass(frozen=True)
class FinalForecasts:
    """Refitted estimators and fixed baselines from the development events."""

    cut_model: Any
    round_two_model: Any
    cut_features: tuple[str, ...]
    round_two_features: tuple[str, ...]
    cut_threshold: float
    make_cut_rate: float
    round_two_median: float


def validation_leaderboard(development: pd.DataFrame) -> pd.DataFrame:
    """Rank the existing John Deere candidates by task and primary metric."""
    _require_partitions(development, {"train", "validation"})
    cut = evaluate_cut_validation(
        development,
        compare_neighbors=True,
        compare_boosting=True,
        compare_neural_network=True,
    ).metrics
    round_two = evaluate_round_two_validation(development).metrics
    ranked = pd.concat(
        [
            _ranked_rows(cut, "cut", "brier_score", "balanced_accuracy_at_0_5"),
            _ranked_rows(round_two, "round_two", "mae_strokes", "rmse_strokes"),
        ],
        ignore_index=True,
    )
    return ranked


def fit_final_forecasts(
    development: pd.DataFrame, selection: dict[str, Any], leaderboard: pd.DataFrame
) -> FinalForecasts:
    """Verify the frozen validation winners and refit them on development rows."""
    cut = fit_final_cut(development, selection["cut"], leaderboard)
    round_two_config = selection["round_two"]
    _verify_winner("round_two", round_two_config, leaderboard)
    round_two = development.dropna(subset=[ROUND_TWO_TARGET])
    round_two_features = tuple(round_two_config["features"])
    round_two_targets = round_two[ROUND_TWO_TARGET].to_numpy(dtype=float)
    round_two_model = _estimator(round_two_config).fit(
        round_two[list(round_two_features)], round_two_targets
    )
    return FinalForecasts(
        cut_model=cut.model,
        round_two_model=round_two_model,
        cut_features=cut.features,
        round_two_features=round_two_features,
        cut_threshold=cut.threshold,
        make_cut_rate=cut.make_cut_rate,
        round_two_median=float(np.median(round_two_targets)),
    )


def fit_final_cut(
    development: pd.DataFrame, choice: dict[str, Any], leaderboard: pd.DataFrame
) -> FinalCutForecast:
    """Refit the frozen cut winner using the training and validation events."""
    _require_partitions(development, {"train", "validation"})
    _verify_winner("cut", choice, leaderboard)
    cut = development.dropna(subset=["made_cut"])
    features = tuple(choice["features"])
    labels = cut["made_cut"].to_numpy(dtype=int)
    model = _estimator(choice).fit(cut[list(features)], labels)
    return FinalCutForecast(
        model=model,
        features=features,
        threshold=float(choice["decision_threshold"]),
        make_cut_rate=float(labels.mean()),
        train_rows=len(cut),
    )


def score_final_forecasts(test: pd.DataFrame, fitted: FinalForecasts) -> pd.DataFrame:
    """Score fixed forecasts per test event and across all eligible test golfers."""
    _require_partitions(test, {"test"})
    cut = test.dropna(subset=["made_cut"]).copy()
    round_two = test.dropna(subset=[ROUND_TWO_TARGET]).copy()
    cut_probabilities = fitted.cut_model.predict_proba(cut[list(fitted.cut_features)])
    cut["forecast"] = cut_probabilities[:, 1]
    round_two["forecast"] = fitted.round_two_model.predict(
        round_two[list(fitted.round_two_features)]
    )
    rows = []
    for event, golfers in _event_groups(cut):
        actual = golfers["made_cut"].to_numpy(dtype=int)
        forecasts = {
            "Profile KNN": golfers["forecast"].to_numpy(),
            "Development make-cut rate": np.full(len(golfers), fitted.make_cut_rate),
        }
        for name, forecast in forecasts.items():
            accuracy = (
                balanced_accuracy_score(actual, forecast >= fitted.cut_threshold)
                if len(np.unique(actual)) == 2
                else np.nan
            )
            rows.append(
                _score_row(
                    "cut",
                    event,
                    name,
                    len(golfers),
                    brier_score_loss(actual, forecast, pos_label=1),
                    accuracy,
                )
            )

    for event, golfers in _event_groups(round_two):
        actual = golfers[ROUND_TWO_TARGET].to_numpy(dtype=float)
        forecasts = {
            "SVD linear regression": golfers["forecast"].to_numpy(),
            "Development median": np.full(len(golfers), fitted.round_two_median),
        }
        for name, forecast in forecasts.items():
            rows.append(
                _score_row(
                    "round_two",
                    event,
                    name,
                    len(golfers),
                    mean_absolute_error(actual, forecast),
                    root_mean_squared_error(actual, forecast),
                )
            )
    return pd.DataFrame.from_records(rows)


def _require_partitions(dataset: pd.DataFrame, expected: set[str]) -> None:
    if set(dataset["partition"]) != expected:
        raise ValueError(f"Expected tournament partitions {sorted(expected)}.")


def _verify_winner(
    task: str, choice: dict[str, Any], leaderboard: pd.DataFrame
) -> None:
    winners = leaderboard.loc[leaderboard["task"].eq(task), "model"]
    if winners.empty or winners.iloc[0] != choice["validation_model"]:
        raise ValueError(f"The frozen {task} model differs from the validation winner.")


def _ranked_rows(
    metrics: pd.DataFrame, task: str, primary: str, secondary: str
) -> pd.DataFrame:
    return (
        metrics.rename(columns={primary: "primary_score", secondary: "secondary_score"})
        .assign(task=task, primary_metric=primary, secondary_metric=secondary)
        .sort_values(["primary_score", "model"])
    )


def _estimator(choice: dict[str, Any]) -> BaseEstimator:
    estimator = create_student_algorithm(
        choice["algorithm"], **choice.get("parameters", {})
    )
    if choice["standardize"]:
        return make_pipeline(StandardScaler(), estimator)
    return estimator


def _event_groups(frame: pd.DataFrame) -> list[tuple[str, pd.DataFrame]]:
    return [*frame.groupby("tournament_name", sort=False), ("Combined", frame)]


def _score_row(
    task: str, event: str, model: str, rows: int, primary: float, secondary: float
) -> dict[str, str | int | float]:
    metrics = (
        ("brier_score", "balanced_accuracy")
        if task == "cut"
        else ("mae_strokes", "rmse_strokes")
    )
    return {
        "task": task,
        "event": event,
        "model": model,
        "rows": rows,
        "primary_metric": metrics[0],
        "primary_score": primary,
        "secondary_metric": metrics[1],
        "secondary_score": secondary,
    }
