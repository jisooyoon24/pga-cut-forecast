"""Evaluates the PGA Tour cut forecast on the validation tournaments"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.metrics import balanced_accuracy_score, brier_score_loss
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from dsm_project.algorithms.registry import create_student_algorithm
from dsm_project.algorithms.student.boosting import LogisticGradientBoostingClassifier
from dsm_project.algorithms.student.forests import RandomForestClassifier
from dsm_project.algorithms.student.trees import GiniTreeClassifier

FEATURE_COLUMNS = ["round1_to_par"]
ROUND_ONE_PROFILE_COLUMNS = ["round1_to_par", "birdies", "bogeys_or_worse"]
KNN_NEIGHBOR_COUNTS = (15, 45, 90)


@dataclass(frozen=True)
class CutValidationResult:
    """Validation results and fitted trees for model diagnostics."""

    metrics: pd.DataFrame
    predictions: pd.DataFrame
    train_rows: int
    training_make_cut_rate: float
    classification_tree: GiniTreeClassifier
    random_forest: RandomForestClassifier | None = None
    gradient_boosting: LogisticGradientBoostingClassifier | None = None
    neural_network: Pipeline | None = None


def evaluate_cut_validation(
    dataset: pd.DataFrame,
    *,
    compare_neighbors: bool = False,
    compare_forest: bool = False,
    compare_boosting: bool = False,
    compare_neural_network: bool = False,
) -> CutValidationResult:
    """Compare cut-probability forecasts on the existing tournament split.

    Parameters
    ----------
    dataset : pandas.DataFrame
        Round 1 table with event-level partitions and a nullable cut label.
    compare_neighbors : bool, default=False
        Evaluate score-only and scaled Round 1 profile neighbors with
        15, 45, and 90 neighbors. Requires at least 90 labeled training rows.
    compare_forest : bool, default=False
        Evaluate a single tree and a seeded random forest on the same
        three Round 1 features.
    compare_boosting : bool, default=False
        Evaluate gradient boosting alongside the two profile tree models
        using the same Round 1 features.
    compare_neural_network : bool, default=False
        Compare a neural network with logistic regression on the same three
        Round 1 features, standardized on the training rows.

    Returns
    -------
    CutValidationResult
        Validation probabilities and metrics, training summaries, and fitted
        models for diagnostics. Only labeled training rows are used for fitting.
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
    forest = None
    boosting = None
    if compare_forest or compare_boosting:
        train_profiles = train[ROUND_ONE_PROFILE_COLUMNS]
        profile_tree, forest = _fit_profile_trees(train_profiles, train_y)
        profiles = validation[ROUND_ONE_PROFILE_COLUMNS]
        forecasts["Single profile tree"] = profile_tree.predict_proba(profiles)[:, 1]
        forecasts["Random forest"] = forest.predict_proba(profiles)[:, 1]
        if compare_boosting:
            boosting = create_student_algorithm(
                "logistic_gradient_boosting",
                n_estimators=64,
                learning_rate=0.25,
                max_depth=2,
                min_samples_leaf=20,
            ).fit(train_profiles, train_y)
            forecasts["Gradient boosting"] = boosting.predict_proba(profiles)[:, 1]
    neural_network = None
    if compare_neural_network:
        train_profiles = train[ROUND_ONE_PROFILE_COLUMNS]
        profiles = validation[ROUND_ONE_PROFILE_COLUMNS]
        profile_logistic = make_pipeline(
            StandardScaler(), create_student_algorithm("batch_logistic_regression")
        ).fit(train_profiles, train_y)
        neural_network = make_pipeline(
            StandardScaler(),
            create_student_algorithm(
                "single_hidden_layer_classifier",
                hidden_units=8,
                learning_rate=0.1,
                epochs=2000,
                random_state=438,
            ),
        ).fit(train_profiles, train_y)
        forecasts["Profile logistic regression"] = profile_logistic.predict_proba(
            profiles
        )[:, 1]
        forecasts["Neural network"] = neural_network.predict_proba(profiles)[:, 1]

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
    metrics = pd.DataFrame.from_records(records)
    return CutValidationResult(
        metrics,
        predictions,
        len(train),
        base_rate,
        tree,
        forest,
        boosting,
        neural_network,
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
        ).fit(train[ROUND_ONE_PROFILE_COLUMNS], train_y)
        forecasts[f"KNN Round 1 profile (k={k})"] = profile_model.predict_proba(
            validation[ROUND_ONE_PROFILE_COLUMNS]
        )[:, 1]
    return forecasts


def _fit_profile_trees(
    profiles: pd.DataFrame, targets: NDArray[np.int_]
) -> tuple[GiniTreeClassifier, RandomForestClassifier]:
    #match depth and leaf limits to isolate the effect of the ensemble
    limits = {"max_depth": 2, "min_samples_leaf": 20}
    tree = create_student_algorithm("gini_classification_tree", **limits)
    forest = create_student_algorithm(
        "random_forest_classifier",
        n_estimators=64,
        max_features=2,
        random_state=438,
        **limits,
    )
    return tree.fit(profiles, targets), forest.fit(profiles, targets)
