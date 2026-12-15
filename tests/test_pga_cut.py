"""Checks the logistic model and tournament boundaries with analytic examples"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from dsm_project.algorithms.registry import create_student_algorithm
from dsm_project.algorithms.student.logistic import BatchLogisticClassifier
from dsm_project.data import build_pga_cut_dataset
from dsm_project.experiments.pga_cut import (
    ROUND_ONE_PROFILE_COLUMNS,
    evaluate_cut_validation,
)


def test_logistic_recovers_the_intercept_only_bernoulli_model() -> None:
    features = np.zeros((4, 1))
    model = create_student_algorithm("batch_logistic_regression").fit(
        features, [1, 1, 1, 0]
    )

    assert model.intercept_ == pytest.approx(np.log(3.0), abs=1e-6)
    np.testing.assert_allclose(model.coef_, [0.0])
    np.testing.assert_allclose(model.predict_proba([[0.0]]), [[0.25, 0.75]], atol=1e-7)
    assert model.loss_history_[-1] < model.loss_history_[0]


def test_logistic_agrees_with_a_trusted_unregularized_fit() -> None:
    features = np.repeat([-1.0, 1.0], 4).reshape(-1, 1)
    targets = [0, 0, 0, 1, 0, 1, 1, 1]
    student = BatchLogisticClassifier().fit(features, targets)
    trusted = LogisticRegression(C=np.inf, tol=1e-10).fit(features, targets)

    np.testing.assert_allclose(student.coef_, [np.log(3.0)], atol=1e-6)
    np.testing.assert_allclose(
        student.predict_proba(features), trusted.predict_proba(features), atol=1e-6
    )
    np.testing.assert_array_equal(student.predict([[-1.0], [1.0]]), [0, 1])


def test_logistic_rejects_unfitted_predictions_and_invalid_labels() -> None:
    model = BatchLogisticClassifier()
    with pytest.raises(RuntimeError, match="fit must be called"):
        model.predict([[0.0]])
    with pytest.raises(ValueError, match="both classes"):
        model.fit([[0.0], [1.0]], [1, 1])
    with pytest.raises(ValueError, match="finite"):
        model.fit([[0.0], [np.nan]], [0, 1])


def test_manifest_rejects_events_that_cross_the_chronological_boundary(
    tmp_path: Path,
) -> None:
    manifest = tmp_path / "events.csv"
    manifest.write_text(
        "tournament_id,tournament_name,event_date,cut_strokes,expected_made_cut,partition\n"
        "1,Training,2025-03-01,137,1,train\n"
        "2,Validation,2025-02-01,137,1,validation\n"
        "3,Test,2025-04-01,137,1,test\n"
    )

    with pytest.raises(ValueError, match="chronological"):
        build_pga_cut_dataset(tmp_path, manifest)


def test_cut_validation_discards_missing_labels_and_ignores_test_outcomes() -> None:
    dataset = pd.DataFrame(
        {
            "tournament_id": [1, 1, 1, 1, 2, 2, 2, 3],
            "player_id": [1, 2, 3, 4, 1, 2, 3, 1],
            "round1_to_par": [-3, -1, 1, 3, -2, 1, 0, 2],
            "made_cut": pd.array([1, 0, 1, 0, 1, 0, None, 1], dtype="Int64"),
            "partition": ["train"] * 4 + ["validation"] * 3 + ["test"],
        }
    )
    result = evaluate_cut_validation(dataset)
    dataset.loc[dataset["partition"].eq("test"), "made_cut"] = 0
    changed = evaluate_cut_validation(dataset)

    assert result.train_rows == 4
    assert result.training_make_cut_rate == 0.5
    assert result.predictions["player_id"].tolist() == [1, 2]
    assert result.metrics.loc[0, "brier_score"] == 0.25

    #fixture is too small to split, so tree predicts the training rate
    np.testing.assert_allclose(result.predictions["Student classification tree"], 0.5)
    pd.testing.assert_frame_equal(changed.metrics, result.metrics)
    pd.testing.assert_frame_equal(changed.predictions, result.predictions)


def test_profile_comparisons_use_only_training_profiles_and_labels() -> None:
    dataset = pd.DataFrame(
        {
            "tournament_id": [1] * 100 + [2, 2, 3],
            "player_id": np.arange(103),
            "round1_to_par": [-3, -1, 0, 3] * 25 + [-2, 1, 0],
            "birdies": [5, 4, 3, 1] * 25 + [4, 3, 10],
            "bogeys_or_worse": [2, 3, 3, 4] * 25 + [2, 4, 10],
            "made_cut": [1, 1, 0, 0] * 25 + [0, 1, 0],
            "partition": ["train"] * 100 + ["validation", "validation", "test"],
        }
    )
    profiles = {
        "compare_neighbors": True,
        "compare_boosting": True,
        "compare_neural_network": True,
    }
    result = evaluate_cut_validation(dataset, **profiles)
    changed = dataset.copy()
    changed.loc[changed["partition"].eq("test"), ["birdies", "made_cut"]] = [0, 1]
    changed.loc[changed["partition"].eq("validation"), "made_cut"] = [1, 0]
    rerun = evaluate_cut_validation(changed, **profiles)

    candidates = result.metrics["model"]
    assert candidates.str.startswith("KNN").sum() == 6
    profile_models = {"Single profile tree", "Random forest", "Gradient boosting"}
    assert profile_models <= set(candidates)
    assert result.random_forest is not None
    assert result.random_forest.n_features_in_ == 3
    assert result.gradient_boosting is not None
    assert result.gradient_boosting.n_features_in_ == 3
    assert result.gradient_boosting.initial_logit_ == 0.0
    assert {"Profile logistic regression", "Neural network"} <= set(candidates)
    assert result.neural_network is not None
    training = dataset.loc[dataset["partition"].eq("train"), ROUND_ONE_PROFILE_COLUMNS]
    np.testing.assert_allclose(result.neural_network[0].mean_, training.mean())
    score_column = "KNN score only (k=15)"
    np.testing.assert_allclose(result.predictions[score_column], [1.0, 0.0])
    pd.testing.assert_frame_equal(
        result.predictions[candidates], rerun.predictions[candidates]
    )
