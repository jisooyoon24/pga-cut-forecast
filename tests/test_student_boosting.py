"""Check the additive logits and fitted-state contract of logistic boosting."""

import numpy as np
import pytest
from sklearn.tree import DecisionTreeRegressor

from dsm_project.algorithms.registry import create_student_algorithm
from dsm_project.algorithms.student.boosting import LogisticGradientBoostingClassifier


def test_two_stages_follow_the_hand_calculated_bernoulli_gradient() -> None:
    features = [[0.0], [1.0], [2.0], [3.0]]
    labels = [0, 0, 1, 1]
    booster = create_student_algorithm(
        "logistic_gradient_boosting", n_estimators=2, max_depth=1
    ).fit(features, labels)

    #at p=0.5 the two leaves first predict -0.5 and +0.5. The second
    #tree sees residuals updated using those first shrunken logits
    first_logit = 0.25 * 0.5
    first_probability = 1.0 / (1.0 + np.exp(-first_logit))
    second_logit = first_logit + 0.25 * (1.0 - first_probability)
    assert booster.initial_logit_ == 0.0
    assert len(booster.estimators_) == 2
    np.testing.assert_allclose(
        booster.estimators_[0].predict(features), [-0.5] * 2 + [0.5] * 2
    )
    np.testing.assert_allclose(
        booster.decision_function(features), [-second_logit] * 2 + [second_logit] * 2
    )
    np.testing.assert_allclose(booster.loss_history_[0], np.log(2.0))
    assert booster.loss_history_.shape == (3,)
    assert np.all(np.diff(booster.loss_history_) < 0.0)
    np.testing.assert_allclose(booster.predict_proba(features).sum(axis=1), 1.0)
    np.testing.assert_array_equal(booster.predict(features), labels)


def test_boosting_matches_trusted_residual_trees_with_the_same_update() -> None:
    features = np.array([[0.0], [1.0], [3.0], [4.0], [6.0], [7.0], [9.0]])
    labels = np.array([0, 0, 1, 1, 0, 1, 1])
    query = [[-1.0], [1.5], [4.5], [8.0]]
    count = 5
    rate = 0.25
    student = LogisticGradientBoostingClassifier(
        n_estimators=count, learning_rate=rate, max_depth=1
    ).fit(features, labels)
    start = np.log(4.0 / 3.0)
    train_logits = np.full(len(features), start)
    query_logits = np.full(len(query), start)
    for _ in range(count):
        residuals = labels - 1.0 / (1.0 + np.exp(-train_logits))
        trusted = DecisionTreeRegressor(max_depth=1, random_state=438)
        trusted.fit(features, residuals)
        train_logits += rate * trusted.predict(features)
        query_logits += rate * trusted.predict(query)
    np.testing.assert_allclose(student.decision_function(query), query_logits)
    #refitting the deterministic estimator recreates the same loss curve.
    history = student.loss_history_.copy()
    student.fit(features, labels)
    np.testing.assert_array_equal(student.loss_history_, history)


def test_boosting_uses_the_training_class_rate_for_its_initial_logit() -> None:
    model = LogisticGradientBoostingClassifier(n_estimators=1, min_samples_leaf=3)
    model.fit([[0.0], [1.0], [2.0], [3.0]], [0, 1, 1, 1])
    assert model.initial_logit_ == pytest.approx(np.log(3.0))
    np.testing.assert_allclose(model.predict_proba([[1.0]]), [[0.25, 0.75]])
    np.testing.assert_array_equal(model.classes_, [0, 1])


@pytest.mark.parametrize(
    "settings, parameter",
    [
        ({"n_estimators": 0}, "n_estimators"),
        ({"learning_rate": 2.0}, "learning_rate"),
        ({"learning_rate": np.nan}, "learning_rate"),
        ({"max_depth": 0}, "max_depth"),
    ],
)
def test_boosting_rejects_invalid_settings(
    settings: dict[str, int | float], parameter: str
) -> None:
    with pytest.raises(ValueError, match=parameter):
        LogisticGradientBoostingClassifier(**settings).fit([[0.0], [1.0]], [0, 1])


def test_boosting_checks_prediction_state_and_input_contract() -> None:
    model = LogisticGradientBoostingClassifier(n_estimators=1)
    with pytest.raises(RuntimeError, match="fit must be called"):
        model.predict_proba([[0.0]])
    with pytest.raises(ValueError, match="both classes"):
        model.fit([[0.0], [1.0]], [1, 1])
    with pytest.raises(ValueError, match="finite"):
        model.fit([[0.0], [np.nan]], [0, 1])
    model.fit([[0.0], [1.0]], [0, 1])
    with pytest.raises(ValueError, match="feature count"):
        model.predict([[0.0, 1.0]])
