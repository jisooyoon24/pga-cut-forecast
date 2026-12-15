"""Verify bootstrap draws, feature sampling, and probability aggregation."""

import numpy as np
import pytest
from sklearn.tree import DecisionTreeClassifier

from dsm_project.algorithms.registry import create_student_algorithm
from dsm_project.algorithms.student.forests import RandomForestClassifier
from dsm_project.algorithms.student.trees import GiniTreeClassifier


def test_forest_repeats_each_bootstrap_draw_and_prediction_with_the_same_seed() -> None:
    features = np.arange(48.0).reshape((16, 3))
    labels = np.repeat([0, 1], 8)
    settings = {"n_estimators": 12, "max_features": 2, "random_state": 438}
    model = create_student_algorithm("random_forest_classifier", **settings)
    model.fit(features, labels)
    repeat = RandomForestClassifier(**settings).fit(features, labels)
    draws = model.bootstrap_indices_
    assert len(model.estimators_) == len(draws) == 12
    assert any(len(np.unique(draw)) < len(features) for draw in draws)
    for draw, repeated in zip(draws, repeat.bootstrap_indices_, strict=True):
        assert draw.shape == (len(features),)
        np.testing.assert_array_equal(draw, repeated)
    assert any(
        not np.array_equal(draw, draws[0])
        for draw in draws[1:]
    )
    np.testing.assert_allclose(
        model.predict_proba(features), repeat.predict_proba(features)
    )


def test_tree_samples_features_again_at_a_child_split() -> None:
    #equivalent features expose the sampled column even when every split has
    #the same objective. one feature per node makes re-sampling observable
    scores = np.arange(60.0)
    features = np.column_stack([scores, scores, scores])
    labels = np.repeat([0, 1, 0, 1], 15)
    tree = GiniTreeClassifier(max_depth=2, max_features=1, random_state=0)
    tree.fit(features, labels)
    root = tree.tree_
    child_features = [
        child.feature_index for child in (root.left, root.right)
        if hasattr(child, "feature_index")
    ]
    assert any(feature != root.feature_index for feature in child_features)


def test_forest_agrees_with_trusted_trees_on_the_same_bootstrap_samples() -> None:
    features = np.array([[0.0], [1.0], [2.0], [3.0]])
    labels = np.array(["make", "make", "miss", "miss"])
    query = [[0.1], [1.5], [2.9]]
    forest = RandomForestClassifier(n_estimators=64, random_state=438)
    forest.fit(features, labels)
    expected = np.zeros((len(query), len(forest.classes_)))
    for sample in forest.bootstrap_indices_:
        trusted = DecisionTreeClassifier(max_depth=2, random_state=438)
        trusted.fit(features[sample], labels[sample])
        columns = np.searchsorted(forest.classes_, trusted.classes_)
        expected[:, columns] += trusted.predict_proba(query)

    assert any(len(tree.classes_) == 1 for tree in forest.estimators_)
    expected /= len(forest.estimators_)
    probabilities = forest.predict_proba(query)
    np.testing.assert_allclose(probabilities, expected)
    np.testing.assert_allclose(probabilities.sum(axis=1), 1.0)
    expected_labels = forest.classes_[expected.argmax(axis=1)]
    np.testing.assert_array_equal(forest.predict(query), expected_labels)


@pytest.mark.parametrize(
    "settings, parameter",
    [
        ({"n_estimators": 0}, "n_estimators"),
        ({"max_features": 2}, "max_features"),
        ({"random_state": -1}, "random_state"),
        ({"min_samples_leaf": 0}, "min_samples_leaf"),
    ],
)
def test_forest_reports_invalid_settings(
    settings: dict[str, int], parameter: str
) -> None:
    with pytest.raises(ValueError, match=parameter):
        RandomForestClassifier(**settings).fit([[0.0], [1.0]], [0, 1])


def test_forest_checks_prediction_state_and_feature_count() -> None:
    model = RandomForestClassifier(n_estimators=2, random_state=438)
    with pytest.raises(RuntimeError, match="fit must be called"):
        model.predict([[0.0]])
    with pytest.raises(ValueError, match="one class label"):
        model.fit([[0.0], [1.0]], [0])
    model.fit([[0.0], [1.0]], [0, 1])
    with pytest.raises(ValueError, match="feature count"):
        model.predict([[0.0, 1.0]])
