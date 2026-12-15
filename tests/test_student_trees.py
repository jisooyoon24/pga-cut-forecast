"""Check the split objective and prediction contract of the student tree."""

import numpy as np
import pytest
from sklearn.tree import DecisionTreeClassifier

from dsm_project.algorithms.registry import create_student_algorithm
from dsm_project.algorithms.student.trees import GiniTreeClassifier


def test_four_row_tree_chooses_the_only_pure_split_and_routes_equality_left() -> None:
    tree = create_student_algorithm("gini_classification_tree", max_depth=1).fit(
        [[0.0], [1.0], [2.0], [3.0]], ["miss", "miss", "make", "make"]
    )

    #outer splits leave a three-row mixed child with weighted Gini 1/3
    #both children at threshold 1.5 are pure, giving weighted Gini zero
    assert tree.tree_.threshold == 1.5
    just_above = np.nextafter(1.5, np.inf)
    np.testing.assert_array_equal(tree.classes_, ["make", "miss"])
    np.testing.assert_array_equal(tree.predict([[1.5], [just_above]]), ["miss", "make"])
    np.testing.assert_allclose(
        tree.predict_proba([[1.5], [just_above]]), [[0.0, 1.0], [1.0, 0.0]]
    )


def test_tree_ties_use_feature_order_then_lower_threshold() -> None:
    values = [1.0, 2.0, 3.0, 5.0, 8.0, 9.0]
    features = np.column_stack((values, values))
    labels = np.array([0, 0, 1, 0, 1, 1])

    #lecture 14
    tree = GiniTreeClassifier(max_depth=1).fit(features[::-1], labels[::-1])
    assert tree.tree_.feature_index == 0
    assert tree.tree_.threshold == 2.5


def test_tree_stops_if_the_minimum_leaf_size_prevents_a_split() -> None:
    tree = GiniTreeClassifier(min_samples_leaf=3).fit(
        [[0.0], [1.0], [2.0], [3.0]], [0, 0, 1, 0]
    )
    np.testing.assert_allclose(tree.predict_proba([[0.0], [3.0]]), [[0.75, 0.25]] * 2)


def test_depth_two_tree_agrees_with_trusted_multiclass_tree() -> None:
    features = np.arange(13, dtype=float).reshape(-1, 1)
    targets = np.repeat(["low", "middle", "high"], [6, 4, 3])
    query = np.arange(-0.5, 13.0, 0.5).reshape(-1, 1)

    student = GiniTreeClassifier(max_depth=2, min_samples_leaf=2).fit(features, targets)
    trusted = DecisionTreeClassifier(
        max_depth=2, min_samples_leaf=2, criterion="gini", random_state=438
    ).fit(features, targets)

    np.testing.assert_array_equal(student.classes_, trusted.classes_)
    np.testing.assert_array_equal(student.predict(query), trusted.predict(query))
    probabilities = student.predict_proba(query)
    np.testing.assert_allclose(probabilities, trusted.predict_proba(query))
    np.testing.assert_allclose(probabilities.sum(axis=1), 1.0)


def test_tree_rejects_unfitted_use_and_invalid_inputs() -> None:
    model = GiniTreeClassifier()
    with pytest.raises(RuntimeError, match="fit must be called"):
        model.predict([[0.0]])
    with pytest.raises(ValueError, match="max_depth"):
        GiniTreeClassifier(max_depth=0).fit([[0.0], [1.0]], [0, 1])
    with pytest.raises(ValueError, match="min_samples_leaf"):
        GiniTreeClassifier(min_samples_leaf=1.5).fit([[0.0], [1.0]], [0, 1])
    with pytest.raises(ValueError, match="NaN"):
        model.fit([[np.nan], [1.0]], [0, 1])
    with pytest.raises(ValueError, match="one class label"):
        model.fit([[0.0], [1.0]], [0])
    with pytest.raises(ValueError, match="continuous"):
        model.fit([[0.0], [1.0]], [0.1, 0.2])
    model.fit([[0.0], [1.0]], [0, 1])
    with pytest.raises(ValueError, match="feature count"):
        model.predict_proba([[0.0, 1.0]])
