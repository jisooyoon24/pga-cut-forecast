"""Check the student nearest-neighbor classifier on small known cases."""

import numpy as np
import pytest
from sklearn.neighbors import KNeighborsClassifier

from dsm_project.algorithms.registry import create_student_algorithm
from dsm_project.algorithms.student.neighbors import UniformKNNClassifier


def test_euclidean_neighbors_and_vote_order_follow_the_hand_calculation() -> None:
    #query is at the origin. the (3, 4) row is five units away, closer than
    #the (6, 0) row. the former casts the second vote at k=2.
    model = create_student_algorithm("uniform_knn_classifier", n_neighbors=2).fit(
        [[0.0, 0.0], [3.0, 4.0], [6.0, 0.0]], ["miss", "make", "miss"]
    )
    np.testing.assert_array_equal(model.classes_, ["make", "miss"])
    np.testing.assert_allclose(model.predict_proba([[0.0, 0.0]]), [[0.5, 0.5]])
    np.testing.assert_array_equal(model.predict([[0.0, 0.0]]), ["make"])


def test_all_boundary_ties_vote_regardless_of_training_row_order() -> None:
    features = np.array([[0.0], [0.0], [2.0], [4.0]])
    labels = np.array([0, 1, 1, 0])
    query = [[0.0], [1.0]]
    expected = [[0.5, 0.5], [1 / 3, 2 / 3]]

    model = UniformKNNClassifier(n_neighbors=1).fit(features, labels)
    reversed_model = UniformKNNClassifier(n_neighbors=1).fit(
        features[::-1], labels[::-1]
    )
    np.testing.assert_allclose(model.predict_proba(query), expected)
    np.testing.assert_allclose(reversed_model.predict_proba(query), expected)


def test_knn_agrees_with_reference_when_distances_have_no_boundary_ties() -> None:
    features = [[0.0], [2.0], [5.0], [9.0], [14.0]]
    labels = [2, 1, 1, 0, 2]
    query = [[0.6], [4.0], [11.0]]
    model = UniformKNNClassifier(n_neighbors=3).fit(features, labels)
    trusted = KNeighborsClassifier(n_neighbors=3, weights="uniform")
    trusted.fit(features, labels)
    probabilities = model.predict_proba(query)

    assert probabilities.shape == (3, 3)
    np.testing.assert_allclose(probabilities, trusted.predict_proba(query))
    np.testing.assert_allclose(probabilities.sum(axis=1), 1.0)
    np.testing.assert_array_equal(model.predict(query), trusted.predict(query))


def test_knn_keeps_a_copy_of_training_features() -> None:
    features = np.array([[0.0], [2.0]])
    model = UniformKNNClassifier(n_neighbors=1).fit(features, [0, 1])
    features[0, 0] = 50.0
    np.testing.assert_array_equal(model.predict([[0.0]]), [0])


def test_knn_validates_parameters_and_prediction_inputs() -> None:
    model = UniformKNNClassifier(n_neighbors=1)
    with pytest.raises(RuntimeError, match="fit must be called"):
        model.predict([[0.0]])
    with pytest.raises(ValueError, match="n_neighbors"):
        UniformKNNClassifier(n_neighbors=3).fit([[0.0], [1.0]], [0, 1])
    with pytest.raises(ValueError, match="n_neighbors"):
        UniformKNNClassifier(n_neighbors=True).fit([[0.0], [1.0]], [0, 1])
    with pytest.raises(ValueError, match="one class label"):
        model.fit([[0.0], [1.0]], [0])
    with pytest.raises(ValueError, match="NaN"):
        model.fit([[0.0], [np.nan]], [0, 1])
    model.fit([[0.0], [1.0]], [0, 1])
    with pytest.raises(ValueError, match="feature count"):
        model.predict_proba([[0.0, 1.0]])
