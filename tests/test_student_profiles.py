"""Verify decomposition and clustering with analytic and trusted references."""

import numpy as np
import pytest
from sklearn.cluster import DBSCAN, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score

from dsm_project.algorithms.registry import create_student_algorithm
from dsm_project.algorithms.student.clustering import DBSCANClusterer, LloydKMeans
from dsm_project.algorithms.student.decomposition import PrincipalComponentProjector


def test_pca_centers_axes_and_reconstructs_the_expected_rank_one_projection() -> None:
    centered = np.array([[-2.0, 0.0], [0.0, -1.0], [0.0, 1.0], [2.0, 0.0]])
    features = centered + [5.0, -3.0]
    model = create_student_algorithm("principal_component_projector", n_components=1)
    scores = model.fit_transform(features)

    np.testing.assert_allclose(model.mean_, [5.0, -3.0])
    np.testing.assert_allclose(model.components_, [[1.0, 0.0]])
    np.testing.assert_allclose(model.explained_variance_, [8 / 3])
    np.testing.assert_allclose(model.explained_variance_ratio_, [0.8])
    np.testing.assert_allclose(scores.ravel(), centered[:, 0])
    reconstruction = model.inverse_transform(scores)
    assert np.sum((features - reconstruction) ** 2) == pytest.approx(2.0)


def test_pca_reconstruction_matches_scikit_learn_independently_of_axis_sign() -> None:
    rng = np.random.default_rng(438)
    features = rng.normal(size=(30, 4)) * [6, 3, 2, 1]
    model = PrincipalComponentProjector(n_components=2).fit(features)
    trusted = PCA(n_components=2).fit(features)
    np.testing.assert_allclose(
        model.components_ @ model.components_.T, np.eye(2), atol=1e-12
    )
    np.testing.assert_allclose(
        model.inverse_transform(model.transform(features)),
        trusted.inverse_transform(trusted.transform(features)),
    )
    np.testing.assert_allclose(
        model.explained_variance_ratio_, trusted.explained_variance_ratio_
    )


def test_pca_validates_state_and_supports_constant_data() -> None:
    model = PrincipalComponentProjector(n_components=1)
    with pytest.raises(RuntimeError, match="fit must be called"):
        model.inverse_transform([[0.0]])
    with pytest.raises(ValueError, match="n_components"):
        PrincipalComponentProjector(n_components=3).fit([[1.0], [2.0]])
    model.fit([[0.1], [0.1], [0.1]])
    np.testing.assert_array_equal(model.explained_variance_, [0.0])
    np.testing.assert_array_equal(model.explained_variance_ratio_, [0.0])
    np.testing.assert_array_equal(model.transform([[0.1]]), [[0.0]])
    with pytest.raises(ValueError, match="column count"):
        model.inverse_transform([[0.0, 0.0]])


def test_lloyd_kmeans_recovers_two_means_and_matches_trusted_inertia() -> None:
    features = [[0.0], [2.0], [10.0], [12.0]]
    model = create_student_algorithm("lloyd_kmeans", n_clusters=2, random_state=438)
    model.fit(features)
    trusted = KMeans(n_clusters=2, n_init=10, random_state=438).fit(features)

    np.testing.assert_allclose(sorted(model.cluster_centers_.ravel()), [1.0, 11.0])
    assert model.inertia_ == pytest.approx(4.0)
    assert model.inertia_ == pytest.approx(trusted.inertia_)
    assert adjusted_rand_score(model.labels_, trusted.labels_) == 1.0
    np.testing.assert_array_equal(model.predict(features), model.labels_)
    assigned_centers = model.cluster_centers_[model.predict([[0.5], [13.0]])]
    np.testing.assert_allclose(assigned_centers.ravel(), [1.0, 11.0])


def test_kmeans_is_reproducible_and_rejects_an_impossible_cluster_count() -> None:
    features = [[0.0], [0.0], [3.0], [9.0], [12.0]]
    model = LloydKMeans(n_clusters=2, random_state=438)
    with pytest.raises(RuntimeError, match="fit must be called"):
        model.predict(features)
    labels = model.fit_predict(features)
    np.testing.assert_array_equal(model.fit_predict(features), labels)
    with pytest.raises(ValueError, match="distinct"):
        LloydKMeans(n_clusters=5).fit(features)
    with pytest.raises(ValueError, match="n_init"):
        LloydKMeans(n_clusters=2, n_init=0).fit(features)


def test_dbscan_identifies_core_border_and_noise_and_agrees_with_reference() -> None:
    features = np.array([0, 1, 2, 3, 12, 13, 14, 15, 40]).reshape(-1, 1)
    model = create_student_algorithm("dbscan", eps=1.0, min_samples=3).fit(features)
    trusted = DBSCAN(eps=1.0, min_samples=3).fit(features)

    np.testing.assert_array_equal(model.labels_, [0, 0, 0, 0, 1, 1, 1, 1, -1])
    np.testing.assert_array_equal(model.core_sample_indices_, [1, 2, 5, 6])
    assert adjusted_rand_score(model.labels_, trusted.labels_) == 1.0
    np.testing.assert_array_equal(
        model.core_sample_indices_, trusted.core_sample_indices_
    )


def test_dbscan_does_not_connect_two_clusters_through_a_shared_border() -> None:
    features = np.array([0.0, 0.1, 0.2, 0.3, 0.8, 1.3, 1.4, 1.5, 1.6])
    model = DBSCANClusterer(eps=0.55, min_samples=4).fit(features[:, None])
    np.testing.assert_array_equal(model.labels_, [0, 0, 0, 0, 0, 1, 1, 1, 1])
    assert 4 not in model.core_sample_indices_


def test_dbscan_handles_all_noise_and_rejects_invalid_parameters() -> None:
    features = [[0.0], [5.0]]
    np.testing.assert_array_equal(
        DBSCANClusterer(eps=0.1, min_samples=3).fit_predict(features), [-1, -1]
    )
    with pytest.raises(ValueError, match="eps"):
        DBSCANClusterer(eps=0.0).fit(features)
    with pytest.raises(ValueError, match="min_samples"):
        DBSCANClusterer(min_samples=0).fit(features)
