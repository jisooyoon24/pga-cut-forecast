"""Explicit registry for student-owned algorithm implementations."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from dsm_project.algorithms.linear import BatchLinearRegressor
from dsm_project.algorithms.student.boosting import LogisticGradientBoostingClassifier
from dsm_project.algorithms.student.clustering import DBSCANClusterer, LloydKMeans
from dsm_project.algorithms.student.decomposition import PrincipalComponentProjector
from dsm_project.algorithms.student.forests import RandomForestClassifier
from dsm_project.algorithms.student.linear import SVDLinearRegressor
from dsm_project.algorithms.student.logistic import BatchLogisticClassifier
from dsm_project.algorithms.student.neighbors import UniformKNNClassifier
from dsm_project.algorithms.student.neural import SingleHiddenLayerClassifier
from dsm_project.algorithms.student.trees import (
    GiniTreeClassifier,
    SquaredErrorTreeRegressor,
)

EstimatorFactory = Callable[..., Any]

# The transparent linear regressor is the completed exemplar. Students add
# reviewed implementations here; trusted-library references do not belong in
# this mapping.
STUDENT_ALGORITHMS: dict[str, EstimatorFactory] = {
    "batch_linear_regression": BatchLinearRegressor,
    "batch_logistic_regression": BatchLogisticClassifier,
    "dbscan": DBSCANClusterer,
    "gini_classification_tree": GiniTreeClassifier,
    "lloyd_kmeans": LloydKMeans,
    "logistic_gradient_boosting": LogisticGradientBoostingClassifier,
    "principal_component_projector": PrincipalComponentProjector,
    "random_forest_classifier": RandomForestClassifier,
    "single_hidden_layer_classifier": SingleHiddenLayerClassifier,
    "squared_error_regression_tree": SquaredErrorTreeRegressor,
    "svd_linear_regression": SVDLinearRegressor,
    "uniform_knn_classifier": UniformKNNClassifier,
}


def registered_student_algorithms() -> tuple[str, ...]:
    """Return stable public names for student-owned implementations."""

    return tuple(sorted(STUDENT_ALGORITHMS))


def create_student_algorithm(name: str, **parameters: Any) -> Any:
    """Construct a registered student estimator.

    Parameters
    ----------
    name
        Stable registry name recorded in configuration and model metadata.
    **parameters
        Explicit constructor parameters for the selected estimator.

    Raises
    ------
    ValueError
        If ``name`` has not been registered as student-owned code.
    """

    try:
        factory = STUDENT_ALGORITHMS[name]
    except KeyError as error:
        choices = ", ".join(registered_student_algorithms())
        message = f"Unknown student algorithm {name!r}; choose from: {choices}"
        raise ValueError(message) from error
    return factory(**parameters)
