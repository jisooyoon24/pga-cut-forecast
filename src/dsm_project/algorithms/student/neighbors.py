"""Brute-force nearest-neighbor classification with uniform Euclidean votes."""

from numbers import Integral
from typing import Self

import numpy as np
from numpy.typing import ArrayLike, NDArray
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import check_array


class UniformKNNClassifier(ClassifierMixin, BaseEstimator):
    """Estimate class probabilities from the nearest training observations.

    Every training row at or within the distance to the kth nearest row
    receives one vote. Including all distance ties makes the prediction
    independent of training row order when the boundary cuts through a group
    of golfers with identical scores.

    Parameters
    ----------
    n_neighbors : int, default=5
        Positive neighborhood size, at most the number of training rows.
        Ties can expand the neighborhood beyond this size.

    Attributes
    ----------
    classes_ : ndarray
        Sorted class labels in probability-column order.
    training_features_ : ndarray of shape (n_samples, n_features)
        Copy of the finite numeric feature matrix retained for prediction.
    training_class_indices_ : ndarray of shape (n_samples,)
        Indices of the training labels into ``classes_``.
    n_features_in_ : int
        Number of input features.
    n_neighbors_ : int
        Neighborhood size validated during fitting.
    """

    def __init__(self, *, n_neighbors: int = 5) -> None:
        self.n_neighbors = n_neighbors

    def fit(self, features: ArrayLike, targets: ArrayLike) -> Self:
        """Store checked feature rows and one discrete class label per row."""
        array = check_array(features, dtype=np.float64, copy=True)
        labels = check_array(targets, dtype=None, ensure_2d=False)
        if labels.shape != (len(array),):
            raise ValueError("targets must contain one class label per feature row")
        check_classification_targets(labels)
        neighbors = self.n_neighbors
        if (
            isinstance(neighbors, bool)
            or not isinstance(neighbors, Integral)
            or not 1 <= neighbors <= len(array)
        ):
            raise ValueError("n_neighbors must be between 1 and the training row count")

        self.classes_, self.training_class_indices_ = np.unique(
            labels, return_inverse=True
        )
        self.training_features_ = array
        self.n_features_in_ = array.shape[1]
        self.n_neighbors_ = int(neighbors)
        return self

    def predict_proba(self, features: ArrayLike) -> NDArray[np.float64]:
        """Return uniform neighbor vote proportions in ``classes_`` order."""
        if not hasattr(self, "training_features_"):
            raise RuntimeError("fit must be called before predict_proba")
        array = check_array(features, dtype=np.float64)
        if array.shape[1] != self.n_features_in_:
            raise ValueError("prediction feature count differs from fitting")

        probabilities = np.empty((len(array), len(self.classes_)))
        kth = self.n_neighbors_ - 1
        for index, row in enumerate(array):
            #compute one query at a time to avoid storing a full distance matrix
            with np.errstate(over="ignore"):
                distances = np.hypot.reduce(self.training_features_ - row, axis=1)
            if not np.isfinite(distances).all():
                raise ValueError("Euclidean distances overflowed. Scale the features.")

            radius = np.partition(distances, kth)[kth]
            neighbor_labels = self.training_class_indices_[distances <= radius]
            counts = np.bincount(neighbor_labels, minlength=len(self.classes_))
            probabilities[index] = counts / len(neighbor_labels)
        return probabilities

    def predict(self, features: ArrayLike) -> NDArray:
        """Predict the most frequent label, breaking ties by sorted class order."""
        probabilities = self.predict_proba(features)
        return self.classes_[probabilities.argmax(axis=1)]
