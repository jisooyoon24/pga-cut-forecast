"""Center, project, and reconstruct observations with truncated SVD."""

from numbers import Integral
from typing import Self

import numpy as np
from numpy.typing import ArrayLike, NDArray
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_array


class PrincipalComponentProjector(TransformerMixin, BaseEstimator):
    """Fit PCA using the right singular vectors of centered observations.

    Parameters
    ----------
    n_components : int, default=2
        Number of leading directions to retain.

    Attributes
    ----------
    mean_ : ndarray of shape (n_features,)
        Training means used for centering.
    components_ : ndarray of shape (n_components, n_features)
        Orthonormal loading directions in decreasing variance order.
    explained_variance_ : ndarray of shape (n_components,)
        Sample variance along each retained direction.
    explained_variance_ratio_ : ndarray of shape (n_components,)
        Share of full training variance for each retained direction.
        An entirely constant dataset has zero variance shares.
    n_features_in_ : int
        Number of input columns seen during fitting.
    """

    def __init__(self, *, n_components: int = 2) -> None:
        self.n_components = n_components

    def fit(self, features: ArrayLike, targets: ArrayLike | None = None) -> Self:
        """Compute the training mean and ordered loading directions."""
        array = check_array(features, dtype=np.float64, ensure_min_samples=2)
        rank = self.n_components
        if (
            isinstance(rank, bool)
            or not isinstance(rank, Integral)
            or not 1 <= rank <= min(array.shape)
        ):
            raise ValueError("n_components must fit within both training dimensions")

        constant = np.all(array == array[0], axis=0)
        with np.errstate(over="ignore", invalid="ignore"):
            mean = array.mean(axis=0)
            # Keep exact constants centered at zero despite rounding in the mean.
            mean[constant] = array[0, constant]
            centered = array - mean
        if not np.isfinite(centered).all():
            raise ValueError("Centering overflowed. Scale the features.")
        _, singular_values, right_vectors = np.linalg.svd(centered, full_matrices=False)
        components = right_vectors[:rank].copy()
        #orients each axis so largest loading in magnitude is positive
        dominant = np.argmax(np.abs(components), axis=1)
        components *= np.sign(components[np.arange(rank), dominant])[:, None]
        with np.errstate(over="ignore"):
            variances = (singular_values / np.sqrt(len(array) - 1)) ** 2
            total = variances.sum()
        if not np.isfinite(total):
            raise ValueError("PCA variance overflowed. Scale the features.")

        self.mean_ = mean
        self.components_ = components
        self.explained_variance_ = variances[:rank]
        self.explained_variance_ratio_ = (
            self.explained_variance_ / total if total > 0 else np.zeros(rank)
        )
        self.n_features_in_ = array.shape[1]
        return self

    def transform(self, features: ArrayLike) -> NDArray[np.float64]:
        """Center rows with the fitted mean and project onto retained directions."""
        self._require_fit()
        array = check_array(features, dtype=np.float64)
        if array.shape[1] != self.n_features_in_:
            raise ValueError("feature count differs from fitting")
        return (array - self.mean_) @ self.components_.T

    def inverse_transform(self, scores: ArrayLike) -> NDArray[np.float64]:
        """Reconstruct feature rows from the retained component scores."""
        self._require_fit()
        array = check_array(scores, dtype=np.float64)
        if array.shape[1] != len(self.components_):
            raise ValueError("score column count differs from the fitted rank")
        return array @ self.components_ + self.mean_

    def _require_fit(self) -> None:
        if not hasattr(self, "components_"):
            raise RuntimeError("fit must be called before applying the projector")
